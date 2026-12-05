from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from app.config import SessionConfig
from app.router.inspector import classify_message
from app.schemas import TierName, ToolProfile, TurnKind, extract_message_text


@dataclass
class TurnObservation:
    session_key: str
    is_retry: bool
    latest_error_sig: str | None
    repeated_prev_error: bool
    breaker_tripped: bool
    breaker_reason: str | None
    prev_request_id: str | None
    sticky_tier: TierName
    total_consults: int = 0
    locked_tool_profile: ToolProfile | None = None
    demoted_now: bool = False
    err_streak: int = 0
    last_effort: str = "none"


@dataclass
class SessionState:
    session_key: str
    sticky_tier: TierName = TierName.WORKER_FAST
    locked_tool_profile: ToolProfile | None = None
    clean_turns_since_escalation: int = 0
    consecutive_error_turns: int = 0
    same_error_streak: int = 0
    last_error_sig: str | None = None
    last_msg_count: int = 0
    last_tail_hash: str = ""
    last_request_id: str | None = None
    last_seen_ts: float = field(default_factory=time.monotonic)
    total_consults: int = 0
    consult_attempts: int = 0
    consult_successes: int = 0
    last_effort: str = "none"


class SessionStore:
    """Gestisce sessioni stateful con fingerprint collision-resistant, LRU/TTL, isteresi e tool-profile lock."""

    def __init__(self, cfg: SessionConfig) -> None:
        self._cfg = cfg
        self._patterns = [re.compile(p) for p in cfg.error_patterns]
        self._sessions: OrderedDict[str, SessionState] = OrderedDict()

    def update_config(self, cfg: SessionConfig) -> None:
        self._cfg = cfg
        self._patterns = [re.compile(p) for p in cfg.error_patterns]

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if now - v.last_seen_ts > self._cfg.ttl_s]
        for k in expired:
            del self._sessions[k]
        while len(self._sessions) > self._cfg.max_sessions:
            self._sessions.popitem(last=False)

    def derive_session_key(
        self,
        messages: list[dict[str, Any]],
        explicit_session_id: str | None = None,
    ) -> str:
        if explicit_session_id:
            return f"hdr:{explicit_session_id}"

        # Hash sull'intero system prompt + primo messaggio reale utente (stabile dal turno 1 al turno N)
        h = hashlib.blake2b(digest_size=12)
        found_human = False
        for msg in messages:
            kind = classify_message(msg)
            if kind == TurnKind.SYSTEM:
                h.update(b"sys:")
                h.update(extract_message_text(msg).encode("utf-8", "ignore"))
            elif kind == TurnKind.HUMAN_USER:
                h.update(b"u0:")
                h.update(extract_message_text(msg).encode("utf-8", "ignore"))
                found_human = True
                break
        if not found_human and messages:
            h.update(extract_message_text(messages[0]).encode("utf-8", "ignore"))
        return h.hexdigest()

    def extract_error_signature(self, text: str) -> str | None:
        matched_lines: list[str] = []
        for pattern in self._patterns:
            m = pattern.search(text)
            if m:
                start = text.rfind("\n", 0, m.start()) + 1
                end = text.find("\n", m.end())
                line = text[start : len(text) if end == -1 else end].strip()
                # Normalizza numeri di riga volatili/memory address per riconoscere lo stesso errore
                normalized = re.sub(r"0x[0-9a-fA-F]+", "0xADDR", line)[:180]
                matched_lines.append(normalized)
        if not matched_lines:
            return None
        return hashlib.blake2b("|".join(matched_lines).encode("utf-8"), digest_size=6).hexdigest()

    def observe_turn(
        self,
        messages: list[dict[str, Any]],
        explicit_session_id: str | None = None,
    ) -> TurnObservation:
        now = time.monotonic()
        self._evict_expired(now)

        key = self.derive_session_key(messages, explicit_session_id)
        state = self._sessions.get(key)
        if state is None:
            state = SessionState(session_key=key)
            self._sessions[key] = state
        else:
            self._sessions.move_to_end(key)
        state.last_seen_ts = now

        msg_count = len(messages)
        last_msg = messages[-1] if messages else {}
        last_text = extract_message_text(last_msg)
        tail_hash = hashlib.blake2b(last_text.encode("utf-8", "ignore"), digest_size=8).hexdigest()

        # Guard anti-retry/rigenerazione: stessa lunghezza (o minore) e stessa coda -> non avanza contatori
        is_retry = (msg_count <= state.last_msg_count) and (tail_hash == state.last_tail_hash)
        prev_request_id = state.last_request_id

        # Estrae eventuale errore SOLO dall'ultimo turno (mai rileggendo errori vecchi nella storia)
        last_kind = classify_message(last_msg)
        latest_error_sig: str | None = None
        if last_kind in (TurnKind.TOOL_OUTPUT, TurnKind.HUMAN_USER):
            latest_error_sig = self.extract_error_signature(last_text)

        if is_retry:
            return TurnObservation(
                session_key=key,
                is_retry=True,
                latest_error_sig=latest_error_sig,
                repeated_prev_error=False,
                breaker_tripped=False,
                breaker_reason=None,
                prev_request_id=prev_request_id,
                sticky_tier=state.sticky_tier,
                total_consults=state.total_consults,
                locked_tool_profile=state.locked_tool_profile,
                err_streak=max(state.same_error_streak, state.consecutive_error_turns),
                last_effort=state.last_effort,
            )

        repeated_prev_error = bool(latest_error_sig and latest_error_sig == state.last_error_sig)
        breaker_tripped = False
        breaker_reason: str | None = None
        demoted_now = False

        if latest_error_sig:
            state.consecutive_error_turns += 1
            state.clean_turns_since_escalation = 0
            if repeated_prev_error:
                state.same_error_streak += 1
            else:
                state.same_error_streak = 1
                state.last_error_sig = latest_error_sig

            if state.same_error_streak >= self._cfg.failure_threshold:
                breaker_tripped = True
                breaker_reason = f"Stesso errore ripetuto {state.same_error_streak} volte (sig={latest_error_sig})"
            elif state.consecutive_error_turns >= self._cfg.failure_threshold + 1:
                breaker_tripped = True
                breaker_reason = f"{state.consecutive_error_turns} turni consecutivi in errore"
        else:
            state.consecutive_error_turns = 0
            state.same_error_streak = 0
            state.last_error_sig = None

            # Isteresi: si scende da ARCHITECT_MOE solo dopo N turni puliti consecutivi
            if state.sticky_tier == TierName.ARCHITECT_MOE:
                state.clean_turns_since_escalation += 1
                if state.clean_turns_since_escalation >= self._cfg.clean_turns_to_demote:
                    state.sticky_tier = TierName.WORKER_FAST
                    state.clean_turns_since_escalation = 0
                    demoted_now = True

        state.last_msg_count = msg_count
        state.last_tail_hash = tail_hash

        return TurnObservation(
            session_key=key,
            is_retry=False,
            latest_error_sig=latest_error_sig,
            repeated_prev_error=repeated_prev_error,
            breaker_tripped=breaker_tripped,
            breaker_reason=breaker_reason,
            prev_request_id=prev_request_id,
            sticky_tier=state.sticky_tier,
            total_consults=state.total_consults,
            locked_tool_profile=state.locked_tool_profile,
            demoted_now=demoted_now,
            err_streak=max(state.same_error_streak, state.consecutive_error_turns),
            last_effort=state.last_effort,
        )

    def record_effort(self, session_key: str, effort: str) -> None:
        """Memorizza l'ultimo effort eseguito per la sessione (usato nel probe header)."""
        state = self._sessions.get(session_key)
        if state:
            state.last_effort = effort

    def set_sticky_tier(self, session_key: str, tier: TierName) -> None:
        state = self._sessions.get(session_key)
        if state:
            state.sticky_tier = tier
            if tier == TierName.ARCHITECT_MOE:
                state.clean_turns_since_escalation = 0

    def lock_tool_profile(self, session_key: str, profile: ToolProfile) -> None:
        """Blocca il profilo tool nella sessione per non invalidare la prefix cache tra turni."""
        state = self._sessions.get(session_key)
        if state and profile != ToolProfile.NONE:
            if state.locked_tool_profile is None or profile == ToolProfile.FULL:
                state.locked_tool_profile = profile

    def record_request_id(
        self,
        session_key: str,
        request_id: str,
        consult_used: bool = False,
        *,
        consult_attempted: bool = False,
        consult_succeeded: bool | None = None,
    ) -> None:
        state = self._sessions.get(session_key)
        if not state:
            return
        state.last_request_id = request_id
        if consult_used and not consult_attempted:
            consult_attempted = True
            if consult_succeeded is None:
                consult_succeeded = True
        if consult_attempted:
            state.consult_attempts += 1
            state.total_consults = state.consult_attempts
        if consult_succeeded:
            state.consult_successes += 1
            # Reset dello streak solo su consulto riuscito: su timeout/fallimento scala al turno successivo
            state.same_error_streak = 0
            state.consecutive_error_turns = 0

    def record_consult_outcome(self, session_key: str, succeeded: bool) -> None:
        state = self._sessions.get(session_key)
        if not state:
            return
        state.consult_attempts += 1
        state.total_consults = state.consult_attempts
        if succeeded:
            state.consult_successes += 1
            state.same_error_streak = 0
            state.consecutive_error_turns = 0

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "active_sessions": len(self._sessions),
            "sticky_architect_sessions": sum(
                1 for s in self._sessions.values() if s.sticky_tier == TierName.ARCHITECT_MOE
            ),
        }
