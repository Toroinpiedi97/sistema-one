from __future__ import annotations

import copy
import hashlib
import re
from typing import Any

from app.config import PruningConfig
from app.router.inspector import classify_message, is_file_read_message
from app.schemas import PruningLevel, TurnKind, estimate_message_tokens, extract_message_text

_SIGNAL_LINE = re.compile(r"(?i)(error|exception|traceback|failed|panic|warn|exit code|line \d+|ts\d{4}|eslint)")


class MonotonicContextPruner:
    """Potatura monotona, deterministica e prefix-cache friendly basata su età a epoche e livello Laya."""

    def __init__(self, max_cache_entries: int = 2048) -> None:
        # Chiave: (session_key, msg_index, raw_hash, level) -> testo potato congelato
        self._frozen: dict[tuple[str, int, str, str], str] = {}
        self._max_entries = max_cache_entries

    def _compact_tool_output(self, raw: str, *, aggressive: bool = False) -> str:
        lines = raw.splitlines()
        min_lines = 18 if aggressive else 28
        if len(lines) <= min_lines:
            return raw
        head_n = 6 if aggressive else 10
        tail_n = 8 if aggressive else 12
        max_signals = 10 if aggressive else 16
        head = lines[:head_n]
        tail = lines[-tail_n:]
        signals = [ln for ln in lines[head_n:-tail_n] if _SIGNAL_LINE.search(ln)][:max_signals]
        omitted = len(lines) - len(head) - len(tail)
        parts = [
            *head,
            f"\n... [SysRouter: potate {omitted} righe di output storico] ...",
            *(["[Segnali conservati]:", *signals] if signals else []),
            *tail,
        ]
        return "\n".join(parts)

    def apply(
        self,
        session_key: str,
        messages: list[dict[str, Any]],
        cfg: PruningConfig,
        *,
        level: PruningLevel = PruningLevel.EPOCH_STANDARD,
    ) -> tuple[list[dict[str, Any]], int]:
        """Restituisce (messages_pruned, tokens_risparmiati)."""
        if not cfg.enabled:
            return messages, 0

        if level == PruningLevel.MINIMAL:
            keep_recent = cfg.keep_recent_turns + 4
            min_tokens = int(cfg.min_tokens_to_prune * 1.5)
            aggressive = False
        elif level == PruningLevel.AGGRESSIVE:
            keep_recent = max(3, cfg.keep_recent_turns - 2)
            min_tokens = max(160, int(cfg.min_tokens_to_prune * 0.6))
            aggressive = True
        else:
            keep_recent = cfg.keep_recent_turns
            min_tokens = cfg.min_tokens_to_prune
            aggressive = False

        if len(messages) <= keep_recent + 1:
            return messages, 0

        # Confine quantizzato a epoche (es. 0, 4, 8, 12...) -> prefisso immutabile fra due scatti
        raw_cutoff = len(messages) - keep_recent
        epoch_cutoff = (raw_cutoff // cfg.epoch_stride) * cfg.epoch_stride
        if epoch_cutoff <= 1:
            return messages, 0

        pruned = copy.deepcopy(messages)
        saved_tokens = 0

        for idx in range(1, epoch_cutoff):
            msg = pruned[idx]
            if classify_message(msg) != TurnKind.TOOL_OUTPUT:
                continue
            # Regola ferrea: MAI potare read_file (salva i diff SEARCH/REPLACE)
            if cfg.never_prune_file_reads and is_file_read_message(msg):
                continue

            raw = extract_message_text(msg)
            raw_tokens = estimate_message_tokens(msg)
            if raw_tokens < min_tokens:
                continue

            raw_hash = hashlib.blake2b(raw.encode("utf-8", "ignore"), digest_size=8).hexdigest()
            cache_key = (session_key, idx, raw_hash, level.value)

            compact = self._frozen.get(cache_key)
            if compact is None:
                compact = self._compact_tool_output(raw, aggressive=aggressive)
                if len(self._frozen) >= self._max_entries:
                    self._frozen.clear()
                self._frozen[cache_key] = compact

            if len(compact) < len(raw):
                msg["content"] = compact
                saved_tokens += max(0, raw_tokens - estimate_message_tokens(msg))

        return pruned, saved_tokens
