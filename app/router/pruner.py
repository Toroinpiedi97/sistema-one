from __future__ import annotations

import copy
import hashlib
import re
from typing import Any

from app.config import PruningConfig
from app.router.inspector import classify_message, is_file_read_message
from app.schemas import TurnKind, estimate_message_tokens, extract_message_text

_SIGNAL_LINE = re.compile(r"(?i)(error|exception|traceback|failed|panic|warn|exit code|line \d+)")


class MonotonicContextPruner:
    """Potatura monotona, deterministica e prefix-cache friendly basata su età a epoche."""

    def __init__(self, max_cache_entries: int = 2048) -> None:
        # Chiave: (session_key, msg_index, raw_hash) -> testo potato congelato
        self._frozen: dict[tuple[str, int, str], str] = {}
        self._max_entries = max_cache_entries

    def _compact_tool_output(self, raw: str) -> str:
        lines = raw.splitlines()
        if len(lines) <= 28:
            return raw
        head = lines[:10]
        tail = lines[-12:]
        signals = [ln for ln in lines[10:-12] if _SIGNAL_LINE.search(ln)][:16]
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
    ) -> tuple[list[dict[str, Any]], int]:
        """Restituisce (messages_pruned, tokens_risparmiati)."""
        if not cfg.enabled or len(messages) <= cfg.keep_recent_turns + 1:
            return messages, 0

        # Confine quantizzato a epoche (es. 0, 4, 8, 12...) -> prefisso immutabile fra due scatti
        raw_cutoff = len(messages) - cfg.keep_recent_turns
        epoch_cutoff = (raw_cutoff // cfg.epoch_stride) * cfg.epoch_stride
        if epoch_cutoff <= 1:
            return messages, 0

        pruned = copy.deepcopy(messages)
        saved_tokens = 0

        for idx in range(1, epoch_cutoff):
            msg = pruned[idx]
            if classify_message(msg) != TurnKind.TOOL_OUTPUT:
                continue
            if cfg.never_prune_file_reads and is_file_read_message(msg):
                continue

            raw = extract_message_text(msg)
            raw_tokens = estimate_message_tokens(msg)
            if raw_tokens < cfg.min_tokens_to_prune:
                continue

            raw_hash = hashlib.blake2b(raw.encode("utf-8", "ignore"), digest_size=8).hexdigest()
            cache_key = (session_key, idx, raw_hash)

            compact = self._frozen.get(cache_key)
            if compact is None:
                compact = self._compact_tool_output(raw)
                if len(self._frozen) >= self._max_entries:
                    self._frozen.clear()
                self._frozen[cache_key] = compact

            if len(compact) < len(raw):
                msg["content"] = compact
                saved_tokens += max(0, raw_tokens - estimate_message_tokens(msg))

        return pruned, saved_tokens
