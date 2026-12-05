"""Anello in-memory di telemetria live compatta (senza prompt, risposte o segreti)."""
from __future__ import annotations

import collections
import threading
import time
from typing import Any


class LiveTelemetryRing:
    """Ring buffer thread-safe degli ultimi N turni completati e delle richieste attive."""

    def __init__(self, maxlen: int = 32) -> None:
        self._lock = threading.Lock()
        self._recent: collections.deque[dict[str, Any]] = collections.deque(maxlen=max(1, maxlen))
        self._active_requests = 0
        self._total_completed = 0
        self._low_tps_streak = 0
        self._last_tps_diagnosis: list[str] = []

    def request_started(self) -> None:
        with self._lock:
            self._active_requests += 1

    def request_finished(
        self,
        *,
        request_id: str,
        outcome: str,
        tier: str,
        decode_tps: float | None = None,
        ttft_ms: float | None = None,
        cache_hit_ratio: float | None = None,
        prompt_tokens: int | None = None,
        cache_tokens: int | None = None,
        is_sidecar: bool = False,
        low_tps_streak: int | None = None,
        tps_diagnosis: list[str] | None = None,
    ) -> None:
        entry = {
            "ts": round(time.time(), 2),
            "req_id": str(request_id)[:8],
            "outcome": str(outcome),
            "tier": str(tier),
            "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
            "ttft_ms": round(float(ttft_ms), 1) if ttft_ms is not None else None,
            "cache_hit_ratio": round(float(cache_hit_ratio), 4) if cache_hit_ratio is not None else None,
            "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
            "cache_tokens": int(cache_tokens) if cache_tokens is not None else None,
            "sidecar": bool(is_sidecar),
        }
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self._total_completed += 1
            self._recent.append(entry)
            if low_tps_streak is not None:
                self._low_tps_streak = int(low_tps_streak)
            if tps_diagnosis is not None:
                self._last_tps_diagnosis = list(tps_diagnosis)

    def snapshot(self, limit: int = 12) -> dict[str, Any]:
        with self._lock:
            items = list(self._recent)
            active = self._active_requests
            total = self._total_completed
            streak = self._low_tps_streak
            diag = list(self._last_tps_diagnosis)

        tps_vals = [it["decode_tps"] for it in items if it.get("decode_tps") is not None and not it.get("sidecar")]
        hit_vals = [it["cache_hit_ratio"] for it in items if it.get("cache_hit_ratio") is not None and not it.get("sidecar")]
        avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
        last_tps = tps_vals[-1] if tps_vals else None
        avg_hit = round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None

        capped = items[-max(1, limit):] if limit > 0 else []
        capped.reverse()  # Più recente prima

        return {
            "active_requests": active,
            "total_completed": total,
            "avg_decode_tps": avg_tps,
            "last_decode_tps": last_tps,
            "avg_cache_hit_ratio": avg_hit,
            "low_tps_streak": streak,
            "last_tps_diagnosis": diag,
            "recent": capped,
        }
