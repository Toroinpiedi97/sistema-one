"""Anello in-memory di telemetria live compatta (senza prompt, risposte o segreti)."""
from __future__ import annotations

import collections
import threading
import time
from typing import Any


class LiveTelemetryRing:
    """Ring buffer thread-safe degli ultimi N turni completati e delle richieste attive."""

    def __init__(
        self,
        maxlen: int = 32,
        *,
        context_limit: int = 32768,
        thinking_override: str = "auto",
        active_engine: str | None = None,
        active_model: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._recent: collections.deque[dict[str, Any]] = collections.deque(maxlen=max(1, maxlen))
        self._active_requests = 0
        self._total_completed = 0
        self._low_tps_streak = 0
        self._last_tps_diagnosis: list[str] = []
        self._context_limit = max(1, int(context_limit))
        self._thinking_override = str(thinking_override or "auto").lower()
        self._active_engine = active_engine
        self._active_model = active_model

    def set_context_limit(self, context_limit: int) -> None:
        with self._lock:
            self._context_limit = max(1, int(context_limit))

    def set_backend_info(self, engine: str | None, model: str | None) -> None:
        with self._lock:
            self._active_engine = engine
            self._active_model = model

    def set_thinking_override(self, mode: str) -> None:
        with self._lock:
            self._thinking_override = str(mode or "auto").lower()

    def get_thinking_override(self) -> str:
        with self._lock:
            return self._thinking_override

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
        predicted_tokens: int | None = None,
        is_sidecar: bool = False,
        thinking_enabled: bool | None = None,
        complexity: str | None = None,
        low_tps_streak: int | None = None,
        tps_diagnosis: list[str] | None = None,
        engine: str | None = None,
        model: str | None = None,
        finish_reason: str | None = None,
    ) -> None:
        ctx_tokens: int | None = None
        if prompt_tokens is not None or cache_tokens is not None or predicted_tokens is not None:
            ctx_tokens = int(prompt_tokens or 0) + int(cache_tokens or 0) + int(predicted_tokens or 0)

        entry = {
            "ts": round(time.time(), 2),
            "req_id": str(request_id)[:8],
            "outcome": str(outcome),
            "tier": str(tier),
            "engine": engine,
            "model": model,
            "finish_reason": finish_reason,
            "decode_tps": round(float(decode_tps), 2) if decode_tps is not None else None,
            "ttft_ms": round(float(ttft_ms), 1) if ttft_ms is not None else None,
            "cache_hit_ratio": round(float(cache_hit_ratio), 4) if cache_hit_ratio is not None else None,
            "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else None,
            "cache_tokens": int(cache_tokens) if cache_tokens is not None else None,
            "predicted_tokens": int(predicted_tokens) if predicted_tokens is not None else None,
            "context_tokens": ctx_tokens,
            "sidecar": bool(is_sidecar),
            "thinking": bool(thinking_enabled) if thinking_enabled is not None else None,
            "complexity": str(complexity) if complexity is not None else None,
        }
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            self._total_completed += 1
            self._recent.append(entry)
            if engine:
                self._active_engine = engine
            if model:
                self._active_model = model
            if low_tps_streak is not None:
                self._low_tps_streak = int(low_tps_streak)
            if tps_diagnosis is not None:
                self._last_tps_diagnosis = list(tps_diagnosis)

    @staticmethod
    def _classify_context(pct: float | None) -> str:
        if pct is None:
            return "unknown"
        if pct >= 85.0:
            return "critical"
        if pct >= 70.0:
            return "warn"
        return "ok"

    def snapshot(self, limit: int = 12) -> dict[str, Any]:
        with self._lock:
            items = list(self._recent)
            active = self._active_requests
            total = self._total_completed
            streak = self._low_tps_streak
            diag = list(self._last_tps_diagnosis)
            ctx_limit = self._context_limit
            think_override = self._thinking_override
            active_engine = self._active_engine
            active_model = self._active_model

        non_sidecar = [it for it in items if not it.get("sidecar")]
        tps_vals = [it["decode_tps"] for it in non_sidecar if it.get("decode_tps") is not None]
        hit_vals = [it["cache_hit_ratio"] for it in non_sidecar if it.get("cache_hit_ratio") is not None]
        ctx_vals = [it["context_tokens"] for it in non_sidecar if it.get("context_tokens") is not None]
        think_vals = [it["thinking"] for it in non_sidecar if it.get("thinking") is not None]

        avg_tps = round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
        last_tps = tps_vals[-1] if tps_vals else None
        avg_hit = round(sum(hit_vals) / len(hit_vals), 4) if hit_vals else None

        ctx_used = ctx_vals[-1] if ctx_vals else None
        ctx_pct = round(min(999.9, (ctx_used / ctx_limit) * 100.0), 1) if ctx_used is not None else None
        ctx_status = self._classify_context(ctx_pct)

        last_thinking = think_vals[-1] if think_vals else None
        thinking_on_ratio = (
            round(sum(1 for v in think_vals if v) / len(think_vals), 3) if think_vals else None
        )

        capped = items[-max(1, limit):] if limit > 0 else []
        capped.reverse()

        return {
            "active_engine": active_engine,
            "active_model": active_model,
            "active_requests": active,
            "total_completed": total,
            "avg_decode_tps": avg_tps,
            "last_decode_tps": last_tps,
            "avg_cache_hit_ratio": avg_hit,
            "context_used_tokens": ctx_used,
            "context_limit_tokens": ctx_limit,
            "context_pct": ctx_pct,
            "context_status": ctx_status,
            "thinking_override": think_override,
            "last_thinking_enabled": last_thinking,
            "thinking_on_ratio": thinking_on_ratio,
            "low_tps_streak": streak,
            "last_tps_diagnosis": diag,
            "recent": capped,
        }

