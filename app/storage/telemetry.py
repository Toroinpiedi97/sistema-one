from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import threading
import time
from typing import Any

from app.schemas import RouteDecision

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer_secret", re.compile(r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE)),
    ("jwt_token", re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])")),
    ("nvidia_api_key", re.compile(r"(?<![A-Za-z0-9])nvapi-[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])")),
    ("api_key", re.compile(r"(?<![A-Za-z0-9])(?:sk-(?:proj-|or-v1-)?|rk_live_|pk_live_)[A-Za-z0-9_\-]{16,}(?![A-Za-z0-9_\-])")),
    ("github_token", re.compile(r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})(?![A-Za-z0-9_])")),
    ("google_key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{20,}(?![A-Za-z0-9_\-])")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?")),
)

_SECRET_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._\-+/=]{8,}", re.IGNORECASE), "Bearer [REDACTED]"),
    (re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{8,}(?![A-Za-z0-9_\-])"), "[REDACTED_JWT]"),
    (re.compile(r"(?<![A-Za-z0-9])(nvapi-[A-Za-z0-9_\-]{16,})(?![A-Za-z0-9_\-])"), "[REDACTED_NVIDIA_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9])((?:sk-(?:proj-|or-v1-)?|rk_live_|pk_live_)[A-Za-z0-9_\-]{16,})(?![A-Za-z0-9_\-])"), "[REDACTED_KEY]"),
    (re.compile(r"(?<![A-Za-z0-9])((?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}))(?![A-Za-z0-9_])"), "[REDACTED_GH]"),
    (re.compile(r"(?<![A-Za-z0-9])(AIza[0-9A-Za-z_\-]{20,})(?![A-Za-z0-9_\-])"), "[REDACTED_GOOGLE]"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?"), "[REDACTED_PRIVATE_KEY]"),
    (re.compile(r"(https?://[^/\s:@]+:)([^/\s@]+)(@)"), r"\1[REDACTED]\3"),
)

_MIGRATIONS: tuple[tuple[str, str], ...] = (
    ("probe_snippet", "TEXT"),
    ("complexity", "TEXT NOT NULL DEFAULT 'standard'"),
    ("tool_profile", "TEXT NOT NULL DEFAULT 'full'"),
    ("pruning_level", "TEXT NOT NULL DEFAULT 'epoch_standard'"),
    ("thinking_enabled", "INTEGER NOT NULL DEFAULT 0"),
    ("abstained", "INTEGER NOT NULL DEFAULT 0"),
    ("saved_tool_tokens", "INTEGER NOT NULL DEFAULT 0"),
    ("prompt_tokens_real", "INTEGER"),
    ("cache_tokens", "INTEGER"),
    ("decode_tps", "REAL"),
    ("thinking_budget_tokens", "INTEGER"),
    ("thinking_tokens", "INTEGER"),
    ("output_tokens", "INTEGER"),
    ("had_tool_calls", "INTEGER NOT NULL DEFAULT 0"),
    ("likely_overrouted", "INTEGER NOT NULL DEFAULT 0"),
    ("is_manual_override", "INTEGER NOT NULL DEFAULT 0"),
    ("gold_label", "TEXT"),
    ("system1_backend", "TEXT"),
    ("system1_latency_ms", "REAL"),
    ("system1_scores_json", "TEXT"),
    ("baseline_effort", "TEXT"),
    ("shadow_effort", "TEXT"),
    ("engine", "TEXT"),
    ("model", "TEXT"),
    ("finish_reason", "TEXT"),
    ("empty_content_on_length", "INTEGER NOT NULL DEFAULT 0"),
    ("truncated_tool_call", "INTEGER NOT NULL DEFAULT 0"),
)


def redact_secrets(text: str) -> str:
    """Oscura API key, JWT, Bearer token, private key e password negli URL prima della persistenza su SQLite."""
    out = text
    for pattern, replacement in _SECRET_REPLACEMENTS:
        out = pattern.sub(replacement, out)
    return out


class TelemetryDB:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._init_schema_unlocked()

    def _init_schema_unlocked(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS routing_events (
                request_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                session_key TEXT NOT NULL,
                decided_tier TEXT NOT NULL,
                executed_tier TEXT NOT NULL,
                mode TEXT NOT NULL,
                source TEXT NOT NULL,
                shadow_active INTEGER NOT NULL,
                p_architect REAL,
                complexity TEXT NOT NULL DEFAULT 'standard',
                tool_profile TEXT NOT NULL DEFAULT 'full',
                pruning_level TEXT NOT NULL DEFAULT 'epoch_standard',
                thinking_enabled INTEGER NOT NULL DEFAULT 0,
                thinking_budget_tokens INTEGER,
                abstained INTEGER NOT NULL DEFAULT 0,
                is_manual_override INTEGER NOT NULL DEFAULT 0,
                gold_label TEXT,
                system1_backend TEXT,
                system1_latency_ms REAL,
                system1_scores_json TEXT,
                baseline_effort TEXT,
                shadow_effort TEXT,
                router_latency_ms REAL NOT NULL,
                consult_latency_ms REAL NOT NULL,
                ttft_ms REAL,
                total_latency_ms REAL,
                prompt_tokens_est INTEGER NOT NULL,
                prompt_tokens_real INTEGER,
                cache_tokens INTEGER,
                decode_tps REAL,
                thinking_tokens INTEGER,
                output_tokens INTEGER,
                had_tool_calls INTEGER NOT NULL DEFAULT 0,
                likely_overrouted INTEGER NOT NULL DEFAULT 0,
                pruned_tokens INTEGER NOT NULL,
                saved_tool_tokens INTEGER NOT NULL DEFAULT 0,
                vram_switched INTEGER NOT NULL,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                had_input_error INTEGER NOT NULL,
                outcome_status TEXT NOT NULL DEFAULT 'pending',
                next_turn_had_error INTEGER,
                next_turn_repeated_error INTEGER,
                reason TEXT NOT NULL,
                probe_snippet TEXT
            );
            """
        )
        cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(routing_events);").fetchall()
        }
        for col_name, col_def in _MIGRATIONS:
            if col_name not in cols:
                self._conn.execute(f"ALTER TABLE routing_events ADD COLUMN {col_name} {col_def};")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_ts ON routing_events(ts DESC);")
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_events_engine_model ON routing_events(engine, model);")
        self._conn.commit()

    def _insert_sync(
        self,
        request_id: str,
        session_key: str,
        decision: RouteDecision,
        prompt_tokens_est: int,
        had_input_error: bool,
        probe_snippet: str | None = None,
        engine: str | None = None,
        model: str | None = None,
    ) -> None:
        safe_probe = redact_secrets(probe_snippet)[:1400] if probe_snippet else None
        scores_json = (
            json.dumps(decision.system1_scores, ensure_ascii=False)
            if decision.system1_scores is not None
            else None
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_events (
                    request_id, ts, session_key, engine, model, decided_tier, executed_tier, mode, source,
                    shadow_active, p_architect, complexity, tool_profile, pruning_level,
                    thinking_enabled, thinking_budget_tokens, abstained,
                    is_manual_override, gold_label, system1_backend, system1_latency_ms,
                    system1_scores_json, baseline_effort, shadow_effort,
                    router_latency_ms, consult_latency_ms,
                    prompt_tokens_est, pruned_tokens, saved_tool_tokens, vram_switched,
                    had_input_error, reason, probe_snippet
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    time.time(),
                    session_key,
                    engine,
                    model,
                    decision.decided_tier.value,
                    decision.executed_tier.value,
                    decision.mode.value,
                    decision.source.value,
                    int(decision.shadow_active),
                    decision.p_architect,
                    decision.complexity.value,
                    decision.tool_profile.value,
                    decision.pruning_level.value,
                    int(decision.thinking_enabled),
                    decision.thinking_budget_tokens,
                    int(decision.abstained),
                    int(decision.is_manual_override),
                    decision.gold_label,
                    decision.system1_backend,
                    round(decision.system1_latency_ms, 2) if decision.system1_latency_ms is not None else None,
                    scores_json,
                    decision.baseline_effort,
                    decision.shadow_effort,
                    round(decision.router_latency_ms, 2),
                    round(decision.consult_latency_ms, 2),
                    prompt_tokens_est,
                    decision.pruned_tokens,
                    decision.saved_tool_tokens,
                    int(decision.vram_switched),
                    int(had_input_error),
                    decision.reason[:200],
                    safe_probe,
                ),
            )
            self._conn.commit()

    async def record_start(
        self,
        request_id: str,
        session_key: str,
        decision: RouteDecision,
        prompt_tokens_est: int,
        had_input_error: bool,
        probe_snippet: str | None = None,
        *,
        engine: str | None = None,
        model: str | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._insert_sync,
            request_id,
            session_key,
            decision,
            prompt_tokens_est,
            had_input_error,
            probe_snippet,
            engine,
            model,
        )

    def _finish_sync(
        self,
        request_id: str,
        outcome_status: str,
        ttft_ms: float | None,
        total_latency_ms: float,
        fallback_used: bool,
        executed_tier: str,
        prompt_tokens_real: int | None = None,
        cache_tokens: int | None = None,
        decode_tps: float | None = None,
        thinking_tokens: int | None = None,
        output_tokens: int | None = None,
        had_tool_calls: bool = False,
        likely_overrouted: bool = False,
        finish_reason: str | None = None,
        empty_content_on_length: bool = False,
        truncated_tool_call: bool = False,
        engine: str | None = None,
        model: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE routing_events
                SET outcome_status = ?, ttft_ms = ?, total_latency_ms = ?,
                    fallback_used = ?, executed_tier = ?,
                    prompt_tokens_real = ?, cache_tokens = ?, decode_tps = ?,
                    thinking_tokens = ?, output_tokens = ?,
                    had_tool_calls = ?, likely_overrouted = ?,
                    finish_reason = ?, empty_content_on_length = ?, truncated_tool_call = ?,
                    engine = COALESCE(?, engine), model = COALESCE(?, model)
                WHERE request_id = ?
                """,
                (
                    outcome_status,
                    round(ttft_ms, 2) if ttft_ms is not None else None,
                    round(total_latency_ms, 2),
                    int(fallback_used),
                    executed_tier,
                    prompt_tokens_real,
                    cache_tokens,
                    round(decode_tps, 2) if decode_tps is not None else None,
                    thinking_tokens,
                    output_tokens,
                    int(had_tool_calls),
                    int(likely_overrouted),
                    finish_reason,
                    int(empty_content_on_length),
                    int(truncated_tool_call),
                    engine,
                    model,
                    request_id,
                ),
            )
            self._conn.commit()

    async def record_finish(
        self,
        request_id: str,
        outcome_status: str,
        ttft_ms: float | None,
        total_latency_ms: float,
        fallback_used: bool,
        executed_tier: str,
        prompt_tokens_real: int | None = None,
        cache_tokens: int | None = None,
        decode_tps: float | None = None,
        thinking_tokens: int | None = None,
        output_tokens: int | None = None,
        had_tool_calls: bool = False,
        likely_overrouted: bool = False,
        finish_reason: str | None = None,
        empty_content_on_length: bool = False,
        truncated_tool_call: bool = False,
        engine: str | None = None,
        model: str | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._finish_sync,
            request_id,
            outcome_status,
            ttft_ms,
            total_latency_ms,
            fallback_used,
            executed_tier,
            prompt_tokens_real,
            cache_tokens,
            decode_tps,
            thinking_tokens,
            output_tokens,
            had_tool_calls,
            likely_overrouted,
            finish_reason,
            empty_content_on_length,
            truncated_tool_call,
            engine,
            model,
        )

    def _label_prev_sync(self, prev_request_id: str, had_error: bool, repeated_error: bool) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE routing_events
                SET next_turn_had_error = ?, next_turn_repeated_error = ?
                WHERE request_id = ?
                """,
                (int(had_error), int(repeated_error), prev_request_id),
            )
            self._conn.commit()

    async def label_previous_turn(
        self,
        prev_request_id: str | None,
        had_error: bool,
        repeated_error: bool,
    ) -> None:
        if not prev_request_id:
            return
        await asyncio.to_thread(self._label_prev_sync, prev_request_id, had_error, repeated_error)

    def _query_system1_summary(self) -> dict[str, Any]:
        backend_rows = self._conn.execute(
            """
            SELECT COALESCE(system1_backend, 'none') AS backend,
                   COUNT(*) AS n,
                   ROUND(AVG(system1_latency_ms), 1) AS avg_s1_ms
            FROM routing_events
            WHERE system1_backend IS NOT NULL
            GROUP BY system1_backend
            """
        ).fetchall()
        shadow_row = self._conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN shadow_active = 1 AND shadow_effort IS NOT NULL THEN 1 ELSE 0 END), 0) AS shadow_turns,
                COALESCE(SUM(CASE WHEN shadow_active = 1 AND shadow_effort IS NOT NULL AND shadow_effort = baseline_effort THEN 1 ELSE 0 END), 0) AS agreements,
                COALESCE(SUM(CASE WHEN likely_overrouted = 1 THEN 1 ELSE 0 END), 0) AS overrouted_turns,
                COALESCE(SUM(CASE WHEN is_manual_override = 1 THEN 1 ELSE 0 END), 0) AS gold_override_turns
            FROM routing_events
            """
        ).fetchone()
        shadow_n = int(shadow_row["shadow_turns"] or 0) if shadow_row else 0
        agree_n = int(shadow_row["agreements"] or 0) if shadow_row else 0
        agreement_rate = round(agree_n / shadow_n, 4) if shadow_n > 0 else None
        return {
            "by_backend": [dict(r) for r in backend_rows],
            "shadow_turns": shadow_n,
            "shadow_agreement_rate": agreement_rate,
            "likely_overrouted_turns": int(shadow_row["overrouted_turns"] or 0) if shadow_row else 0,
            "gold_override_turns": int(shadow_row["gold_override_turns"] or 0) if shadow_row else 0,
        }

    def _query_engine_summary(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            SELECT COALESCE(engine, 'unknown') AS engine,
                   COALESCE(model, 'unknown') AS model,
                   COUNT(*) AS n,
                   ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms,
                   ROUND(AVG(decode_tps), 2) AS avg_decode_tps,
                   ROUND(AVG(decode_tps), 2) AS tok_per_s,
                   ROUND(
                       AVG(
                           CASE
                               WHEN cache_tokens IS NOT NULL AND prompt_tokens_real IS NOT NULL
                                    AND (prompt_tokens_real + cache_tokens) > 0
                               THEN CAST(cache_tokens AS REAL) / (prompt_tokens_real + cache_tokens)
                               ELSE NULL
                           END
                       ),
                       4
                   ) AS avg_cache_hit_ratio,
                   SUM(had_tool_calls) AS tool_call_turns,
                   SUM(empty_content_on_length) AS empty_on_length_turns,
                   SUM(truncated_tool_call) AS truncated_tool_turns,
                   ROUND(AVG(next_turn_repeated_error), 3) AS repeat_error_rate
            FROM routing_events
            GROUP BY engine, model
            ORDER BY n DESC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def _calibration_sync(self, retrain_min_samples: int) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT executed_tier, mode,
                       COUNT(*) AS n,
                       ROUND(AVG(router_latency_ms), 1) AS avg_router_ms,
                       ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms,
                       ROUND(AVG(total_latency_ms), 1) AS avg_total_ms,
                       ROUND(AVG(thinking_tokens), 1) AS avg_thinking_tokens,
                       ROUND(AVG(output_tokens), 1) AS avg_output_tokens,
                       SUM(pruned_tokens) AS total_pruned_tokens,
                       SUM(saved_tool_tokens) AS total_saved_tool_tokens,
                       ROUND(AVG(next_turn_repeated_error), 3) AS repeat_error_rate,
                       SUM(CASE WHEN outcome_status = 'client_cancelled' THEN 1 ELSE 0 END) AS cancelled
                FROM routing_events
                GROUP BY executed_tier, mode
                """
            ).fetchall()

            savings_row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    SUM(CASE WHEN next_turn_repeated_error IS NOT NULL OR is_manual_override = 1 THEN 1 ELSE 0 END) AS labeled_events,
                    COALESCE(SUM(pruned_tokens), 0) AS total_pruned_tokens,
                    COALESCE(SUM(saved_tool_tokens), 0) AS total_saved_tool_tokens,
                    COALESCE(SUM(vram_switched), 0) AS total_vram_switches
                FROM routing_events
                """
            ).fetchone()

            llama_row = self._conn.execute(
                """
                SELECT
                    SUM(CASE WHEN decode_tps IS NOT NULL OR cache_tokens IS NOT NULL THEN 1 ELSE 0 END) AS measured_events,
                    ROUND(
                        AVG(
                            CASE
                                WHEN cache_tokens IS NOT NULL AND prompt_tokens_real IS NOT NULL
                                     AND (prompt_tokens_real + cache_tokens) > 0
                                THEN CAST(cache_tokens AS REAL) / (prompt_tokens_real + cache_tokens)
                                ELSE NULL
                            END
                        ),
                        4
                    ) AS avg_cache_hit_ratio,
                    ROUND(AVG(decode_tps), 2) AS avg_decode_tps
                FROM routing_events
                """
            ).fetchone()

            buckets = self._conn.execute(
                """
                SELECT
                    CASE
                        WHEN p_architect < 0.2 THEN '0.0-0.2'
                        WHEN p_architect < 0.4 THEN '0.2-0.4'
                        WHEN p_architect < 0.5 THEN '0.4-0.5'
                        WHEN p_architect < 0.6 THEN '0.5-0.6'
                        WHEN p_architect < 0.75 THEN '0.6-0.75'
                        ELSE '0.75-1.0'
                    END AS p_bucket,
                    COUNT(*) AS n,
                    ROUND(AVG(next_turn_had_error), 3) AS next_error_rate,
                    ROUND(AVG(next_turn_repeated_error), 3) AS repeat_error_rate
                FROM routing_events
                WHERE p_architect IS NOT NULL AND next_turn_repeated_error IS NOT NULL
                GROUP BY p_bucket
                ORDER BY p_bucket ASC
                """
            ).fetchall()

            recent = self._conn.execute(
                """
                SELECT request_id, engine, model, decided_tier, executed_tier, mode, source, complexity,
                       thinking_budget_tokens, thinking_tokens, output_tokens, had_tool_calls,
                       likely_overrouted, finish_reason, empty_content_on_length, truncated_tool_call,
                       is_manual_override, gold_label,
                       system1_backend, system1_latency_ms, baseline_effort, shadow_effort,
                       tool_profile, saved_tool_tokens, pruned_tokens, thinking_enabled,
                       p_architect, router_latency_ms, ttft_ms, prompt_tokens_real,
                       cache_tokens, decode_tps, outcome_status,
                       next_turn_repeated_error, reason
                FROM routing_events
                ORDER BY ts DESC LIMIT 15
                """
            ).fetchall()

            s1_summary = self._query_system1_summary()
            engine_summary = self._query_engine_summary()

        labeled_n = int(savings_row["labeled_events"] or 0)
        return {
            "token_savings": {
                "total_events": int(savings_row["total_events"] or 0),
                "labeled_events": labeled_n,
                "total_pruned_tokens": int(savings_row["total_pruned_tokens"] or 0),
                "total_saved_tool_tokens": int(savings_row["total_saved_tool_tokens"] or 0),
                "total_input_tokens_saved": int(savings_row["total_pruned_tokens"] or 0)
                + int(savings_row["total_saved_tool_tokens"] or 0),
                "total_vram_switches": int(savings_row["total_vram_switches"] or 0),
                "retrain_recommended": labeled_n >= retrain_min_samples,
                "retrain_min_samples": retrain_min_samples,
            },
            "llama_timings": {
                "measured_events": int((llama_row["measured_events"] if llama_row else 0) or 0),
                "avg_cache_hit_ratio": llama_row["avg_cache_hit_ratio"] if llama_row else None,
                "avg_decode_tps": llama_row["avg_decode_tps"] if llama_row else None,
            },
            "summary_by_engine": engine_summary,
            "system1_telemetry": s1_summary,
            "summary_by_tier": [dict(r) for r in rows],
            "p_architect_buckets": [dict(r) for r in buckets],
            "recent_decisions": [dict(r) for r in recent],
        }

    async def get_calibration_report(self, retrain_min_samples: int = 300) -> dict[str, Any]:
        return await asyncio.to_thread(self._calibration_sync, retrain_min_samples)

    def _export_labeled_sync(self, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, ts, engine, model, decided_tier, executed_tier, source, complexity,
                       thinking_budget_tokens, thinking_tokens, output_tokens,
                       had_tool_calls, likely_overrouted, finish_reason,
                       is_manual_override, gold_label,
                       system1_backend, system1_latency_ms, system1_scores_json,
                       baseline_effort, shadow_effort,
                       tool_profile, pruning_level, thinking_enabled, p_architect,
                       had_input_error, next_turn_had_error, next_turn_repeated_error,
                       prompt_tokens_est, pruned_tokens, saved_tool_tokens, probe_snippet, reason
                FROM routing_events
                WHERE next_turn_repeated_error IS NOT NULL OR is_manual_override = 1
                ORDER BY ts DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    async def export_labeled_samples(self, limit: int = 500) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._export_labeled_sync, limit)

    def ensure_open(self) -> None:
        with self._lock:
            if not self._closed:
                return
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._init_schema_unlocked()
            self._closed = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.close()
            self._closed = True
