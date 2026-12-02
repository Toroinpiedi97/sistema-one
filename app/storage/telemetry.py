from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from typing import Any

from app.schemas import RouteDecision


class TelemetryDB:
    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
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
                    router_latency_ms REAL NOT NULL,
                    consult_latency_ms REAL NOT NULL,
                    ttft_ms REAL,
                    total_latency_ms REAL,
                    prompt_tokens_est INTEGER NOT NULL,
                    pruned_tokens INTEGER NOT NULL,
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
            # Migrazione leggera per database esistenti creati prima di probe_snippet
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(routing_events);").fetchall()
            }
            if "probe_snippet" not in cols:
                self._conn.execute("ALTER TABLE routing_events ADD COLUMN probe_snippet TEXT;")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_events_ts ON routing_events(ts DESC);"
            )
            self._conn.commit()

    def _insert_sync(
        self,
        request_id: str,
        session_key: str,
        decision: RouteDecision,
        prompt_tokens_est: int,
        had_input_error: bool,
        probe_snippet: str | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO routing_events (
                    request_id, ts, session_key, decided_tier, executed_tier, mode, source,
                    shadow_active, p_architect, router_latency_ms, consult_latency_ms,
                    prompt_tokens_est, pruned_tokens, vram_switched, had_input_error, reason, probe_snippet
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    time.time(),
                    session_key,
                    decision.decided_tier.value,
                    decision.executed_tier.value,
                    decision.mode.value,
                    decision.source.value,
                    int(decision.shadow_active),
                    decision.p_architect,
                    round(decision.router_latency_ms, 2),
                    round(decision.consult_latency_ms, 2),
                    prompt_tokens_est,
                    decision.pruned_tokens,
                    int(decision.vram_switched),
                    int(had_input_error),
                    decision.reason[:200],
                    probe_snippet[:1200] if probe_snippet else None,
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
    ) -> None:
        await asyncio.to_thread(
            self._insert_sync,
            request_id,
            session_key,
            decision,
            prompt_tokens_est,
            had_input_error,
            probe_snippet,
        )

    def _finish_sync(
        self,
        request_id: str,
        outcome_status: str,
        ttft_ms: float | None,
        total_latency_ms: float,
        fallback_used: bool,
        executed_tier: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE routing_events
                SET outcome_status = ?, ttft_ms = ?, total_latency_ms = ?,
                    fallback_used = ?, executed_tier = ?
                WHERE request_id = ?
                """,
                (
                    outcome_status,
                    round(ttft_ms, 2) if ttft_ms is not None else None,
                    round(total_latency_ms, 2),
                    int(fallback_used),
                    executed_tier,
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
    ) -> None:
        await asyncio.to_thread(
            self._finish_sync,
            request_id,
            outcome_status,
            ttft_ms,
            total_latency_ms,
            fallback_used,
            executed_tier,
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

    def _calibration_sync(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT executed_tier, mode,
                       COUNT(*) AS n,
                       ROUND(AVG(router_latency_ms), 1) AS avg_router_ms,
                       ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms,
                       ROUND(AVG(total_latency_ms), 1) AS avg_total_ms,
                       ROUND(AVG(next_turn_repeated_error), 3) AS repeat_error_rate,
                       SUM(CASE WHEN outcome_status = 'client_cancelled' THEN 1 ELSE 0 END) AS cancelled
                FROM routing_events
                GROUP BY executed_tier, mode
                """
            ).fetchall()

            buckets = self._conn.execute(
                """
                SELECT
                    CASE
                        WHEN p_architect < 0.2 THEN '0.0-0.2'
                        WHEN p_architect < 0.4 THEN '0.2-0.4'
                        WHEN p_architect < 0.5 THEN '0.4-0.5'
                        WHEN p_architect < 0.6 THEN '0.5-0.6'
                        WHEN p_architect < 0.7 THEN '0.6-0.7'
                        WHEN p_architect < 0.8 THEN '0.7-0.8'
                        ELSE '0.8-1.0'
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
                SELECT request_id, decided_tier, executed_tier, mode, source, p_architect,
                       router_latency_ms, ttft_ms, outcome_status, next_turn_repeated_error, reason
                FROM routing_events
                ORDER BY ts DESC LIMIT 15
                """
            ).fetchall()

        return {
            "summary_by_tier": [dict(r) for r in rows],
            "p_architect_buckets": [dict(r) for r in buckets],
            "recent_decisions": [dict(r) for r in recent],
        }

    async def get_calibration_report(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._calibration_sync)

    def _export_labeled_sync(self, limit: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, ts, decided_tier, executed_tier, source, p_architect,
                       had_input_error, next_turn_had_error, next_turn_repeated_error,
                       prompt_tokens_est, probe_snippet, reason
                FROM routing_events
                WHERE next_turn_repeated_error IS NOT NULL
                ORDER BY ts DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    async def export_labeled_samples(self, limit: int = 500) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._export_labeled_sync, limit)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
