from __future__ import annotations

import asyncio
import os
import platform
import sqlite3
import threading
from collections.abc import Callable
from pathlib import Path

from app.orchestrator.schemas import JobNotFoundError, JobStateError, JobStatus, StagedJob


def _apply_restrictive_perms(path: Path) -> None:
    if platform.system().lower() == "windows":
        return
    try:
        if path.exists():
            os.chmod(path, 0o600)
    except OSError:
        pass


class StagedJobStore:
    """Thread-safe SQLite store (WAL, 0600 POSIX perms) with atomic job state transitions."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        _apply_restrictive_perms(self._path)

    @property
    def path(self) -> Path:
        return self._path

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orchestrator_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_orch_jobs_updated ON orchestrator_jobs(updated_at DESC)"
            )
            self._conn.commit()

    def _create_sync(self, job: StagedJob) -> None:
        raw_json = job.model_dump_json()
        with self._lock:
            try:
                self._conn.execute(
                    """
                    INSERT INTO orchestrator_jobs (job_id, status, created_at, updated_at, payload_json)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (job.job_id, job.status.value, job.created_at, job.updated_at, raw_json),
                )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                raise JobStateError(f"Collisione job_id '{job.job_id}': riprova.") from exc

    def _save_sync(self, job: StagedJob) -> None:
        raw_json = job.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO orchestrator_jobs (job_id, status, created_at, updated_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payload_json = excluded.payload_json
                """,
                (job.job_id, job.status.value, job.created_at, job.updated_at, raw_json),
            )
            self._conn.commit()

    def _get_sync(self, job_id: str) -> StagedJob:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM orchestrator_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None:
            raise JobNotFoundError(job_id)
        return StagedJob.model_validate_json(row["payload_json"])

    def _list_sync(self, limit: int, status: JobStatus | None) -> list[StagedJob]:
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT payload_json FROM orchestrator_jobs WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status.value, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT payload_json FROM orchestrator_jobs ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [StagedJob.model_validate_json(r["payload_json"]) for r in rows]

    def _update_if_editable_sync(self, job_id: str, updater: Callable[[StagedJob], StagedJob]) -> StagedJob:
        with self._lock:
            row = self._conn.execute(
                "SELECT status, payload_json FROM orchestrator_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise JobNotFoundError(job_id)
            if row["status"] not in {JobStatus.STAGED.value, JobStatus.FAILED.value}:
                raise JobStateError(
                    f"Il job '{job_id}' è in stato '{row['status']}' e non può essere modificato."
                )
            updated = updater(StagedJob.model_validate_json(row["payload_json"]))
            cur = self._conn.execute(
                """
                UPDATE orchestrator_jobs
                SET status = ?, updated_at = ?, payload_json = ?
                WHERE job_id = ? AND status IN ('staged', 'failed')
                """,
                (updated.status.value, updated.updated_at, updated.model_dump_json(), job_id),
            )
            self._conn.commit()
            if cur.rowcount != 1:
                raise JobStateError(f"Il job '{job_id}' è stato modificato concorrentemente.")
            return updated

    def _claim_running_sync(self, job_id: str, now: float) -> StagedJob:
        def _to_running(job: StagedJob) -> StagedJob:
            return job.model_copy(
                update={"status": JobStatus.RUNNING, "updated_at": now, "error_message": None}
            )

        with self._lock:
            row = self._conn.execute(
                "SELECT status, payload_json FROM orchestrator_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise JobNotFoundError(job_id)
            if row["status"] not in {JobStatus.STAGED.value, JobStatus.FAILED.value}:
                raise JobStateError(
                    f"Il job '{job_id}' è in stato '{row['status']}': impossibile eseguire proceed."
                )
            running = _to_running(StagedJob.model_validate_json(row["payload_json"]))
            cur = self._conn.execute(
                """
                UPDATE orchestrator_jobs
                SET status = ?, updated_at = ?, payload_json = ?
                WHERE job_id = ? AND status IN ('staged', 'failed')
                """,
                (JobStatus.RUNNING.value, now, running.model_dump_json(), job_id),
            )
            self._conn.commit()
            if cur.rowcount != 1:
                raise JobStateError(f"Il job '{job_id}' è già in esecuzione.")
            return running

    def _recover_orphaned_sync(self, now: float) -> int:
        with self._lock:
            rows = self._conn.execute(
                "SELECT job_id, payload_json FROM orchestrator_jobs WHERE status = ?",
                (JobStatus.RUNNING.value,),
            ).fetchall()
            for row in rows:
                job = StagedJob.model_validate_json(row["payload_json"])
                recovered = job.model_copy(
                    update={
                        "status": JobStatus.FAILED,
                        "updated_at": now,
                        "error_message": "Job interrotto da riavvio/crash durante l'esecuzione locale.",
                    }
                )
                self._conn.execute(
                    """
                    UPDATE orchestrator_jobs
                    SET status = ?, updated_at = ?, payload_json = ?
                    WHERE job_id = ? AND status = ?
                    """,
                    (
                        JobStatus.FAILED.value,
                        now,
                        recovered.model_dump_json(),
                        row["job_id"],
                        JobStatus.RUNNING.value,
                    ),
                )
            self._conn.commit()
            return len(rows)

    def _delete_old_sync(self, keep_latest: int) -> int:
        with self._lock:
            cur = self._conn.execute(
                """
                DELETE FROM orchestrator_jobs
                WHERE job_id NOT IN (
                    SELECT job_id FROM orchestrator_jobs ORDER BY updated_at DESC LIMIT ?
                )
                """,
                (keep_latest,),
            )
            self._conn.commit()
            return cur.rowcount

    async def create(self, job: StagedJob) -> None:
        await asyncio.to_thread(self._create_sync, job)

    async def save(self, job: StagedJob) -> None:
        await asyncio.to_thread(self._save_sync, job)

    async def update_if_editable(self, job_id: str, updater: Callable[[StagedJob], StagedJob]) -> StagedJob:
        return await asyncio.to_thread(self._update_if_editable_sync, job_id, updater)

    async def claim_running(self, job_id: str, now: float) -> StagedJob:
        return await asyncio.to_thread(self._claim_running_sync, job_id, now)

    async def recover_orphaned_running(self, now: float) -> int:
        return await asyncio.to_thread(self._recover_orphaned_sync, now)

    async def get(self, job_id: str) -> StagedJob:
        return await asyncio.to_thread(self._get_sync, job_id)

    async def list_jobs(self, limit: int = 20, status: JobStatus | None = None) -> list[StagedJob]:
        return await asyncio.to_thread(self._list_sync, limit, status)

    async def prune_old(self, keep_latest: int = 200) -> int:
        return await asyncio.to_thread(self._delete_old_sync, keep_latest)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._conn.close()
            self._closed = True
