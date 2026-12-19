from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from app.config import RouterConfig
from app.orchestrator.formatter import render_execution_markdown, render_plan_markdown
from app.orchestrator.schemas import (
    JOB_ID_PATTERN,
    JobStatus,
    OrchestratorError,
    PlanRequest,
    ProceedRequest,
    ReviseJobRequest,
)
from app.orchestrator.service import HybridOrchestrator
from app.security import require_admin_auth


def _ensure_enabled(cfg: RouterConfig) -> None:
    if not cfg.orchestrator.enabled:
        raise HTTPException(status_code=400, detail="Orchestrator disabilitato in configurazione.")


class _OrchestrateHandlers:
    """Thin FastAPI endpoint handlers keeping router wiring flat and testable."""

    def __init__(
        self,
        get_orchestrator: Callable[[], HybridOrchestrator],
        get_config: Callable[[], RouterConfig],
    ) -> None:
        self._get_orch = get_orchestrator
        self._get_cfg = get_config

    async def plan_job(self, body: PlanRequest) -> dict[str, Any]:
        cfg = self._get_cfg()
        _ensure_enabled(cfg)
        try:
            job = await self._get_orch().plan_job(body, cfg)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"job": job.model_dump(mode="json"), "preview_markdown": render_plan_markdown(job)}

    async def list_jobs(
        self,
        limit: int = Query(default=20, ge=1, le=100),
        status: JobStatus | None = Query(default=None),
    ) -> dict[str, Any]:
        jobs = await self._get_orch().list_jobs(limit=limit, status=status)
        compact = [
            {
                "job_id": j.job_id,
                "status": j.status.value,
                "brain": j.route.brain_selected.value,
                "complexity": j.route.complexity,
                "budget": j.route.local_thinking_budget_tokens,
                "cloud_model": j.cloud_model_used,
                "goal": j.packet.goal[:140],
                "updated_at": j.updated_at,
            }
            for j in jobs
        ]
        return {"count": len(compact), "jobs": compact}

    async def get_job(
        self,
        job_id: str = Path(..., pattern=JOB_ID_PATTERN),
        include_compiled: bool = Query(default=False),
    ) -> dict[str, Any]:
        try:
            job = await self._get_orch().get_job(job_id)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        preview = (
            render_execution_markdown(job)
            if job.status == JobStatus.COMPLETED
            else render_plan_markdown(job, include_compiled_prompt=include_compiled)
        )
        return {"job": job.model_dump(mode="json"), "preview_markdown": preview}

    async def revise_job(
        self,
        body: ReviseJobRequest,
        job_id: str = Path(..., pattern=JOB_ID_PATTERN),
    ) -> dict[str, Any]:
        cfg = self._get_cfg()
        _ensure_enabled(cfg)
        try:
            job = await self._get_orch().revise_job(job_id, body, cfg)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"job": job.model_dump(mode="json"), "preview_markdown": render_plan_markdown(job)}

    async def proceed_job(
        self,
        job_id: str = Path(..., pattern=JOB_ID_PATTERN),
        body: ProceedRequest | None = None,
    ) -> dict[str, Any]:
        cfg = self._get_cfg()
        _ensure_enabled(cfg)
        try:
            job = await self._get_orch().proceed_job(job_id, body or ProceedRequest(), cfg)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return {"job": job.model_dump(mode="json"), "result_markdown": render_execution_markdown(job)}

    async def audit_job(self, job_id: str = Path(..., pattern=JOB_ID_PATTERN)) -> dict[str, Any]:
        try:
            report = await self._get_orch().audit_job(job_id)
        except OrchestratorError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
        return report.model_dump(mode="json")


def create_orchestrator_router(
    *,
    get_orchestrator: Callable[[], HybridOrchestrator],
    get_config: Callable[[], RouterConfig],
) -> APIRouter:
    """Create the /v1/orchestrate FastAPI router secured by fail-closed local admin auth."""
    router = APIRouter(prefix="/v1/orchestrate", dependencies=[Depends(require_admin_auth)])
    h = _OrchestrateHandlers(get_orchestrator=get_orchestrator, get_config=get_config)
    router.add_api_route("/plan", h.plan_job, methods=["POST"])
    router.add_api_route("/jobs", h.list_jobs, methods=["GET"])
    router.add_api_route("/jobs/{job_id}", h.get_job, methods=["GET"])
    router.add_api_route("/jobs/{job_id}", h.revise_job, methods=["PATCH"])
    router.add_api_route("/jobs/{job_id}/proceed", h.proceed_job, methods=["POST"])
    router.add_api_route("/jobs/{job_id}/audit", h.audit_job, methods=["GET"])
    return router
