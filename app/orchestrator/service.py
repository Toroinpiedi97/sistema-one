from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx

from app.config import BackendKind, RouterConfig, ThinkingBudgetConfig
from app.orchestrator.cloud import NvidiaBuildClient
from app.orchestrator.formatter import (
    audit_local_output,
    build_audit_report,
    compile_qwen4_packet,
    detect_privacy_triggers,
    redact_job_fields,
    split_thinking_and_output,
)
from app.orchestrator.schemas import (
    AuditReport,
    BrainChoice,
    ExecutionResult,
    JobStatus,
    LocalExecutionPacket,
    LocalExecutorError,
    PlanRequest,
    ProceedRequest,
    ReviseJobRequest,
    StagedJob,
    StagedRouteInfo,
)
from app.orchestrator.store import StagedJobStore
from app.router.heuristics import apply_output_budget, apply_thinking_override
from app.router.system1 import System1Classifier
from app.router.unified_rules import evaluate_unified_rules, extract_probe_context
from app.schemas import ChatCompletionRequest, ComplexityClass, RouteDecision, TierName, estimate_conversation_tokens
from app.state.session_store import SessionStore

logger = logging.getLogger("sysrouter.orchestrator")


def _budget_for_complexity(complexity: ComplexityClass, cfg: ThinkingBudgetConfig) -> int | None:
    if not cfg.enabled:
        return None
    if complexity == ComplexityClass.TRIVIAL:
        return cfg.trivial_tokens
    if complexity == ComplexityClass.DEEP:
        return cfg.deep_tokens
    return cfg.standard_tokens


def _extract_usage_tokens(body: dict[str, Any]) -> tuple[int | None, int | None, int | None]:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None, None, None
    prompt_toks = usage.get("prompt_tokens")
    comp_toks = usage.get("completion_tokens")
    details = usage.get("completion_tokens_details") or {}
    reason_toks = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return (
        int(prompt_toks) if isinstance(prompt_toks, int) else None,
        int(comp_toks) if isinstance(comp_toks, int) else None,
        int(reason_toks) if isinstance(reason_toks, int) else None,
    )


class HybridOrchestrator:
    """Orchestrates Laya routing -> NVIDIA Build Free research -> HITL staging -> Local Qwen4 execution."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        system1: System1Classifier,
        sessions: SessionStore,
        store: StagedJobStore,
        cloud_client: NvidiaBuildClient | None = None,
        get_thinking_override: Callable[[], str] | None = None,
    ) -> None:
        self._client = http_client
        self._system1 = system1
        self._sessions = sessions
        self._store = store
        self._cloud = cloud_client or NvidiaBuildClient(http_client)
        self._get_thinking_override = get_thinking_override

    def update_store(self, store: StagedJobStore) -> None:
        self._store = store

    async def _classify_with_laya(self, req: PlanRequest, cfg: RouterConfig) -> RouteDecision:
        # Classify intent on prompt only so attached context files/stacktraces do not trigger false DEEP.
        prompt_req = ChatCompletionRequest(
            model=cfg.virtual_model_name,
            messages=[{"role": "user", "content": req.prompt}],
        )
        obs = self._sessions.observe_turn(prompt_req.messages, explicit_session_id=req.session_id)
        worker_ctx = int(cfg.tiers[TierName.WORKER_FAST].num_ctx or 32768)
        total_est = estimate_conversation_tokens(
            [{"role": "user", "content": f"{req.prompt}\n\n{req.context}" if req.context else req.prompt}]
        )
        probe_ctx = extract_probe_context(prompt_req, obs, prompt_tokens_est=total_est, ctx_limit=worker_ctx)
        if cfg.system1.enabled:
            decision = await self._system1.classify(prompt_req, cfg, obs=obs, probe_ctx=probe_ctx)
        else:
            baseline = evaluate_unified_rules(prompt_req, obs, probe_ctx, cfg)
            decision = apply_output_budget(baseline, cfg.output_budget, cfg.thinking_budget)
        override = self._get_thinking_override() if self._get_thinking_override is not None else None
        return apply_thinking_override(decision, override, cfg.thinking_budget)

    def _resolve_route(self, req: PlanRequest, decision: RouteDecision, cfg: RouterConfig) -> StagedRouteInfo:
        full_text = "\n".join((req.prompt, req.context, *req.extra_constraints))
        triggers = detect_privacy_triggers(
            full_text,
            local_only_flag=req.local_only or req.brain == BrainChoice.LOCAL_ONLY,
            extra_tags=tuple(cfg.orchestrator.privacy_force_local_tags),
        )
        privacy_local_only = bool(triggers)
        if req.thinking_budget_override is not None:
            budget: int | None = req.thinking_budget_override
        elif cfg.thinking_budget.enabled:
            budget = (
                decision.thinking_budget_tokens
                if decision.thinking_budget_tokens is not None
                else _budget_for_complexity(decision.complexity, cfg.thinking_budget)
            )
        else:
            budget = None
        brain_selected = self._select_brain(req.brain, decision.complexity, privacy_local_only, cfg)
        reason = (
            f"Hard gate local_only ({', '.join(triggers)})"
            if privacy_local_only
            else f"Laya/Rules complexity={decision.complexity.value} ({decision.reason})"
        )
        return StagedRouteInfo(
            brain_requested=req.brain,
            brain_selected=brain_selected,
            complexity=decision.complexity.value,
            local_thinking_budget_tokens=budget,
            privacy_local_only=privacy_local_only,
            privacy_triggers=triggers,
            router_source=decision.source.value,
            router_latency_ms=round(decision.router_latency_ms, 2),
            reason=reason,
        )

    @staticmethod
    def _select_brain(
        requested: BrainChoice,
        complexity: ComplexityClass,
        privacy_local_only: bool,
        cfg: RouterConfig,
    ) -> BrainChoice:
        if privacy_local_only:
            return BrainChoice.LOCAL_ONLY
        if requested != BrainChoice.AUTO:
            return requested
        if complexity == ComplexityClass.TRIVIAL and cfg.orchestrator.auto_skip_cloud_on_trivial:
            return BrainChoice.LOCAL_ONLY
        if complexity == ComplexityClass.DEEP:
            return BrainChoice.KIMI
        return BrainChoice.NEMOTRON

    def _build_local_only_job(
        self,
        *,
        job_id: str,
        now: float,
        req: PlanRequest,
        route: StagedRouteInfo,
        cfg: RouterConfig,
    ) -> StagedJob:
        packet = compile_qwen4_packet(
            goal=req.prompt,
            steps=[req.prompt],
            constraints=req.extra_constraints,
            acceptance_criteria=["Output completo, tipizzato e coerente con la richiesta."],
            forbidden_actions=[],
            pinned_forbidden=tuple(cfg.orchestrator.pinned_forbidden_actions),
            context_notes=req.context[:6000],
            target_model=cfg.orchestrator.local_model_profile,
        )
        budget_label = route.local_thinking_budget_tokens if route.local_thinking_budget_tokens is not None else "default"
        summary_it = (
            "Instradamento diretto locale (nessun dato inviato al cloud). "
            f"Budget ragionamento locale impostato a {budget_label}."
        )
        risks_it = (
            (f"Hard-gate privacy attivo: {', '.join(route.privacy_triggers)}.",)
            if route.privacy_triggers
            else ()
        )
        return StagedJob(
            job_id=job_id,
            status=JobStatus.STAGED,
            created_at=now,
            updated_at=now,
            user_prompt=req.prompt,
            context_excerpt=req.context[:1200],
            route=route,
            human_summary_it=summary_it,
            risks_it=risks_it,
            packet=packet,
        )

    async def _build_cloud_job(
        self,
        *,
        job_id: str,
        now: float,
        req: PlanRequest,
        route: StagedRouteInfo,
        cfg: RouterConfig,
    ) -> StagedJob:
        outcome = await self._cloud.research_and_compile(
            brain=route.brain_selected,
            prompt=req.prompt,
            context=req.context,
            extra_constraints=req.extra_constraints,
            cfg=cfg.orchestrator,
        )
        packet = compile_qwen4_packet(
            goal=outcome.spec.goal,
            steps=outcome.spec.steps,
            constraints=[*req.extra_constraints, *outcome.spec.constraints],
            acceptance_criteria=outcome.spec.acceptance_criteria,
            forbidden_actions=outcome.spec.forbidden_actions,
            pinned_forbidden=tuple(cfg.orchestrator.pinned_forbidden_actions),
            context_notes=outcome.spec.context_notes,
            target_model=cfg.orchestrator.local_model_profile,
        )
        return StagedJob(
            job_id=job_id,
            status=JobStatus.STAGED,
            created_at=now,
            updated_at=now,
            user_prompt=req.prompt,
            context_excerpt=req.context[:1200],
            route=route,
            cloud_model_used=outcome.model_used,
            cloud_latency_ms=outcome.latency_ms,
            cloud_failover_chain=outcome.failover_chain,
            human_summary_it=outcome.spec.human_summary_it,
            risks_it=tuple(outcome.spec.risks_it),
            packet=packet,
        )

    def _prepare_for_persistence(self, job: StagedJob, cfg: RouterConfig) -> StagedJob:
        redact_pkt = True if not job.route.privacy_local_only else cfg.orchestrator.redact_local_packets
        sanitized, _ = redact_job_fields(job, redact_packet=redact_pkt)
        return sanitized

    async def plan_job(self, req: PlanRequest, cfg: RouterConfig) -> StagedJob:
        """Stage a compiled Qwen4 execution packet using Laya routing + optional NVIDIA Build Free research."""
        decision = await self._classify_with_laya(req, cfg)
        route = self._resolve_route(req, decision, cfg)
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        raw_job = (
            self._build_local_only_job(job_id=job_id, now=now, req=req, route=route, cfg=cfg)
            if route.brain_selected == BrainChoice.LOCAL_ONLY
            else await self._build_cloud_job(job_id=job_id, now=now, req=req, route=route, cfg=cfg)
        )
        job = self._prepare_for_persistence(raw_job, cfg)
        await self._store.create(job)
        return job

    def _apply_revision(self, job: StagedJob, req: ReviseJobRequest, cfg: RouterConfig) -> StagedJob:
        now = time.time()
        if req.cancel:
            return job.model_copy(update={"status": JobStatus.CANCELLED, "updated_at": now})
        new_steps = list(req.replace_steps) if req.replace_steps is not None else list(job.packet.steps)
        new_steps.extend(req.append_steps)
        new_packet = compile_qwen4_packet(
            goal=req.goal if req.goal is not None else job.packet.goal,
            steps=new_steps,
            constraints=[*job.packet.constraints, *req.add_constraints],
            acceptance_criteria=job.packet.acceptance_criteria,
            forbidden_actions=job.packet.forbidden_actions,
            pinned_forbidden=tuple(cfg.orchestrator.pinned_forbidden_actions),
            context_notes=req.context_notes if req.context_notes is not None else job.packet.context_notes,
            target_model=job.packet.target_model,
        )
        new_route = (
            job.route.model_copy(update={"local_thinking_budget_tokens": req.thinking_budget_override})
            if req.thinking_budget_override is not None
            else job.route
        )
        updated = job.model_copy(
            update={"status": JobStatus.STAGED, "updated_at": now, "route": new_route, "packet": new_packet, "error_message": None}
        )
        return self._prepare_for_persistence(updated, cfg)

    async def revise_job(self, job_id: str, req: ReviseJobRequest, cfg: RouterConfig) -> StagedJob:
        """Atomically modify a staged/failed job or cancel it before local execution."""
        return await self._store.update_if_editable(job_id, lambda job: self._apply_revision(job, req, cfg))

    @staticmethod
    def _build_local_payload(
        *,
        packet: LocalExecutionPacket,
        model_name: str,
        backend: BackendKind,
        thinking_budget: int | None,
        req: ProceedRequest,
    ) -> dict[str, Any]:
        # Cache-safe Gated DeltaNet contract: use thinking_budget_tokens only on llama_cpp, never mutate enable_thinking.
        payload: dict[str, Any] = {
            "model": model_name,
            "stream": False,
            "messages": [
                {"role": "system", "content": packet.compiled_system_prompt},
                {"role": "user", "content": packet.compiled_user_prompt},
            ],
        }
        if backend == BackendKind.LLAMA_CPP and thinking_budget is not None:
            payload["thinking_budget_tokens"] = thinking_budget
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        return payload

    async def _invoke_local_worker(
        self,
        *,
        job: StagedJob,
        budget: int | None,
        req: ProceedRequest,
        cfg: RouterConfig,
    ) -> ExecutionResult:
        worker = cfg.tiers[TierName.WORKER_FAST]
        t0 = time.perf_counter()
        url = f"{worker.base_url.rstrip('/')}/chat/completions"
        payload = self._build_local_payload(
            packet=job.packet,
            model_name=worker.effective_model,
            backend=worker.backend,
            thinking_budget=budget,
            req=req,
        )
        headers = {"Authorization": f"Bearer {worker.api_key}", "Content-Type": "application/json", **worker.extra_headers}
        timeout = httpx.Timeout(connect=5.0, read=worker.timeout_s, write=30.0, pool=10.0)
        resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise LocalExecutorError(f"Modello locale HTTP {resp.status_code}: {resp.text[:240]}", status_code=502)
        try:
            body = resp.json()
        except ValueError as exc:
            raise LocalExecutorError(f"Risposta JSON malformata dal modello locale: {exc}", status_code=502) from exc
        return self._parse_local_result(
            body=body,
            packet=job.packet,
            model_name=worker.effective_model,
            budget=budget,
            elapsed_ms=elapsed_ms,
            worker_ctx_limit=int(worker.num_ctx or 32768),
            requested_max_tokens=req.max_tokens,
        )

    async def _mark_failed_safe(self, running: StagedJob, error_message: str) -> None:
        failed = running.model_copy(
            update={"status": JobStatus.FAILED, "updated_at": time.time(), "error_message": error_message[:500]}
        )
        await asyncio.shield(self._store.save(failed))

    async def proceed_job(self, job_id: str, req: ProceedRequest, cfg: RouterConfig) -> StagedJob:
        """Atomically claim a staged job, inject it into local OpenUncensored Qwen4-35B-A3B, and audit output."""
        running = await self._store.claim_running(job_id, time.time())
        budget = (
            req.thinking_budget_override
            if req.thinking_budget_override is not None
            else running.route.local_thinking_budget_tokens
        )
        try:
            result = await self._invoke_local_worker(job=running, budget=budget, req=req, cfg=cfg)
        except BaseException as exc:
            if isinstance(exc, LocalExecutorError):
                await self._mark_failed_safe(running, exc.message)
                raise
            err_msg = f"Errore backend locale ({type(exc).__name__}): {exc}"
            await self._mark_failed_safe(running, err_msg)
            if isinstance(exc, (httpx.RequestError, ValueError)):
                raise LocalExecutorError(err_msg, status_code=503) from exc
            raise

        completed = self._prepare_for_persistence(
            running.model_copy(
                update={"status": JobStatus.COMPLETED, "updated_at": time.time(), "result": result, "error_message": None}
            ),
            cfg,
        )
        await self._store.save(completed)
        return completed

    @staticmethod
    def _extract_choice_message(body: Any) -> tuple[dict[str, Any], str | None]:
        if not isinstance(body, dict):
            raise LocalExecutorError("Risposta del modello locale non è un oggetto JSON.", status_code=502)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise LocalExecutorError("Risposta del modello locale priva di choices valide.", status_code=502)
        choice = choices[0]
        msg = choice.get("message")
        if not isinstance(msg, dict):
            raise LocalExecutorError("Risposta del modello locale priva di message valido.", status_code=502)
        raw_finish = choice.get("finish_reason")
        return msg, str(raw_finish) if raw_finish is not None else None

    @classmethod
    def _parse_local_result(
        cls,
        *,
        body: Any,
        packet: LocalExecutionPacket,
        model_name: str,
        budget: int | None,
        elapsed_ms: float,
        worker_ctx_limit: int,
        requested_max_tokens: int | None = None,
    ) -> ExecutionResult:
        msg, finish_reason = cls._extract_choice_message(body)
        raw_content = str(msg.get("content") or "")
        reasoning_field = msg.get("reasoning_content") or msg.get("reasoning")
        output_text, reasoning_text = split_thinking_and_output(
            raw_content, str(reasoning_field) if reasoning_field else None
        )
        prompt_toks, comp_toks, reason_toks = _extract_usage_tokens(body)
        findings = audit_local_output(
            packet=packet, output_text=output_text, raw_content=raw_content,
            finish_reason=finish_reason, worker_ctx_limit=worker_ctx_limit,
            requested_max_tokens=requested_max_tokens,
        )
        return ExecutionResult(
            local_model=model_name, thinking_budget_tokens=budget,
            local_latency_ms=round(elapsed_ms, 1), finish_reason=finish_reason,
            prompt_tokens=prompt_toks, completion_tokens=comp_toks, reasoning_tokens=reason_toks,
            output_text=output_text, reasoning_excerpt=reasoning_text[:1200], audit_findings=findings,
        )

    async def get_job(self, job_id: str) -> StagedJob:
        return await self._store.get(job_id)

    async def list_jobs(self, limit: int = 20, status: JobStatus | None = None) -> list[StagedJob]:
        return await self._store.list_jobs(limit=limit, status=status)

    async def audit_job(self, job_id: str) -> AuditReport:
        job = await self._store.get(job_id)
        return build_audit_report(job)
