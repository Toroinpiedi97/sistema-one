from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel

from app.backends.proxy import InferenceProxy, UpstreamStatusError
from app.backends.registry import discover_backends, resolve_backends_dir
from app.config import (
    ConfigManager,
    OptimizerAction,
    RouterConfig,
    RoutingMode,
    System1Engine,
    ThinkingOverrideMode,
)
from app.orchestrator.api import create_orchestrator_router
from app.orchestrator.service import HybridOrchestrator
from app.orchestrator.store import StagedJobStore
from app.router.consult import ArchitectConsultant
from app.router.heuristics import apply_output_budget, apply_thinking_override, evaluate_tier0
from app.router.inspector import is_sidecar_request
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.router.unified_rules import evaluate_unified_rules, extract_probe_context
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RoutingSource,
    TierName,
    estimate_conversation_tokens,
    estimate_tools_tokens,
)
from app.security import require_admin_auth
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB
from app.system.optimizer import ResourceOptimizer
from app.system.win_runtime import KeepAwake

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-20s | %(message)s",
)
logger = logging.getLogger("sysrouter")


def _resolve_context_limit(cfg: RouterConfig) -> int:
    raw_env = os.getenv("LLAMA_CTX_SIZE", "").strip()
    if raw_env:
        try:
            val = int(raw_env)
            if val > 0:
                return val
        except ValueError:
            pass
    worker = cfg.tiers.get(TierName.WORKER_FAST)
    if worker is not None and worker.num_ctx:
        return int(worker.num_ctx)
    return 32768


def _active_engine_label(cfg: RouterConfig) -> str:
    spec = cfg_manager.active_backend
    if spec is not None:
        return str(spec.name)
    worker = cfg.tiers.get(TierName.WORKER_FAST)
    return worker.backend.value if worker is not None else "unknown"


def _active_model_label(cfg: RouterConfig) -> str:
    worker = cfg.tiers.get(TierName.WORKER_FAST)
    return worker.effective_model if worker is not None else cfg.virtual_model_name


cfg_manager = ConfigManager()
sessions = SessionStore(cfg_manager.current.session)
pruner = MonotonicContextPruner()
tool_trimmer = CacheSafeToolTrimmer()
telemetry = TelemetryDB(cfg_manager.current.sqlite_path)
live_ring = LiveTelemetryRing(
    maxlen=32,
    context_limit=_resolve_context_limit(cfg_manager.current),
    thinking_override=cfg_manager.current.output_budget.thinking_override.value,
    active_engine=_active_engine_label(cfg_manager.current),
    active_model=_active_model_label(cfg_manager.current),
)
optimizer = ResourceOptimizer(state_path=cfg_manager.current.optimizer.state_file)


class OptimizeRequest(BaseModel):
    dry_run: bool = True
    mode: OptimizerAction | None = None
    boost_llms: bool | None = None


class ThinkingModeRequest(BaseModel):
    mode: ThinkingOverrideMode


http_client: httpx.AsyncClient
residency: ResidencyManager
system1: System1Classifier
consultant: ArchitectConsultant
proxy: InferenceProxy
job_store: StagedJobStore
orchestrator: HybridOrchestrator
keep_awake: KeepAwake | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global http_client, residency, system1, consultant, proxy, job_store, orchestrator, keep_awake
    telemetry.ensure_open()
    http_client = httpx.AsyncClient(limits=httpx.Limits(max_connections=40, max_keepalive_connections=20))
    residency = ResidencyManager(http_client)
    system1 = System1Classifier(http_client)
    consultant = ArchitectConsultant(http_client)
    keep_awake = KeepAwake.create(enabled=True)
    proxy = InferenceProxy(
        http_client,
        residency,
        pruner,
        consultant,
        telemetry,
        tool_trimmer=tool_trimmer,
        live_ring=live_ring,
        keep_awake=keep_awake,
    )

    cfg = cfg_manager.current
    job_store = StagedJobStore(cfg.orchestrator.jobs_db_path)
    recovered = await job_store.recover_orphaned_running(time.time())
    if recovered:
        logger.warning("Ripristinati %d job orchestrator rimasti in stato RUNNING -> FAILED.", recovered)
    orch_sessions = SessionStore(cfg.session)
    orchestrator = HybridOrchestrator(
        http_client=http_client,
        system1=system1,
        sessions=orch_sessions,
        store=job_store,
        get_thinking_override=live_ring.get_thinking_override,
    )
    live_ring.set_backend_info(_active_engine_label(cfg), _active_model_label(cfg))
    if cfg.optimizer.enabled:
        if cfg.optimizer.auto_optimize_on_start:
            opt_res = await asyncio.to_thread(optimizer.optimize, cfg.optimizer, dry_run=False)
            logger.info(
                "AI Focus Mode auto-avviato (%s): %d processi gestiti, %d LLM potenziati",
                opt_res["requested_action"],
                opt_res["affected_count"],
                opt_res["boosted_count"],
            )
        else:
            res_snap = await asyncio.to_thread(optimizer.scan_resources, cfg.optimizer, 10)
            if res_snap["gpu"]["below_recommended_free_vram"]:
                logger.warning(
                    "VRAM libera bassa (%d/%d MB). Lancia POST /v1/admin/optimize o scripts/ai_focus.py!",
                    res_snap["gpu"]["vram_free_mb"],
                    res_snap["gpu"]["vram_total_mb"],
                )

    if TierName.WORKER_FAST in cfg.tiers:
        await residency.ensure_ollama_worker_context(cfg.tiers[TierName.WORKER_FAST])
    await residency.warmup_system1(cfg.system1)
    if cfg.system1.enabled and cfg.system1.engine == System1Engine.LAYA:
        await system1.warmup(cfg.system1)

    logger.info(
        "Sistema One attivo su http://%s:%d/v1 | engine=%s | model=%s | config=%s | s1=%s | shadow_mode=%s",
        cfg.host,
        cfg.port,
        _active_engine_label(cfg),
        _active_model_label(cfg),
        cfg_manager.path,
        cfg.system1.engine.value,
        cfg.shadow_mode,
    )
    yield
    await asyncio.to_thread(optimizer.restore)
    if keep_awake is not None:
        keep_awake.close()
    job_store.close()
    await http_client.aclose()
    telemetry.close()


app = FastAPI(title="Sistema One — Laya Multi-Decision Local Inference Engine", lifespan=lifespan)
_last_activity_ts: float = time.monotonic()


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = cfg_manager.current
    res_status = await residency.health_check(cfg, active_backend=cfg_manager.active_backend)
    s1_status = system1.get_status(enabled=cfg.system1.enabled)
    available_engines = sorted(discover_backends(resolve_backends_dir(cfg.backends_dir)).keys())
    return {
        "status": "ok",
        "config_path": str(cfg_manager.path),
        "active_engine": _active_engine_label(cfg),
        "active_model": _active_model_label(cfg),
        "available_engines": available_engines,
        "idle_seconds": round(max(0.0, time.monotonic() - _last_activity_ts), 1),
        "shadow_mode": cfg.shadow_mode,
        "system1_engine": cfg.system1.engine.value,
        "system1_enabled": cfg.system1.enabled,
        "thinking_budget_enabled": cfg.thinking_budget.enabled,
        "tool_trimming_enabled": cfg.tool_trimming.enabled,
        "output_budget_enabled": cfg.output_budget.enabled,
        "thinking_override": live_ring.get_thinking_override(),
        "sessions": sessions.snapshot_stats(),
        **s1_status,
        **res_status,
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    now = int(time.time())
    ids = [cfg_manager.current.virtual_model_name, "sysrouter/fast", "sysrouter/architect"]
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model", "created": now, "owned_by": "sistema-one"} for mid in ids],
    }


async def _resolve_ambiguous_decision(
    req: ChatCompletionRequest,
    cfg: Any,
    obs: Any,
    probe_ctx: Any,
):
    if cfg.routing_mode != RoutingMode.UNIFIED:
        return await system1.classify(req, cfg, obs=obs, probe_ctx=probe_ctx)

    baseline_dec = apply_output_budget(
        evaluate_unified_rules(req, obs, probe_ctx, cfg),
        cfg.output_budget,
        cfg.thinking_budget,
    )
    s1_dec = await system1.classify(req, cfg, obs=obs, probe_ctx=probe_ctx)
    if not cfg.shadow_mode:
        s1_dec.baseline_effort = baseline_dec.complexity.value
        return s1_dec

    baseline_dec.shadow_active = True
    baseline_dec.shadow_effort = s1_dec.complexity.value
    baseline_dec.system1_backend = s1_dec.system1_backend
    baseline_dec.system1_latency_ms = s1_dec.system1_latency_ms
    baseline_dec.system1_scores = s1_dec.system1_scores
    baseline_dec.abstained = s1_dec.abstained
    baseline_dec.p_architect = s1_dec.p_architect
    baseline_dec.reason = f"{baseline_dec.reason} | shadow_s1={s1_dec.complexity.value}({s1_dec.system1_backend})"
    return baseline_dec


def _apply_session_and_mode_policies(decision: Any, cfg: Any, session_key: str) -> None:
    if cfg.routing_mode == RoutingMode.UNIFIED or TierName.ARCHITECT_MOE not in cfg.tiers:
        decision.executed_tier = TierName.WORKER_FAST
        decision.mode = ExecutionMode.DIRECT
        if decision.decided_tier == TierName.ARCHITECT_MOE:
            decision.decided_tier = TierName.WORKER_FAST
        return
    if cfg.shadow_mode and decision.source != RoutingSource.MANUAL_OVERRIDE:
        decision.shadow_active = True
        decision.executed_tier = TierName.WORKER_FAST
        decision.mode = ExecutionMode.DIRECT
        return
    if decision.mode == ExecutionMode.DIRECT and decision.executed_tier == TierName.ARCHITECT_MOE:
        sessions.set_sticky_tier(session_key, TierName.ARCHITECT_MOE)
    elif decision.source == RoutingSource.MANUAL_OVERRIDE and decision.executed_tier == TierName.WORKER_FAST:
        sessions.set_sticky_tier(session_key, TierName.WORKER_FAST)


async def _route_regular_turn(
    req: ChatCompletionRequest,
    cfg: Any,
    request_id: str,
    prompt_tokens: int,
    x_session_id: str | None,
    thinking_override: str,
) -> tuple[str, bool, Any, str | None]:
    obs = sessions.observe_turn(req.messages, explicit_session_id=x_session_id)
    obs_had_error = obs.latest_error_sig is not None
    if not obs.is_retry and obs.prev_request_id:
        await telemetry.label_previous_turn(
            obs.prev_request_id,
            had_error=obs_had_error,
            repeated_error=obs.repeated_prev_error,
        )

    ctx_limit = _resolve_context_limit(cfg)
    probe_ctx = extract_probe_context(req, obs, prompt_tokens_est=prompt_tokens, ctx_limit=ctx_limit)
    decision = evaluate_tier0(req, cfg, obs, probe_ctx=probe_ctx, thinking_override=thinking_override)
    if decision is None:
        decision = await _resolve_ambiguous_decision(req, cfg, obs, probe_ctx)
        decision = apply_thinking_override(decision, thinking_override, cfg.thinking_budget)
    elif cfg.routing_mode == RoutingMode.UNIFIED and decision.is_manual_override and decision.gold_label:
        decision.baseline_effort = evaluate_unified_rules(req, obs, probe_ctx, cfg).complexity.value

    decision.tool_profile = tool_trimmer.resolve_effective_profile(
        requested_profile=decision.tool_profile,
        locked_profile=obs.locked_tool_profile,
        messages=req.messages,
        cfg=cfg.tool_trimming,
    )
    sessions.lock_tool_profile(obs.session_key, decision.tool_profile)
    _apply_session_and_mode_policies(decision, cfg, obs.session_key)
    sessions.record_effort(obs.session_key, decision.complexity.value)
    sessions.record_request_id(obs.session_key, request_id)
    probe_snippet = system1.build_probe(req, ctx=probe_ctx) if cfg.store_probe_for_training else None
    return obs.session_key, obs_had_error, decision, probe_snippet


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    request: Request,
    x_session_id: str | None = Header(default=None),
):
    global _last_activity_ts
    _last_activity_ts = time.monotonic()
    cfg = cfg_manager.current
    request_id = uuid.uuid4().hex[:16]
    prompt_tokens = estimate_conversation_tokens(req.messages) + estimate_tools_tokens(req.tools)
    current_thinking_override = live_ring.get_thinking_override()

    sidecar = is_sidecar_request(req)
    if sidecar:
        session_key, obs_had_error, probe_snippet = "sidecar", False, None
        decision = evaluate_tier0(
            req,
            cfg,
            sessions.observe_turn([], "sidecar"),
            thinking_override=current_thinking_override,
        )
        assert decision is not None
    else:
        session_key, obs_had_error, decision, probe_snippet = await _route_regular_turn(
            req,
            cfg,
            request_id,
            prompt_tokens,
            x_session_id,
            current_thinking_override,
        )

    logger.info(
        "REQ=%s | eng=%-10s dec=%-13s exec=%-13s mode=%-19s cmp=%-12s budget=%-5s s1=%-14s src=%-22s | %.1fms | %s",
        request_id[:8],
        _active_engine_label(cfg),
        decision.decided_tier.value,
        decision.executed_tier.value,
        decision.mode.value,
        decision.complexity.value,
        str(decision.thinking_budget_tokens if decision.thinking_budget_tokens is not None else "def"),
        decision.system1_backend or "none",
        decision.source.value,
        decision.router_latency_ms,
        decision.reason,
    )

    consult_cb = (lambda ok: sessions.record_consult_outcome(session_key, ok)) if not sidecar else None
    try:
        return await proxy.execute(
            request_id=request_id,
            session_key=session_key,
            req=req,
            decision=decision,
            cfg=cfg,
            prompt_tokens_est=prompt_tokens,
            had_input_error=obs_had_error,
            probe_snippet=probe_snippet,
            on_consult_outcome=consult_cb,
            backend_spec=cfg_manager.active_backend,
            is_disconnected=request.is_disconnected,
        )
    except UpstreamStatusError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.body) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"Backend non raggiungibile: {exc}") from exc


admin_router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_admin_auth)])


@admin_router.get("/calibration")
async def get_calibration() -> dict[str, Any]:
    cfg = cfg_manager.current
    report = await telemetry.get_calibration_report(
        retrain_min_samples=cfg.system1.retrain_min_labeled_samples
    )
    return {
        "active_engine": _active_engine_label(cfg),
        "active_model": _active_model_label(cfg),
        "resident_tier": residency.resident_tier.value if residency.resident_tier else None,
        "shadow_mode": cfg.shadow_mode,
        "system1_engine": cfg.system1.engine.value,
        **system1.get_status(enabled=cfg.system1.enabled),
        "sessions": sessions.snapshot_stats(),
        **report,
    }


@admin_router.get("/export-training")
async def export_training(limit: int = Query(default=500, ge=1, le=5000)) -> dict[str, Any]:
    """Esporta campioni etichettati retroattivamente per calibrare soglie o addestrare Laya."""
    samples = await telemetry.export_labeled_samples(limit=limit)
    return {
        "count": len(samples),
        "samples": samples,
    }


@admin_router.post("/reload")
async def reload_config() -> dict[str, Any]:
    global job_store
    old_cfg, new_cfg = cfg_manager.reload()
    sessions.update_config(new_cfg.session)
    system1.reset_cached_model()
    live_ring.set_context_limit(_resolve_context_limit(new_cfg))
    live_ring.set_thinking_override(new_cfg.output_budget.thinking_override.value)
    if new_cfg.orchestrator.jobs_db_path != old_cfg.orchestrator.jobs_db_path:
        old_store = job_store
        new_store = StagedJobStore(new_cfg.orchestrator.jobs_db_path)
        await new_store.recover_orphaned_running(time.time())
        orchestrator.update_store(new_store)
        job_store = new_store
        old_store.close()
        logger.info("Orchestrator job_store ricaricato su %s", new_cfg.orchestrator.jobs_db_path)
    live_ring.set_backend_info(_active_engine_label(new_cfg), _active_model_label(new_cfg))

    if (
        old_cfg.system1.enabled
        and old_cfg.system1.engine == System1Engine.OLLAMA_LOGPROBS
        and (
            not new_cfg.system1.enabled
            or new_cfg.system1.engine != System1Engine.OLLAMA_LOGPROBS
            or old_cfg.system1.model != new_cfg.system1.model
        )
    ):
        await residency.evict_ollama_model(old_cfg.system1.base_url, old_cfg.system1.model)

    if TierName.WORKER_FAST in new_cfg.tiers:
        await residency.ensure_ollama_worker_context(new_cfg.tiers[TierName.WORKER_FAST])
    if new_cfg.system1.enabled:
        await residency.warmup_system1(new_cfg.system1)
        if new_cfg.system1.engine == System1Engine.LAYA:
            await system1.warmup(new_cfg.system1)

    return {
        "status": "reloaded",
        "config_path": str(cfg_manager.path),
        "active_engine": _active_engine_label(new_cfg),
        "active_model": _active_model_label(new_cfg),
        "routing_mode": new_cfg.routing_mode.value,
        "shadow_mode": new_cfg.shadow_mode,
        "system1_engine": new_cfg.system1.engine.value,
        "system1_checkpoint": new_cfg.system1.laya_checkpoint_path,
        "thinking_override": live_ring.get_thinking_override(),
        **system1.get_status(enabled=new_cfg.system1.enabled),
        "worker": new_cfg.tiers[TierName.WORKER_FAST].effective_model,
    }


@admin_router.get("/resources")
async def get_resources(top_n: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """Snapshot live di VRAM GPU, RAM, CPU e processi che sottraggono risorse agli LLM."""
    return await asyncio.to_thread(optimizer.scan_resources, cfg_manager.current.optimizer, top_n)


@admin_router.post("/optimize")
async def run_optimizer(body: OptimizeRequest | None = None) -> dict[str, Any]:
    """Attiva AI Focus Mode (default dry_run=true per anteprima sicura)."""
    req_body = body or OptimizeRequest()
    cfg = cfg_manager.current.optimizer
    if not cfg.enabled:
        raise HTTPException(status_code=400, detail="Optimizer disabilitato in configurazione")
    return await asyncio.to_thread(
        optimizer.optimize,
        cfg,
        action=req_body.mode,
        dry_run=req_body.dry_run,
        boost_llms=req_body.boost_llms,
    )


@admin_router.post("/optimize/restore")
async def restore_optimizer() -> dict[str, Any]:
    """Ripristina tutti i processi sospesi o throttled da AI Focus Mode."""
    return await asyncio.to_thread(optimizer.restore)


@admin_router.get("/live-telemetry")
async def get_live_telemetry(limit: int = Query(default=12, ge=1, le=32)) -> dict[str, Any]:
    """Anello in-memory degli ultimi turni (solo metriche numeriche, zero prompt o segreti)."""
    return live_ring.snapshot(limit=limit)


@admin_router.get("/thinking")
async def get_thinking_mode() -> dict[str, Any]:
    """Restituisce la modalità di thinking attiva (auto | on | off)."""
    return {
        "mode": live_ring.get_thinking_override(),
        "output_budget_enabled": cfg_manager.current.output_budget.enabled,
    }


@admin_router.post("/thinking")
async def set_thinking_mode(body: ThinkingModeRequest) -> dict[str, Any]:
    """Cambia a caldo la modalità di thinking (auto | on | off) senza riavviare il backend."""
    live_ring.set_thinking_override(body.mode.value)
    logger.info("Thinking mode impostato a '%s' via admin API", body.mode.value)
    return {
        "mode": live_ring.get_thinking_override(),
        "output_budget_enabled": cfg_manager.current.output_budget.enabled,
    }


app.include_router(admin_router)
orchestrator_router = create_orchestrator_router(
    get_orchestrator=lambda: orchestrator,
    get_config=lambda: cfg_manager.current,
)
app.include_router(orchestrator_router)
