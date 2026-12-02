from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException, Query

from app.backends.proxy import InferenceProxy, UpstreamStatusError
from app.config import ConfigManager, OptimizerAction, System1Engine
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.inspector import is_sidecar_request
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RoutingSource,
    TierName,
    estimate_conversation_tokens,
    estimate_tools_tokens,
)
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.telemetry import TelemetryDB
from app.system.optimizer import ResourceOptimizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-20s | %(message)s",
)
logger = logging.getLogger("sysrouter")

cfg_manager = ConfigManager()
sessions = SessionStore(cfg_manager.current.session)
pruner = MonotonicContextPruner()
tool_trimmer = CacheSafeToolTrimmer()
telemetry = TelemetryDB(cfg_manager.current.sqlite_path)
optimizer = ResourceOptimizer()

http_client: httpx.AsyncClient
residency: ResidencyManager
system1: System1Classifier
consultant: ArchitectConsultant
proxy: InferenceProxy


@asynccontextmanager
async def lifespan(_: FastAPI):
    global http_client, residency, system1, consultant, proxy
    http_client = httpx.AsyncClient(limits=httpx.Limits(max_connections=40, max_keepalive_connections=20))
    residency = ResidencyManager(http_client)
    system1 = System1Classifier(http_client)
    consultant = ArchitectConsultant(http_client)
    proxy = InferenceProxy(http_client, residency, pruner, consultant, telemetry, tool_trimmer=tool_trimmer)

    cfg = cfg_manager.current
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

    logger.info(
        "Sistema One attivo su http://%s:%d/v1 | config=%s | s1=%s | shadow_mode=%s | tool_trim=%s",
        cfg.host,
        cfg.port,
        cfg_manager.path,
        cfg.system1.engine.value,
        cfg.shadow_mode,
        cfg.tool_trimming.enabled,
    )
    yield
    # Ripristina sempre eventuali processi sospesi/throttled allo spegnimento
    await asyncio.to_thread(optimizer.restore)
    await http_client.aclose()
    telemetry.close()


app = FastAPI(title="Sistema One — Laya Multi-Decision Local Inference Engine", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, Any]:
    cfg = cfg_manager.current
    res_status = await residency.health_check(cfg)
    return {
        "status": "ok",
        "config_path": str(cfg_manager.path),
        "shadow_mode": cfg.shadow_mode,
        "system1_engine": cfg.system1.engine.value,
        "system1_enabled": cfg.system1.enabled,
        "tool_trimming_enabled": cfg.tool_trimming.enabled,
        "output_budget_enabled": cfg.output_budget.enabled,
        "sessions": sessions.snapshot_stats(),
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


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    x_session_id: str | None = Header(default=None),
):
    cfg = cfg_manager.current
    request_id = uuid.uuid4().hex[:16]
    prompt_tokens = estimate_conversation_tokens(req.messages) + estimate_tools_tokens(req.tools)

    # Richieste sidecar bypassano session store e labeling retroattivo
    sidecar = is_sidecar_request(req)
    probe_snippet: str | None = None
    if sidecar:
        session_key = "sidecar"
        obs_had_error = False
        decision = evaluate_tier0(req, cfg, sessions.observe_turn([], "sidecar"))
        assert decision is not None
    else:
        obs = sessions.observe_turn(req.messages, explicit_session_id=x_session_id)
        session_key = obs.session_key
        obs_had_error = obs.latest_error_sig is not None

        # Etichetta retroattivamente il turno precedente su SQLite
        if not obs.is_retry and obs.prev_request_id:
            await telemetry.label_previous_turn(
                obs.prev_request_id,
                had_error=obs_had_error,
                repeated_error=obs.repeated_prev_error,
            )

        decision = evaluate_tier0(req, cfg, obs)
        if decision is None:
            decision = await system1.classify(req, cfg, obs=obs)

        # Risoluzione cache-safe del profilo tool (evita flip-flop mid-session che rompono la KV cache)
        decision.tool_profile = tool_trimmer.resolve_effective_profile(
            requested_profile=decision.tool_profile,
            locked_profile=obs.locked_tool_profile,
            messages=req.messages,
            cfg=cfg.tool_trimming,
        )
        sessions.lock_tool_profile(session_key, decision.tool_profile)

        if cfg.store_probe_for_training:
            probe_snippet = system1.build_probe(req)

        # Shadow mode: registra la decisione reale ma forza l'esecuzione su worker_fast (salvo override manuali)
        if cfg.shadow_mode and decision.source != RoutingSource.MANUAL_OVERRIDE:
            decision.shadow_active = True
            decision.executed_tier = TierName.WORKER_FAST
            decision.mode = ExecutionMode.DIRECT
        else:
            # Aggiorna il tier sticky della sessione solo su esecuzione diretta (non su consulto)
            if decision.mode == ExecutionMode.DIRECT and decision.executed_tier == TierName.ARCHITECT_MOE:
                sessions.set_sticky_tier(session_key, TierName.ARCHITECT_MOE)
            elif decision.source == RoutingSource.MANUAL_OVERRIDE and decision.executed_tier == TierName.WORKER_FAST:
                sessions.set_sticky_tier(session_key, TierName.WORKER_FAST)

        sessions.record_request_id(
            session_key,
            request_id,
            consult_used=(decision.mode == ExecutionMode.CONSULT_THEN_WORKER and not decision.shadow_active),
        )

    logger.info(
        "REQ=%s | dec=%-13s exec=%-13s mode=%-19s cmp=%-12s tools=%-4s think=%-5s src=%-22s | %.1fms | %s",
        request_id[:8],
        decision.decided_tier.value,
        decision.executed_tier.value,
        decision.mode.value,
        decision.complexity.value,
        decision.tool_profile.value,
        str(decision.thinking_enabled).lower(),
        decision.source.value,
        decision.router_latency_ms,
        decision.reason,
    )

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
        )
    except UpstreamStatusError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.body) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"Backend non raggiungibile: {exc}") from exc


@app.get("/v1/admin/calibration")
async def get_calibration() -> dict[str, Any]:
    cfg = cfg_manager.current
    report = await telemetry.get_calibration_report(
        retrain_min_samples=cfg.system1.retrain_min_labeled_samples
    )
    return {
        "resident_tier": residency.resident_tier.value if residency.resident_tier else None,
        "shadow_mode": cfg.shadow_mode,
        "system1_engine": cfg.system1.engine.value,
        "sessions": sessions.snapshot_stats(),
        **report,
    }


@app.get("/v1/admin/export-training")
async def export_training(limit: int = Query(default=500, ge=1, le=5000)) -> dict[str, Any]:
    """Esporta campioni etichettati retroattivamente per calibrare soglie o addestrare Laya."""
    samples = await telemetry.export_labeled_samples(limit=limit)
    return {
        "count": len(samples),
        "samples": samples,
    }


@app.post("/v1/admin/reload")
async def reload_config() -> dict[str, Any]:
    old_cfg, new_cfg = cfg_manager.reload()
    sessions.update_config(new_cfg.session)
    system1.reset_cached_model()

    # Bug 9 fix: scarica il vecchio modello Ollama di System 1 se era Ollama ed è cambiato/disabilitato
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

    return {
        "status": "reloaded",
        "config_path": str(cfg_manager.path),
        "shadow_mode": new_cfg.shadow_mode,
        "system1_engine": new_cfg.system1.engine.value,
        "system1_checkpoint": new_cfg.system1.laya_checkpoint_path,
        "worker": new_cfg.tiers[TierName.WORKER_FAST].effective_model,
    }


@app.get("/v1/admin/resources")
async def get_resources(top_n: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    """Snapshot live di VRAM GPU, RAM, CPU e processi che sottraggono risorse agli LLM."""
    return await asyncio.to_thread(optimizer.scan_resources, cfg_manager.current.optimizer, top_n)


@app.post("/v1/admin/optimize")
async def run_optimizer(
    dry_run: bool = Query(default=True),
    mode: OptimizerAction | None = Query(default=None),
    boost_llms: bool | None = Query(default=None),
) -> dict[str, Any]:
    """Attiva AI Focus Mode (default dry_run=true per anteprima sicura)."""
    cfg = cfg_manager.current.optimizer
    if not cfg.enabled:
        raise HTTPException(status_code=400, detail="Optimizer disabilitato in configurazione")
    return await asyncio.to_thread(
        optimizer.optimize,
        cfg,
        action=mode,
        dry_run=dry_run,
        boost_llms=boost_llms,
    )


@app.post("/v1/admin/optimize/restore")
async def restore_optimizer() -> dict[str, Any]:
    """Ripristina tutti i processi sospesi o throttled da AI Focus Mode."""
    return await asyncio.to_thread(optimizer.restore)
