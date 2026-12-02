from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Header, HTTPException

from app.backends.proxy import InferenceProxy, UpstreamStatusError
from app.config import ConfigManager
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.inspector import is_sidecar_request
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RoutingSource,
    TierName,
    estimate_conversation_tokens,
)
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.telemetry import TelemetryDB

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-20s | %(message)s",
)
logger = logging.getLogger("sysrouter")

cfg_manager = ConfigManager("config.yaml")
sessions = SessionStore(cfg_manager.current.session)
pruner = MonotonicContextPruner()
telemetry = TelemetryDB(cfg_manager.current.sqlite_path)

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
    proxy = InferenceProxy(http_client, residency, pruner, consultant, telemetry)

    cfg = cfg_manager.current
    if TierName.WORKER_FAST in cfg.tiers:
        await residency.ensure_ollama_worker_context(cfg.tiers[TierName.WORKER_FAST])
    await residency.warmup_system1(cfg.system1)

    logger.info(
        "SysRouter v2 attivo su http://%s:%d/v1 (shadow_mode=%s)",
        cfg.host,
        cfg.port,
        cfg.shadow_mode,
    )
    yield
    await http_client.aclose()
    telemetry.close()


app = FastAPI(title="SysRouter v2 — Session-Aware Local Inference Engine", lifespan=lifespan)


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    now = int(time.time())
    ids = [cfg_manager.current.virtual_model_name, "sysrouter/fast", "sysrouter/architect"]
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model", "created": now, "owned_by": "sysrouter-v2"} for mid in ids],
    }


@app.post("/v1/chat/completions")
async def chat_completions(
    req: ChatCompletionRequest,
    x_session_id: str | None = Header(default=None),
):
    cfg = cfg_manager.current
    request_id = uuid.uuid4().hex[:16]
    prompt_tokens = estimate_conversation_tokens(req.messages)

    # Richieste sidecar bypassano session store e labeling retroattivo
    sidecar = is_sidecar_request(req)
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
            decision = await system1.classify(req, cfg.system1)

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
        "REQ=%s | dec=%-13s exec=%-13s mode=%-19s src=%-24s | %.1fms | %s",
        request_id[:8],
        decision.decided_tier.value,
        decision.executed_tier.value,
        decision.mode.value,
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
        )
    except UpstreamStatusError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.body) from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=503, detail=f"Backend non raggiungibile: {exc}") from exc


@app.get("/v1/admin/calibration")
async def get_calibration() -> dict[str, Any]:
    report = await telemetry.get_calibration_report()
    return {
        "resident_tier": residency.resident_tier.value if residency.resident_tier else None,
        "shadow_mode": cfg_manager.current.shadow_mode,
        "sessions": sessions.snapshot_stats(),
        **report,
    }


@app.post("/v1/admin/reload")
async def reload_config() -> dict[str, Any]:
    old_cfg, new_cfg = cfg_manager.reload()
    sessions.update_config(new_cfg.session)

    # Bug 9 fix: scarica il vecchio modello di System 1 se è cambiato o è stato disabilitato
    if old_cfg.system1.enabled and (
        not new_cfg.system1.enabled or old_cfg.system1.model != new_cfg.system1.model
    ):
        await residency.evict_ollama_model(old_cfg.system1.base_url, old_cfg.system1.model)

    if TierName.WORKER_FAST in new_cfg.tiers:
        await residency.ensure_ollama_worker_context(new_cfg.tiers[TierName.WORKER_FAST])
    if new_cfg.system1.enabled:
        await residency.warmup_system1(new_cfg.system1)

    return {
        "status": "reloaded",
        "shadow_mode": new_cfg.shadow_mode,
        "system1": new_cfg.system1.model,
        "worker": new_cfg.tiers[TierName.WORKER_FAST].effective_model,
    }
