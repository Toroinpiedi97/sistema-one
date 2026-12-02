from __future__ import annotations

import re
import time

from app.config import RouterConfig
from app.router.inspector import classify_message, is_sidecar_request
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RouteDecision,
    RoutingSource,
    TierName,
    TurnKind,
    extract_message_text,
)
from app.state.session_store import TurnObservation

_DIR_ARCHITECT = re.compile(r"(?i)(?:^|\s)@(architect|moe|deep|sys2)\b")
_DIR_FAST = re.compile(r"(?i)(?:^|\s)@(fast|worker|sys1)\b")


def evaluate_tier0(
    req: ChatCompletionRequest,
    cfg: RouterConfig,
    obs: TurnObservation,
) -> RouteDecision | None:
    t0 = time.perf_counter()

    # 1. Richieste collaterali IDE (titolo, condense) -> mai sul MoE, mai sul breaker
    if is_sidecar_request(req):
        return _make(
            TierName.WORKER_FAST,
            RoutingSource.SIDECAR_BYPASS,
            "Richiesta utility/sidecar IDE",
            t0,
        )

    # 2. Alias modello esplicito selezionato dall'IDE
    m_low = req.model.lower()
    if m_low in ("sysrouter/architect", "architect", TierName.ARCHITECT_MOE):
        return _make(TierName.ARCHITECT_MOE, RoutingSource.MANUAL_OVERRIDE, "Model alias architect", t0)
    if m_low in ("sysrouter/fast", "fast", TierName.WORKER_FAST):
        return _make(TierName.WORKER_FAST, RoutingSource.MANUAL_OVERRIDE, "Model alias fast", t0)

    last_msg = req.messages[-1] if req.messages else {}
    last_kind = classify_message(last_msg)
    last_text = extract_message_text(last_msg)

    # 3. Bug 6 fix: direttive @architect/@fast valutate SOLO su turni reali dell'utente umano
    if last_kind == TurnKind.HUMAN_USER:
        if _DIR_ARCHITECT.search(last_text):
            return _make(TierName.ARCHITECT_MOE, RoutingSource.MANUAL_OVERRIDE, "Direttiva @architect", t0)
        if _DIR_FAST.search(last_text):
            return _make(TierName.WORKER_FAST, RoutingSource.MANUAL_OVERRIDE, "Direttiva @fast", t0)

    # 4. Circuit-Breaker: preferisce Consulto compatto (Salto #2) invece di full escalation
    if obs.breaker_tripped:
        if cfg.consult.enabled and obs.sticky_tier == TierName.WORKER_FAST:
            return RouteDecision(
                decided_tier=TierName.ARCHITECT_MOE,
                executed_tier=TierName.WORKER_FAST,
                mode=ExecutionMode.CONSULT_THEN_WORKER,
                source=RoutingSource.CIRCUIT_BREAKER_CONSULT,
                reason=f"Consulto MoE: {obs.breaker_reason}",
                router_latency_ms=(time.perf_counter() - t0) * 1000,
            )
        return _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.CIRCUIT_BREAKER_ESCALATE,
            obs.breaker_reason or "Escalation circuit-breaker",
            t0,
        )

    # 5. Sessione già sticky su ARCHITECT_MOE (evita ping-pong tra turni)
    if obs.sticky_tier == TierName.ARCHITECT_MOE:
        return _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.SESSION_STICKY,
            "Tier sticky architect attivo (isteresi)",
            t0,
        )

    # 6. Keyword architetturali valutate SOLO su veri turni HUMAN_USER
    if last_kind == TurnKind.HUMAN_USER:
        low = last_text.lower()
        for kw in cfg.architect_keywords:
            if kw.lower() in low:
                return _make(
                    TierName.ARCHITECT_MOE,
                    RoutingSource.HEURISTIC_FASTPATH,
                    f"Keyword utente: '{kw}'",
                    t0,
                )

    # 7. Tool output pulito (sia role=tool sia Cline/Roo tool-in-user) -> resta sul worker senza interrogare S1
    if last_kind == TurnKind.TOOL_OUTPUT and obs.latest_error_sig is None:
        return _make(
            TierName.WORKER_FAST,
            RoutingSource.HEURISTIC_FASTPATH,
            "Tool output senza errori -> continua su worker",
            t0,
        )

    # Turno umano ambiguo su sessione worker: lascia decidere System 1 (1-token logprobs)
    return None


def _make(tier: TierName, source: RoutingSource, reason: str, t0: float) -> RouteDecision:
    return RouteDecision(
        decided_tier=tier,
        executed_tier=tier,
        source=source,
        reason=reason,
        router_latency_ms=(time.perf_counter() - t0) * 1000,
    )
