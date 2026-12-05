from __future__ import annotations

import re
import time

from app.config import OutputBudgetConfig, RouterConfig, RoutingMode, ThinkingOverrideMode
from app.router.inspector import classify_message, is_sidecar_request
from app.schemas import (
    ChatCompletionRequest,
    ComplexityClass,
    ExecutionMode,
    PruningLevel,
    RouteDecision,
    RoutingSource,
    TierName,
    ToolProfile,
    TurnKind,
    extract_message_text,
)
from app.state.session_store import TurnObservation

_DIR_ARCHITECT = re.compile(r"(?i)(?:^|\s)@(architect|moe|deep|sys2)\b")
_DIR_FAST = re.compile(r"(?i)(?:^|\s)@(fast|worker|sys1)\b")


def apply_output_budget(decision: RouteDecision, budget: OutputBudgetConfig) -> RouteDecision:
    """Applica il profilo adattivo a 3 livelli (+ worker_think) su thinking_enabled e max_tokens_cap."""
    if not budget.enabled:
        return decision

    if decision.complexity == ComplexityClass.TRIVIAL:
        decision.thinking_enabled = budget.trivial_thinking
        decision.max_tokens_cap = budget.trivial_max_tokens
    elif decision.complexity == ComplexityClass.WORKER_THINK:
        decision.thinking_enabled = budget.worker_think_thinking
        decision.max_tokens_cap = budget.worker_think_max_tokens
    elif decision.complexity == ComplexityClass.DEEP:
        decision.thinking_enabled = budget.deep_thinking
        decision.max_tokens_cap = budget.deep_max_tokens
    else:
        decision.thinking_enabled = budget.standard_thinking
        decision.max_tokens_cap = budget.standard_max_tokens
    return decision


def apply_thinking_override(
    decision: RouteDecision,
    override: ThinkingOverrideMode | str | None,
) -> RouteDecision:
    """Applica il toggle manuale globale (auto | on | off).

    Precedenza: sidecar (sempre OFF) > comando per-messaggio (@deep/@fast o alias) > toggle globale > euristica.
    """
    if override is None:
        return decision
    mode = ThinkingOverrideMode(str(override).lower())
    if mode == ThinkingOverrideMode.AUTO:
        return decision
    if decision.source in (RoutingSource.SIDECAR_BYPASS, RoutingSource.MANUAL_OVERRIDE):
        return decision
    if mode == ThinkingOverrideMode.OFF:
        decision.thinking_enabled = False
        if "[thinking=OFF]" not in decision.reason:
            decision.reason = f"{decision.reason} [thinking=OFF]"
        return decision
    # ThinkingOverrideMode.ON
    decision.thinking_enabled = True
    if "[thinking=ON]" not in decision.reason:
        decision.reason = f"{decision.reason} [thinking=ON]"
    return decision


def _finalize(
    decision: RouteDecision,
    cfg: RouterConfig,
    *,
    thinking_override: ThinkingOverrideMode | str | None = None,
) -> RouteDecision:
    if cfg.routing_mode == RoutingMode.UNIFIED or TierName.ARCHITECT_MOE not in cfg.tiers:
        decision.executed_tier = TierName.WORKER_FAST
        decision.mode = ExecutionMode.DIRECT
        if decision.decided_tier == TierName.ARCHITECT_MOE:
            decision.decided_tier = TierName.WORKER_FAST
    decision = apply_output_budget(decision, cfg.output_budget)
    effective_override = (
        thinking_override if thinking_override is not None else cfg.output_budget.thinking_override
    )
    return apply_thinking_override(decision, effective_override)


def evaluate_tier0(
    req: ChatCompletionRequest,
    cfg: RouterConfig,
    obs: TurnObservation,
    *,
    thinking_override: ThinkingOverrideMode | str | None = None,
) -> RouteDecision | None:
    t0 = time.perf_counter()

    # 1. Richieste collaterali IDE (titolo, condense) -> mai sul MoE, niente tool, cap basso
    if is_sidecar_request(req):
        dec = _make(
            TierName.WORKER_FAST,
            RoutingSource.SIDECAR_BYPASS,
            "Richiesta utility/sidecar IDE",
            t0,
            complexity=ComplexityClass.TRIVIAL,
            tool_profile=ToolProfile.NONE,
            pruning_level=PruningLevel.MINIMAL,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    # 2. Alias modello esplicito selezionato dall'IDE
    m_low = req.model.lower()
    if m_low in ("sysrouter/architect", "architect", TierName.ARCHITECT_MOE):
        dec = _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.MANUAL_OVERRIDE,
            "Model alias architect",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=ToolProfile.FULL,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)
    if m_low in ("sysrouter/fast", "fast", TierName.WORKER_FAST):
        dec = _make(
            TierName.WORKER_FAST,
            RoutingSource.MANUAL_OVERRIDE,
            "Model alias fast",
            t0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    last_msg = req.messages[-1] if req.messages else {}
    last_kind = classify_message(last_msg)
    last_text = extract_message_text(last_msg)

    # 3. Bug 6 fix: direttive @architect/@fast valutate SOLO su turni reali dell'utente umano
    if last_kind == TurnKind.HUMAN_USER:
        if _DIR_ARCHITECT.search(last_text):
            dec = _make(
                TierName.ARCHITECT_MOE,
                RoutingSource.MANUAL_OVERRIDE,
                "Direttiva @architect",
                t0,
                complexity=ComplexityClass.DEEP,
                tool_profile=ToolProfile.FULL,
            )
            return _finalize(dec, cfg, thinking_override=thinking_override)
        if _DIR_FAST.search(last_text):
            dec = _make(
                TierName.WORKER_FAST,
                RoutingSource.MANUAL_OVERRIDE,
                "Direttiva @fast",
                t0,
                complexity=ComplexityClass.STANDARD,
                tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
            )
            return _finalize(dec, cfg, thinking_override=thinking_override)

    # 4. Circuit-Breaker: Consulto MoE prima, Full Architect sticky se il consulto non è bastato
    if obs.breaker_tripped:
        can_consult = (
            cfg.routing_mode == RoutingMode.DUAL_TIER
            and TierName.ARCHITECT_MOE in cfg.tiers
            and cfg.consult.enabled
            and obs.sticky_tier == TierName.WORKER_FAST
            and obs.total_consults < cfg.system1.max_consults_before_escalate
        )
        if can_consult:
            dec = RouteDecision(
                decided_tier=TierName.ARCHITECT_MOE,
                executed_tier=TierName.WORKER_FAST,
                mode=ExecutionMode.CONSULT_THEN_WORKER,
                source=RoutingSource.CIRCUIT_BREAKER_CONSULT,
                reason=f"Consulto MoE: {obs.breaker_reason}",
                router_latency_ms=(time.perf_counter() - t0) * 1000,
                complexity=ComplexityClass.WORKER_THINK,
                tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
                pruning_level=PruningLevel.EPOCH_STANDARD,
            )
            return _finalize(dec, cfg, thinking_override=thinking_override)
        dec = _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.CIRCUIT_BREAKER_ESCALATE,
            obs.breaker_reason or "Escalation circuit-breaker",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=ToolProfile.FULL,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    # 5. Sessione già sticky su ARCHITECT_MOE (evita ping-pong tra turni)
    if obs.sticky_tier == TierName.ARCHITECT_MOE:
        dec = _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.SESSION_STICKY,
            "Tier sticky architect attivo (isteresi)",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    # 6. Keyword architetturali valutate SOLO su veri turni HUMAN_USER
    if last_kind == TurnKind.HUMAN_USER:
        low = last_text.lower()
        for kw in cfg.architect_keywords:
            if kw.lower() in low:
                unified_only = cfg.routing_mode == RoutingMode.UNIFIED or TierName.ARCHITECT_MOE not in cfg.tiers
                dec = _make(
                    TierName.WORKER_FAST if unified_only else TierName.ARCHITECT_MOE,
                    RoutingSource.HEURISTIC_FASTPATH,
                    f"Keyword utente: '{kw}'",
                    t0,
                    complexity=ComplexityClass.WORKER_THINK if unified_only else ComplexityClass.DEEP,
                    tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
                )
                return _finalize(dec, cfg, thinking_override=thinking_override)

    # 7. Tool output pulito (sia role=tool sia Cline/Roo tool-in-user) -> resta sul worker senza interrogare S1
    if last_kind == TurnKind.TOOL_OUTPUT and obs.latest_error_sig is None:
        dec = _make(
            TierName.WORKER_FAST,
            RoutingSource.HEURISTIC_FASTPATH,
            "Tool output senza errori -> continua su worker",
            t0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
            pruning_level=PruningLevel.EPOCH_STANDARD,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    # In modalità unified senza System 1 attivo, risolve direttamente su worker_fast
    if cfg.routing_mode == RoutingMode.UNIFIED and not cfg.system1.enabled:
        if obs.latest_error_sig is not None and cfg.output_budget.enabled:
            dec = _make(
                TierName.WORKER_FAST,
                RoutingSource.HEURISTIC_FASTPATH,
                "Errore rilevato nel turno -> adaptive thinking",
                t0,
                complexity=ComplexityClass.WORKER_THINK,
                tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
                pruning_level=PruningLevel.MINIMAL,
            )
            return _finalize(dec, cfg, thinking_override=thinking_override)
        dec = _make(
            TierName.WORKER_FAST,
            RoutingSource.HEURISTIC_FASTPATH,
            "Unified single-model direct",
            t0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
            pruning_level=PruningLevel.MINIMAL,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    # Turno umano ambiguo su sessione worker: lascia decidere System 1 (Laya multi-testa su CPU)
    return None


def _make(
    tier: TierName,
    source: RoutingSource,
    reason: str,
    t0: float,
    *,
    complexity: ComplexityClass = ComplexityClass.STANDARD,
    tool_profile: ToolProfile = ToolProfile.FULL,
    pruning_level: PruningLevel = PruningLevel.EPOCH_STANDARD,
) -> RouteDecision:
    return RouteDecision(
        decided_tier=tier,
        executed_tier=tier,
        source=source,
        reason=reason,
        router_latency_ms=(time.perf_counter() - t0) * 1000,
        complexity=complexity,
        tool_profile=tool_profile,
        pruning_level=pruning_level,
    )
