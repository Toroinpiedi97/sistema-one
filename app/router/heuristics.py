from __future__ import annotations

import re
import time

from app.config import OutputBudgetConfig, RouterConfig, RoutingMode, ThinkingBudgetConfig, ThinkingOverrideMode
from app.router.inspector import classify_message, is_sidecar_request
from app.router.unified_rules import (
    ProbeContext,
    evaluate_unified_rules,
    extract_probe_context,
    resolve_thinking_budget,
    strip_fenced_code,
)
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
    estimate_conversation_tokens,
    estimate_tools_tokens,
    extract_message_text,
)
from app.state.session_store import TurnObservation

_DIR_DEEP = re.compile(r"(?i)(?:^|\s)@(deep|architect|moe|sys2)\b")
_DIR_STD = re.compile(r"(?i)(?:^|\s)@(std|low|worker|sys1)\b")
_DIR_TRIVIAL = re.compile(r"(?i)(?:^|\s)@(trivial|fast)\b")


def apply_output_budget(
    decision: RouteDecision,
    budget: OutputBudgetConfig,
    thinking_budget: ThinkingBudgetConfig | None = None,
) -> RouteDecision:
    """Applica il profilo adattivo su thinking_enabled, max_tokens_cap e thinking_budget_tokens."""
    if budget.enabled:
        _apply_legacy_output_budget(decision, budget)

    if thinking_budget is not None and thinking_budget.enabled:
        # I sidecar (titoli/riassunti brevi) forzano sempre budget 0 per non svuotare max_tokens<=64
        tokens = (
            0
            if decision.source == RoutingSource.SIDECAR_BYPASS
            else resolve_thinking_budget(decision.complexity, thinking_budget)
        )
        decision.thinking_budget_tokens = tokens
        if tokens is not None:
            decision.thinking_enabled = tokens != 0

    return decision


def _apply_legacy_output_budget(decision: RouteDecision, budget: OutputBudgetConfig) -> None:
    mapping = {
        ComplexityClass.TRIVIAL: (budget.trivial_thinking, budget.trivial_max_tokens),
        ComplexityClass.WORKER_THINK: (budget.worker_think_thinking, budget.worker_think_max_tokens),
        ComplexityClass.DEEP: (budget.deep_thinking, budget.deep_max_tokens),
        ComplexityClass.STANDARD: (budget.standard_thinking, budget.standard_max_tokens),
    }
    think, cap = mapping.get(decision.complexity, (budget.standard_thinking, budget.standard_max_tokens))
    decision.thinking_enabled = think
    if budget.apply_max_tokens_cap:
        decision.max_tokens_cap = cap


def apply_thinking_override(
    decision: RouteDecision,
    override: ThinkingOverrideMode | str | None,
    thinking_budget: ThinkingBudgetConfig | None = None,
) -> RouteDecision:
    """Applica il toggle manuale globale (auto | on | off) in modo cache-safe anche su thinking_budget_tokens.

    Precedenza: sidecar (sempre OFF) > comando per-messaggio (@deep/@fast/@std o alias) > toggle globale > euristica.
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
        if thinking_budget is not None and thinking_budget.enabled:
            decision.thinking_budget_tokens = 0
        if "[thinking=OFF]" not in decision.reason:
            decision.reason = f"{decision.reason} [thinking=OFF]"
        return decision
    # ThinkingOverrideMode.ON
    decision.thinking_enabled = True
    if thinking_budget is not None and thinking_budget.enabled and (
        decision.thinking_budget_tokens is None or decision.thinking_budget_tokens == 0
    ):
        decision.thinking_budget_tokens = (
            thinking_budget.deep_tokens if thinking_budget.deep_tokens != 0 else thinking_budget.standard_tokens
        )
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
    decision = apply_output_budget(decision, cfg.output_budget, cfg.thinking_budget)
    effective_override = (
        thinking_override if thinking_override is not None else cfg.output_budget.thinking_override
    )
    return apply_thinking_override(decision, effective_override, cfg.thinking_budget)


def _match_model_alias(req: ChatCompletionRequest, obs: TurnObservation, t0: float) -> RouteDecision | None:
    """Alias modello IDE: fa override operativo ma NON genera Gold Label (può restare fissato su tutta la chat)."""
    m_low = req.model.lower()
    if m_low in ("sysrouter/architect", "architect", TierName.ARCHITECT_MOE):
        return _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.MANUAL_OVERRIDE,
            "Model alias architect",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
        )
    if m_low in ("sysrouter/fast", "fast", TierName.WORKER_FAST):
        return _make(
            TierName.WORKER_FAST,
            RoutingSource.MANUAL_OVERRIDE,
            "Model alias fast",
            t0,
            complexity=ComplexityClass.TRIVIAL,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
        )
    return None


def _match_human_directive(last_text: str, obs: TurnObservation, t0: float) -> RouteDecision | None:
    """Direttive esplicite per-turno (@trivial/@fast, @std/@low, @deep/@architect) fuori dai code block -> Gold Label."""
    plain = strip_fenced_code(last_text)
    if _DIR_DEEP.search(plain):
        return _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.MANUAL_OVERRIDE,
            "Direttiva @deep/@architect",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
            is_manual_override=True,
            gold_label=ComplexityClass.DEEP.value,
        )
    if _DIR_STD.search(plain):
        return _make(
            TierName.WORKER_FAST,
            RoutingSource.MANUAL_OVERRIDE,
            "Direttiva @std/@low",
            t0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
            is_manual_override=True,
            gold_label=ComplexityClass.STANDARD.value,
        )
    if _DIR_TRIVIAL.search(plain):
        return _make(
            TierName.WORKER_FAST,
            RoutingSource.MANUAL_OVERRIDE,
            "Direttiva @trivial/@fast",
            t0,
            complexity=ComplexityClass.TRIVIAL,
            tool_profile=obs.locked_tool_profile or ToolProfile.CORE,
            is_manual_override=True,
            gold_label=ComplexityClass.TRIVIAL.value,
        )
    return None


def _handle_circuit_breaker(cfg: RouterConfig, obs: TurnObservation, t0: float) -> RouteDecision:
    can_consult = (
        cfg.routing_mode == RoutingMode.DUAL_TIER
        and TierName.ARCHITECT_MOE in cfg.tiers
        and cfg.consult.enabled
        and obs.sticky_tier == TierName.WORKER_FAST
        and obs.total_consults < cfg.system1.max_consults_before_escalate
    )
    if can_consult:
        return RouteDecision(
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
    return _make(
        TierName.ARCHITECT_MOE,
        RoutingSource.CIRCUIT_BREAKER_ESCALATE,
        obs.breaker_reason or "Escalation circuit-breaker",
        t0,
        complexity=ComplexityClass.DEEP,
        tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
    )


def _match_architect_keyword(last_text: str, cfg: RouterConfig, obs: TurnObservation, t0: float) -> RouteDecision | None:
    low = strip_fenced_code(last_text).lower()
    for kw in cfg.architect_keywords:
        if kw.lower() in low:
            return _make(
                TierName.ARCHITECT_MOE,
                RoutingSource.HEURISTIC_FASTPATH,
                f"Keyword utente: '{kw}'",
                t0,
                complexity=ComplexityClass.DEEP,
                tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
            )
    return None


def _resolve_tier0_human_or_state(
    last_kind: TurnKind,
    last_text: str,
    cfg: RouterConfig,
    obs: TurnObservation,
    t0: float,
) -> RouteDecision | None:
    if last_kind == TurnKind.HUMAN_USER:
        dir_dec = _match_human_directive(last_text, obs, t0)
        if dir_dec is not None:
            return dir_dec
    if obs.breaker_tripped:
        return _handle_circuit_breaker(cfg, obs, t0)
    if obs.sticky_tier == TierName.ARCHITECT_MOE:
        return _make(
            TierName.ARCHITECT_MOE,
            RoutingSource.SESSION_STICKY,
            "Tier sticky architect attivo (isteresi)",
            t0,
            complexity=ComplexityClass.DEEP,
            tool_profile=obs.locked_tool_profile or ToolProfile.FULL,
        )
    if last_kind == TurnKind.HUMAN_USER:
        return _match_architect_keyword(last_text, cfg, obs, t0)
    return None


def evaluate_tier0(
    req: ChatCompletionRequest,
    cfg: RouterConfig,
    obs: TurnObservation,
    *,
    probe_ctx: ProbeContext | None = None,
    thinking_override: ThinkingOverrideMode | str | None = None,
) -> RouteDecision | None:
    t0 = time.perf_counter()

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

    alias_dec = _match_model_alias(req, obs, t0)
    if alias_dec is not None:
        return _finalize(alias_dec, cfg, thinking_override=thinking_override)

    last_msg = req.messages[-1] if req.messages else {}
    last_kind = classify_message(last_msg)
    last_text = extract_message_text(last_msg)

    hard_dec = _resolve_tier0_human_or_state(last_kind, last_text, cfg, obs, t0)
    if hard_dec is not None:
        return _finalize(hard_dec, cfg, thinking_override=thinking_override)

    if last_kind == TurnKind.TOOL_OUTPUT and obs.latest_error_sig is None:
        dec = _make(
            TierName.WORKER_FAST,
            RoutingSource.HEURISTIC_FASTPATH,
            "Tool output senza errori -> continua su worker",
            t0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=obs.locked_tool_profile or (ToolProfile.CORE if cfg.tool_trimming.enabled else ToolProfile.FULL),
            pruning_level=PruningLevel.EPOCH_STANDARD,
        )
        return _finalize(dec, cfg, thinking_override=thinking_override)

    if cfg.routing_mode == RoutingMode.UNIFIED and not cfg.system1.enabled:
        ctx = probe_ctx
        if ctx is None:
            est = estimate_conversation_tokens(req.messages) + estimate_tools_tokens(req.tools)
            ctx_limit = cfg.tiers[TierName.WORKER_FAST].num_ctx or 32768
            ctx = extract_probe_context(req, obs, prompt_tokens_est=est, ctx_limit=ctx_limit)
        return _finalize(evaluate_unified_rules(req, obs, ctx, cfg), cfg, thinking_override=thinking_override)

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
    is_manual_override: bool = False,
    gold_label: str | None = None,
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
        is_manual_override=is_manual_override,
        gold_label=gold_label,
    )
