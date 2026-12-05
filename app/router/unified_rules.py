from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any

from app.config import RouterConfig, ThinkingBudgetConfig, UnifiedRulesConfig
from app.router.inspector import classify_message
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

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
_ROUTING_DIRECTIVE_RE = re.compile(
    r"(?i)(?:^|(?<=\s))@(?:deep|architect|moe|sys2|std|low|worker|sys1|trivial|fast)\b[ \t]*"
)
_FILE_REF_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[\w.\-]+/)*[\w.\-]+\."
    r"(?:py|ts|tsx|js|jsx|mjs|cjs|yaml|yml|json|toml|md|rs|go|sh|ps1|sql|css|html|c|cpp|h|hpp)\b"
)
_STACKTRACE_RE = re.compile(
    r"(?i)(Traceback \(most recent call last\)|^\s*File \".+\", line \d+|^\s*at\s+\S+\s+\(.+:\d+:\d+\)|"
    r"\b(?:deadlock|race condition|segmentation fault|memory leak|panic:|AssertionError|RecursionError)\b)",
    re.MULTILINE,
)
_STRUCTURAL_ERR_RE = re.compile(
    r"(?i)\b(deadlock|race condition|circular|memory leak|oom|out of memory|hydration|"
    r"segmentation fault|panic:|corrupt|timeout|connection refused|migration|schema)\b"
)
_DEEP_INTENT_RE = re.compile(
    r"(?i)\b(architettur|architecture|refactor|multi-file|concurrency|deadlock|"
    r"race condition|memory leak|security audit|threat model|migrazion|migration|"
    r"root.?cause|bottleneck|design pattern|ridisegna|ristruttura|redesign)\b"
)
_TRIVIAL_INTENT_RE = re.compile(
    r"(?i)^(cosa fa|spiega|spiegami|explain|che cos'[eè]|what is|come si|how do i|"
    r"rinomina|rename|fix typo|typo|aggiungi commento|add docstring|formatta|lint|"
    r"ok|grazie|thanks|si|sì|procedi|conferma|syntax check|controlla sintassi)\b"
)
_HEAVY_ACTION_RE = re.compile(
    r"(?i)\b(refactor|ridisegna|ristruttura|redesign|architettur|architecture|"
    r"deadlock|race condition|memory leak|security audit|migrazion)\b"
)


@dataclass(frozen=True)
class ProbeContext:
    """Feature strutturate calcolate sul turno per regole Fase 1 e header probe Laya."""

    turns: int
    ctx_pct: int
    tool_count: int
    err_streak: int
    files: int
    code_blocks: int
    last_effort: str
    has_stacktrace: bool
    prompt_chars: int
    prompt_files: int = 0
    prompt_code_blocks: int = 0


def strip_fenced_code(text: str) -> str:
    """Rimuove blocchi di codice recintati (```...```) prima di cercare direttive o intenti."""
    return _FENCED_CODE_RE.sub(" ", text)


def strip_routing_directives(text: str) -> str:
    """Rimuove tag di override (@trivial/@std/@deep/...) fuori dai code block per evitare target leakage."""
    parts = re.split(r"(```.*?```)", text, flags=re.DOTALL)
    cleaned: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cleaned.append(part)
        else:
            cleaned.append(_ROUTING_DIRECTIVE_RE.sub("", part))
    return "".join(cleaned).strip()


def _count_unique_files(messages: list[dict[str, Any]]) -> int:
    found: set[str] = set()
    for msg in messages:
        text = extract_message_text(msg)
        if text:
            found.update(m.lower() for m in _FILE_REF_RE.findall(text))
    return len(found)


def _count_code_blocks(messages: list[dict[str, Any]]) -> int:
    fences = 0
    for msg in messages:
        text = extract_message_text(msg)
        if text:
            fences += text.count("```")
    return fences // 2


def extract_probe_context(
    req: ChatCompletionRequest,
    obs: TurnObservation | None,
    *,
    prompt_tokens_est: int,
    ctx_limit: int = 32768,
) -> ProbeContext:
    """Estrae feature deterministiche a costo ~0 ms dal payload e dallo stato sessione."""
    last_msg = req.messages[-1] if req.messages else {}
    last_raw = extract_message_text(last_msg).strip()
    last_text = strip_routing_directives(last_raw) if classify_message(last_msg) == TurnKind.HUMAN_USER else last_raw
    safe_ctx = max(1, ctx_limit)
    ctx_pct = min(100, max(0, int(round((prompt_tokens_est * 100.0) / safe_ctx))))
    err_streak = obs.err_streak if obs is not None else 0
    last_effort = obs.last_effort if obs is not None else "none"
    prompt_files = len({m.lower() for m in _FILE_REF_RE.findall(last_text)}) if last_text else 0
    prompt_code_blocks = last_text.count("```") // 2 if last_text else 0
    return ProbeContext(
        turns=len(req.messages),
        ctx_pct=ctx_pct,
        tool_count=len(req.tools or []),
        err_streak=err_streak,
        files=_count_unique_files(req.messages[-6:]),
        code_blocks=_count_code_blocks(req.messages[-3:]),
        last_effort=last_effort,
        has_stacktrace=bool(_STACKTRACE_RE.search(last_text)),
        prompt_chars=len(last_text),
        prompt_files=prompt_files,
        prompt_code_blocks=prompt_code_blocks,
    )


def format_probe_header(ctx: ProbeContext) -> str:
    """Genera la riga sintetica compatta (~15-20 token) preposta allo snippet di build_probe."""
    return (
        f"[turn={ctx.turns} ctx={ctx.ctx_pct}% tools={ctx.tool_count} "
        f"err_streak={ctx.err_streak} files={ctx.files} "
        f"code_blocks={ctx.code_blocks} last_effort={ctx.last_effort}]"
    )


def resolve_thinking_budget(
    complexity: ComplexityClass,
    cfg: ThinkingBudgetConfig,
) -> int | None:
    """Mappa la classe di complessità al valore cache-safe thinking_budget_tokens per llama-server."""
    if not cfg.enabled:
        return None
    if complexity == ComplexityClass.TRIVIAL:
        return cfg.trivial_tokens
    if complexity == ComplexityClass.DEEP:
        return cfg.deep_tokens
    return cfg.standard_tokens


def compute_likely_overrouted(
    complexity: ComplexityClass,
    had_tool_calls: bool,
    thinking_tokens: int | None,
    output_tokens: int | None,
    cfg: UnifiedRulesConfig,
) -> bool:
    """
    Marca likely_overrouted=True SOLO su turni conversazionali senza tool call
    eseguiti in DEEP con risposta visibile breve e alto consumo di thinking_tokens.
    """
    if had_tool_calls or complexity != ComplexityClass.DEEP:
        return False
    if thinking_tokens is None or output_tokens is None:
        return False
    return (
        thinking_tokens >= cfg.overrouted_min_thinking_tokens
        and output_tokens <= cfg.overrouted_max_output_tokens
    )


def _classify_tool_error(last_text: str, ctx: ProbeContext) -> tuple[ComplexityClass, str]:
    if ctx.err_streak >= 2 or _STRUCTURAL_ERR_RE.search(last_text):
        return ComplexityClass.DEEP, f"tool_err_structural(streak={ctx.err_streak})"
    if ctx.has_stacktrace and len(last_text) >= 600:
        return ComplexityClass.DEEP, "tool_err_long_stacktrace"
    return ComplexityClass.STANDARD, f"tool_err_local(streak={ctx.err_streak})"


def _classify_human_turn(
    last_text: str,
    ctx: ProbeContext,
    rules: UnifiedRulesConfig,
) -> tuple[ComplexityClass, str]:
    plain = strip_fenced_code(last_text).strip()
    # Valuta prima richieste brevi/teoriche pulite (es. "Cosa fa async in Python?") per evitare falsi DEEP
    is_short_clean = (
        ctx.prompt_chars <= rules.trivial_max_chars
        and ctx.prompt_files == 0
        and ctx.prompt_code_blocks == 0
        and ctx.err_streak == 0
        and not ctx.has_stacktrace
    )
    if is_short_clean and _TRIVIAL_INTENT_RE.search(plain) and not _HEAVY_ACTION_RE.search(plain):
        return ComplexityClass.TRIVIAL, "trivial_short_intent"

    if ctx.err_streak >= rules.deep_min_err_streak:
        return ComplexityClass.DEEP, f"err_streak={ctx.err_streak}"
    if ctx.has_stacktrace or _DEEP_INTENT_RE.search(plain):
        return ComplexityClass.DEEP, "deep_signal_or_stacktrace"
    if ctx.prompt_files >= rules.deep_min_files or ctx.prompt_code_blocks >= rules.deep_min_code_blocks:
        return ComplexityClass.DEEP, f"multi_context(files={ctx.prompt_files},code={ctx.prompt_code_blocks})"
    if ctx.prompt_chars >= rules.deep_min_chars:
        return ComplexityClass.DEEP, f"long_prompt(chars={ctx.prompt_chars})"
    return ComplexityClass.STANDARD, "standard_default"


def evaluate_unified_rules(
    req: ChatCompletionRequest,
    obs: TurnObservation | None,
    ctx: ProbeContext,
    cfg: RouterConfig,
) -> RouteDecision:
    """Baseline deterministica Fase 1 (0 ms): assegna TRIVIAL / STANDARD / DEEP in UNIFIED."""
    t0 = time.perf_counter()
    last_msg = req.messages[-1] if req.messages else {}
    last_kind = classify_message(last_msg)
    last_raw = extract_message_text(last_msg).strip()
    last_text = strip_routing_directives(last_raw) if last_kind == TurnKind.HUMAN_USER else last_raw

    if not cfg.unified_rules.enabled:
        complexity, detail = ComplexityClass.STANDARD, "unified_rules_disabled"
    elif last_kind == TurnKind.TOOL_OUTPUT and obs is not None and obs.latest_error_sig is not None:
        complexity, detail = _classify_tool_error(last_text, ctx)
    else:
        complexity, detail = _classify_human_turn(last_text, ctx, cfg.unified_rules)

    budget_tokens = resolve_thinking_budget(complexity, cfg.thinking_budget)
    locked_tools = obs.locked_tool_profile if obs is not None else None
    default_tools = ToolProfile.CORE if cfg.tool_trimming.enabled else ToolProfile.FULL
    return RouteDecision(
        decided_tier=TierName.WORKER_FAST,
        executed_tier=TierName.WORKER_FAST,
        mode=ExecutionMode.DIRECT,
        source=RoutingSource.UNIFIED_RULES,
        reason=f"UnifiedRules({complexity.value}): {detail}",
        router_latency_ms=(time.perf_counter() - t0) * 1000.0,
        complexity=complexity,
        tool_profile=locked_tools or default_tools,
        pruning_level=PruningLevel.MINIMAL,
        thinking_enabled=(budget_tokens != 0) if budget_tokens is not None else False,
        thinking_budget_tokens=budget_tokens,
        baseline_effort=complexity.value,
    )
