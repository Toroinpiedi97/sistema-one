from __future__ import annotations

import json
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TierName(StrEnum):
    WORKER_FAST = "worker_fast"
    ARCHITECT_MOE = "architect_moe"


class TurnKind(StrEnum):
    HUMAN_USER = "human_user"
    TOOL_OUTPUT = "tool_output"          # Sia role="tool" sia tool-result inviati come role="user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    SIDECAR_UTILITY = "sidecar_utility"  # Titoli, condense, riassunti dell'IDE


class RoutingSource(StrEnum):
    MANUAL_OVERRIDE = "manual_override"
    SIDECAR_BYPASS = "sidecar_bypass"
    SESSION_STICKY = "session_sticky"
    CIRCUIT_BREAKER_CONSULT = "circuit_breaker_consult"
    CIRCUIT_BREAKER_ESCALATE = "circuit_breaker_escalate"
    HEURISTIC_FASTPATH = "heuristic_fastpath"
    UNIFIED_RULES = "unified_rules"
    SYSTEM1_LOGPROB = "system1_logprob"
    SYSTEM1_LAYA = "system1_laya"
    SYSTEM1_FALLBACK_LOCAL = "system1_fallback_local"
    FALLBACK_SAFE = "fallback_safe"


class ExecutionMode(StrEnum):
    DIRECT = "direct"
    CONSULT_THEN_WORKER = "consult_then_worker"


class ComplexityClass(StrEnum):
    TRIVIAL = "trivial"
    STANDARD = "standard"
    WORKER_THINK = "worker_think"
    DEEP = "deep"


class ToolProfile(StrEnum):
    NONE = "none"
    CORE = "core"
    FULL = "full"


class PruningLevel(StrEnum):
    MINIMAL = "minimal"
    EPOCH_STANDARD = "epoch_standard"
    AGGRESSIVE = "aggressive"


class RouteDecision(BaseModel):
    decided_tier: TierName
    executed_tier: TierName
    mode: ExecutionMode = ExecutionMode.DIRECT
    source: RoutingSource
    p_architect: float | None = Field(default=None, ge=0.0, le=1.0)
    reason: str
    router_latency_ms: float
    shadow_active: bool = False
    complexity: ComplexityClass = ComplexityClass.STANDARD
    tool_profile: ToolProfile = ToolProfile.FULL
    pruning_level: PruningLevel = PruningLevel.EPOCH_STANDARD
    thinking_enabled: bool = False
    thinking_budget_tokens: int | None = None
    max_tokens_cap: int | None = None
    abstained: bool = False
    is_manual_override: bool = False
    gold_label: str | None = None
    system1_backend: str | None = None
    system1_latency_ms: float | None = None
    system1_scores: dict[str, Any] | None = None
    baseline_effort: str | None = None
    shadow_effort: str | None = None
    pruned_tokens: int = 0
    saved_tool_tokens: int = 0
    consult_latency_ms: float = 0.0
    vram_switched: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "sysrouter/auto"
    messages: list[dict[str, Any]]
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    max_tokens: int | None = None


_WHITESPACE_CTRL = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")


def sanitize_header_value(value: str, max_len: int = 120) -> str:
    """Garantisce un valore HTTP header RFC-safe: singola riga, ASCII stampabile."""
    cleaned = _WHITESPACE_CTRL.sub(" ", value).strip()
    ascii_only = "".join(ch for ch in cleaned if 32 <= ord(ch) <= 126)
    return ascii_only[:max_len]


def extract_message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts)
    return ""


def estimate_message_tokens(message: dict[str, Any]) -> int:
    """Stima conservativa dei token includendo content, tool_calls, name e metadata."""
    chars = len(extract_message_text(message))
    if "tool_calls" in message and message["tool_calls"]:
        chars += len(json.dumps(message["tool_calls"], ensure_ascii=False))
    if "function_call" in message and message["function_call"]:
        chars += len(json.dumps(message["function_call"], ensure_ascii=False))
    if message.get("name"):
        chars += len(str(message["name"])) + 8
    # ~3.6 char/token su codice + overhead strutturale del ruolo
    return max(4, int(chars / 3.6) + 6)


def estimate_conversation_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def estimate_tools_tokens(tools: list[dict[str, Any]] | None) -> int:
    """Stima i token occupati dagli schemi JSON dei tool nel prompt di sistema."""
    if not tools:
        return 0
    raw = json.dumps(tools, ensure_ascii=False)
    return max(10, int(len(raw) / 3.5))
