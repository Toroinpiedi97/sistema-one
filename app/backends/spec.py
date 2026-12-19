from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.backends.sse_normalizer import strip_leading_think_blocks
from app.router.inspector import classify_message
from app.schemas import ComplexityClass, RouteDecision, RoutingSource, TurnKind

if TYPE_CHECKING:
    from app.config import ThinkingBudgetConfig, TierConfig

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CONFLICTING_REASONING_KEYS = (
    "reasoning_effort",
    "reasoning_budget_tokens",
    "thinking_budget_tokens",
    "reasoning_budget",
    "think",
    "chat_template_kwargs",
)


class ReasoningMode(StrEnum):
    NONE = "none"
    REASONING_BUDGET_TOKENS = "reasoning_budget_tokens"
    THINKING_BUDGET_TOKENS = "thinking_budget_tokens"
    REASONING_EFFORT = "reasoning_effort"
    CHAT_TEMPLATE_KWARGS = "chat_template_kwargs"
    OLLAMA_THINK = "ollama_think"


class ReasoningIntent(StrEnum):
    """Reticolo totale di precedenza: SIDECAR > MANUAL_DIRECTIVE > LIVE_FORCE_{OFF,ON} > ROUTER_POLICY."""

    SIDECAR = "sidecar"
    MANUAL_DIRECTIVE = "manual_directive"
    LIVE_FORCE_OFF = "live_force_off"
    LIVE_FORCE_ON = "live_force_on"
    ROUTER_POLICY = "router_policy"


class LaunchMode(StrEnum):
    SCRIPT = "script"
    PRESET_GGUF = "preset_gguf"


class ReasoningSpec(BaseModel):
    """Contratto dichiarativo per il controllo del thinking/reasoning del backend."""

    model_config = ConfigDict(frozen=True)

    mode: ReasoningMode = ReasoningMode.NONE
    fixed_effort: str | None = None
    levels: dict[str, int | str | bool | None] = Field(default_factory=dict)
    sidecar: dict[str, Any] = Field(default_factory=dict)
    unlimited_value: int | str | bool | None = None
    disabled_value: int | str | bool | None = None
    implicit_open_think: bool = False

    @field_validator("levels", mode="before")
    @classmethod
    def _normalize_levels(cls, raw: Any) -> dict[str, int | str | bool | None]:
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise ValueError("reasoning.levels deve essere un dizionario.")
        normalized: dict[str, int | str | bool | None] = {}
        for key, val in raw.items():
            clean = str(key).strip().lower()
            if clean == "think_short":
                clean = ComplexityClass.WORKER_THINK.value
            normalized[clean] = val
        return normalized


class BackendSpec(BaseModel):
    """Contratto immutabile caricato da backends/<nome>/profile.yaml."""

    model_config = ConfigDict(frozen=True)

    name: str
    display_name: str = ""
    description: str = ""
    launch_mode: LaunchMode = LaunchMode.SCRIPT
    binary_name: str
    extra_process_names: tuple[str, ...] = ()
    binary_env_var: str | None = None
    fallback_runner_env_var: str | None = None
    model_env_var: str | None = None
    config_env_var: str | None = None
    api_key_env_var: str = "LLAMA_API_KEY"
    base_url: str = "http://127.0.0.1:8081/v1"
    health_url: str = "http://127.0.0.1:8081/v1/models"
    fallback_health_url: str | None = "http://127.0.0.1:8081/health"
    model_id: str = "qwen4-35b-a3b"
    model_extensions: tuple[str, ...] = ()
    num_ctx: int = Field(default=32768, ge=512)
    min_free_ram_gb: float = Field(default=16.0, ge=0.0)
    min_free_vram_gb: float = Field(default=8.5, ge=0.0)
    startup_timeout_s: int = Field(default=180, ge=5)
    connect_timeout_s: float = Field(default=5.0, gt=0.0)
    read_timeout_s: float = Field(default=300.0, gt=0.0)
    stop_command: tuple[str, ...] = ()
    stop_timeout_s: float = Field(default=15.0, gt=0.0)
    reasoning: ReasoningSpec = Field(default_factory=ReasoningSpec)
    strip_extra_params: tuple[str, ...] = ()
    extra_payload_params: dict[str, Any] = Field(default_factory=dict)
    sidecar_extra_params: dict[str, Any] = Field(default_factory=dict)
    strip_history_think_blocks: bool = True
    forward_session_header: bool = True
    is_local: bool = True
    profile_dir: Path | None = Field(default=None, exclude=True)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        clean = value.strip().lower()
        if not _SLUG_RE.match(clean):
            raise ValueError(f"Nome backend non valido: '{value}' (atteso ^[a-z0-9][a-z0-9_-]{{0,31}}$)")
        return clean

    @field_validator("binary_name")
    @classmethod
    def _validate_binary_name(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("binary_name non può essere vuoto.")
        return clean

    @model_validator(mode="after")
    def _validate_urls_and_defaults(self) -> BackendSpec:
        if self.is_local:
            host = (urlparse(self.base_url).hostname or "").lower()
            if host not in _LOOPBACK_HOSTS:
                raise ValueError(
                    f"Backend locale '{self.name}' deve puntare a loopback (trovato host='{host}' in {self.base_url})."
                )
        return self

    @property
    def label(self) -> str:
        return self.display_name or self.name

    @property
    def all_process_names(self) -> tuple[str, ...]:
        seen: list[str] = []
        for raw in (self.binary_name, *self.extra_process_names):
            clean = raw.strip()
            if clean and clean not in seen:
                seen.append(clean)
        return tuple(seen)

    @property
    def host(self) -> str:
        return (urlparse(self.base_url).hostname or "127.0.0.1").lower()

    @property
    def port(self) -> int:
        parsed = urlparse(self.base_url)
        if parsed.port is not None:
            return int(parsed.port)
        return 443 if parsed.scheme == "https" else 80


def spec_from_tier_config(
    tier_cfg: TierConfig,
    thinking_budget: ThinkingBudgetConfig | None = None,
) -> BackendSpec:
    """Costruisce un BackendSpec effimero da TierConfig per configurazioni programmatiche/dual-tier."""
    from app.config import BackendKind

    base = tier_cfg.base_url.removesuffix("/v1").rstrip("/")
    mode = _resolve_legacy_reasoning_mode(tier_cfg.backend, tier_cfg.thinking_param_mode, thinking_budget)
    levels = _resolve_legacy_levels(mode, thinking_budget)
    sidecar: dict[str, Any] = {"thinking_budget_tokens": 0} if mode == ReasoningMode.THINKING_BUDGET_TOKENS else {}
    sidecar_extra: dict[str, Any] = (
        {"cache_prompt": False} if tier_cfg.backend == BackendKind.LLAMA_CPP else {}
    )
    return BackendSpec(
        name=tier_cfg.backend.value,
        display_name=tier_cfg.backend.value,
        launch_mode=LaunchMode.PRESET_GGUF if tier_cfg.backend == BackendKind.LLAMA_CPP else LaunchMode.SCRIPT,
        binary_name="llama-server" if tier_cfg.backend == BackendKind.LLAMA_CPP else tier_cfg.backend.value,
        base_url=tier_cfg.base_url,
        health_url=f"{base}/health" if tier_cfg.backend == BackendKind.LLAMA_CPP else f"{base}/v1/models",
        fallback_health_url=f"{base}/v1/models" if tier_cfg.backend == BackendKind.LLAMA_CPP else f"{base}/health",
        model_id=tier_cfg.effective_model,
        num_ctx=tier_cfg.num_ctx or 32768,
        read_timeout_s=tier_cfg.timeout_s,
        is_local=tier_cfg.is_local,
        reasoning=ReasoningSpec(
            mode=mode,
            levels=levels,
            sidecar=sidecar,
            unlimited_value=-1 if mode == ReasoningMode.THINKING_BUDGET_TOKENS else "high",
            disabled_value=0 if mode == ReasoningMode.THINKING_BUDGET_TOKENS else "none",
        ),
        sidecar_extra_params=sidecar_extra,
        strip_history_think_blocks=False,
        forward_session_header=False,
    )


def _resolve_legacy_reasoning_mode(
    backend: Any,
    thinking_mode: Any,
    thinking_budget: ThinkingBudgetConfig | None,
) -> ReasoningMode:
    from app.config import BackendKind, ThinkingParamMode

    if thinking_mode == ThinkingParamMode.OLLAMA_THINK:
        return ReasoningMode.OLLAMA_THINK
    if thinking_mode == ThinkingParamMode.REASONING_EFFORT:
        return ReasoningMode.REASONING_EFFORT
    if thinking_mode == ThinkingParamMode.LLAMA_CHAT_TEMPLATE_KWARGS:
        return ReasoningMode.CHAT_TEMPLATE_KWARGS
    if backend == BackendKind.LLAMA_CPP and thinking_budget is not None and thinking_budget.enabled:
        return ReasoningMode.THINKING_BUDGET_TOKENS
    return ReasoningMode.NONE


def _resolve_legacy_levels(
    mode: ReasoningMode,
    thinking_budget: ThinkingBudgetConfig | None,
) -> dict[str, int | str | bool | None]:
    if mode == ReasoningMode.THINKING_BUDGET_TOKENS and thinking_budget is not None:
        return {
            ComplexityClass.TRIVIAL.value: thinking_budget.trivial_tokens,
            ComplexityClass.STANDARD.value: thinking_budget.standard_tokens,
            ComplexityClass.WORKER_THINK.value: thinking_budget.standard_tokens,
            ComplexityClass.DEEP.value: thinking_budget.deep_tokens,
        }
    if mode == ReasoningMode.REASONING_EFFORT:
        return {
            ComplexityClass.TRIVIAL.value: "none",
            ComplexityClass.STANDARD.value: "none",
            ComplexityClass.WORKER_THINK.value: "low",
            ComplexityClass.DEEP.value: "high",
        }
    return {}


@dataclass(frozen=True)
class EffectiveReasoning:
    """Fonte unica immutabile per payload upstream, filtro <think>, header diagnostici e telemetria."""

    intent: ReasoningIntent
    mode: ReasoningMode
    thinking_enabled: bool
    strip_stray_think: bool
    clear_conflicting_keys: bool
    payload_pairs: tuple[tuple[str, Any], ...]
    telemetry_budget: int | None
    header_budget: str
    injected_ctk: bool = False

    @property
    def payload_patch(self) -> dict[str, Any]:
        return dict(self.payload_pairs)


def _as_int_budget(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _classify_reasoning_intent(source: RoutingSource, thinking_override: str) -> ReasoningIntent:
    if source == RoutingSource.SIDECAR_BYPASS:
        return ReasoningIntent.SIDECAR
    if source == RoutingSource.MANUAL_OVERRIDE:
        return ReasoningIntent.MANUAL_DIRECTIVE
    norm = thinking_override.strip().lower()
    if norm == "off":
        return ReasoningIntent.LIVE_FORCE_OFF
    if norm == "on":
        return ReasoningIntent.LIVE_FORCE_ON
    return ReasoningIntent.ROUTER_POLICY


def _disabled_value_for(r_spec: ReasoningSpec) -> int | str | bool | None:
    if r_spec.disabled_value is not None:
        return r_spec.disabled_value
    if ComplexityClass.TRIVIAL.value in r_spec.levels:
        return r_spec.levels[ComplexityClass.TRIVIAL.value]
    if r_spec.mode == ReasoningMode.THINKING_BUDGET_TOKENS:
        return 0
    if r_spec.mode == ReasoningMode.REASONING_EFFORT:
        return "none"
    return None


def _unlimited_value_for(r_spec: ReasoningSpec) -> int | str | bool | None:
    if r_spec.unlimited_value is not None:
        return r_spec.unlimited_value
    if ComplexityClass.DEEP.value in r_spec.levels:
        return r_spec.levels[ComplexityClass.DEEP.value]
    if r_spec.mode == ReasoningMode.REASONING_BUDGET_TOKENS:
        return 0
    if r_spec.mode == ReasoningMode.THINKING_BUDGET_TOKENS:
        return -1
    if r_spec.mode == ReasoningMode.REASONING_EFFORT:
        return "high"
    return None


def _select_level_value(
    decision: RouteDecision,
    r_spec: ReasoningSpec,
    intent: ReasoningIntent,
) -> int | str | bool | None:
    if intent == ReasoningIntent.LIVE_FORCE_OFF:
        return _disabled_value_for(r_spec)
    if intent == ReasoningIntent.LIVE_FORCE_ON:
        return _unlimited_value_for(r_spec)
    if r_spec.mode == ReasoningMode.THINKING_BUDGET_TOKENS and decision.thinking_budget_tokens is not None:
        return decision.thinking_budget_tokens
    key = decision.complexity.value
    if key in r_spec.levels:
        return r_spec.levels[key]
    if not decision.thinking_enabled:
        dis = _disabled_value_for(r_spec)
        if dis is not None:
            return dis
    return r_spec.levels.get(ComplexityClass.STANDARD.value)


def _resolve_sidecar_reasoning(spec: BackendSpec, *, strip_when_disabled: bool) -> EffectiveReasoning:
    r_spec = spec.reasoning
    merged = {**r_spec.sidecar, **spec.sidecar_extra_params}
    raw_budget = r_spec.sidecar.get("reasoning_budget_tokens")
    if raw_budget is None:
        raw_budget = r_spec.sidecar.get("thinking_budget_tokens")
    tel_budget = _as_int_budget(raw_budget)
    if tel_budget is not None:
        hdr = str(tel_budget)
    elif "reasoning_effort" in r_spec.sidecar:
        hdr = str(r_spec.sidecar["reasoning_effort"])
    else:
        hdr = "0" if decision_zero_like(r_spec.mode) else "off"
    return EffectiveReasoning(
        intent=ReasoningIntent.SIDECAR,
        mode=r_spec.mode,
        thinking_enabled=False,
        strip_stray_think=bool(strip_when_disabled),
        clear_conflicting_keys=True,
        payload_pairs=tuple(merged.items()),
        telemetry_budget=tel_budget,
        header_budget=hdr,
        injected_ctk=False,
    )


def decision_zero_like(mode: ReasoningMode) -> bool:
    return mode in (ReasoningMode.THINKING_BUDGET_TOKENS, ReasoningMode.REASONING_BUDGET_TOKENS)


def _resolve_boolean_intent(decision: RouteDecision, intent: ReasoningIntent) -> bool:
    if intent == ReasoningIntent.LIVE_FORCE_ON:
        return True
    if intent == ReasoningIntent.LIVE_FORCE_OFF:
        return False
    return bool(decision.thinking_enabled)


def _build_level_patch(r_spec: ReasoningSpec, val: int | str | bool | None) -> tuple[tuple[str, Any], ...]:
    patch: dict[str, Any] = {}
    if r_spec.mode in (ReasoningMode.REASONING_BUDGET_TOKENS, ReasoningMode.THINKING_BUDGET_TOKENS):
        if r_spec.fixed_effort:
            patch["reasoning_effort"] = r_spec.fixed_effort
        key = "thinking_budget_tokens" if r_spec.mode == ReasoningMode.THINKING_BUDGET_TOKENS else "reasoning_budget_tokens"
        if val is not None:
            patch[key] = val
    elif val is not None:
        patch["reasoning_effort"] = val
    return tuple(patch.items())


def _resolve_level_mode_reasoning(
    decision: RouteDecision,
    r_spec: ReasoningSpec,
    intent: ReasoningIntent,
    *,
    strip_when_disabled: bool,
) -> EffectiveReasoning:
    val = _select_level_value(decision, r_spec, intent)
    dis = _disabled_value_for(r_spec)
    if intent == ReasoningIntent.LIVE_FORCE_OFF:
        enabled = False
    elif intent == ReasoningIntent.LIVE_FORCE_ON:
        enabled = True
    elif val is not None and dis is not None:
        enabled = val != dis
    else:
        enabled = bool(decision.thinking_enabled)
    return EffectiveReasoning(
        intent=intent,
        mode=r_spec.mode,
        thinking_enabled=enabled,
        strip_stray_think=(not enabled) and bool(strip_when_disabled),
        clear_conflicting_keys=True,
        payload_pairs=_build_level_patch(r_spec, val),
        telemetry_budget=_as_int_budget(val),
        header_budget=str(val) if val is not None else "default",
    )


def _resolve_boolean_mode_reasoning(
    decision: RouteDecision,
    r_spec: ReasoningSpec,
    intent: ReasoningIntent,
    *,
    ctk_supported: bool,
    strip_when_disabled: bool,
) -> EffectiveReasoning:
    enabled = _resolve_boolean_intent(decision, intent)
    strip_stray = (not enabled) and bool(strip_when_disabled)
    if r_spec.mode == ReasoningMode.OLLAMA_THINK:
        return EffectiveReasoning(
            intent=intent, mode=r_spec.mode, thinking_enabled=enabled, strip_stray_think=strip_stray,
            clear_conflicting_keys=True, payload_pairs=(("think", enabled),),
            telemetry_budget=None, header_budget="on" if enabled else "off",
        )
    if r_spec.mode == ReasoningMode.CHAT_TEMPLATE_KWARGS:
        pairs = (("chat_template_kwargs", {"enable_thinking": enabled}),) if ctk_supported else ()
        return EffectiveReasoning(
            intent=intent, mode=r_spec.mode, thinking_enabled=enabled, strip_stray_think=strip_stray,
            clear_conflicting_keys=ctk_supported, payload_pairs=pairs,
            telemetry_budget=None, header_budget="on" if enabled else "off", injected_ctk=bool(ctk_supported),
        )
    hdr = str(decision.thinking_budget_tokens) if decision.thinking_budget_tokens is not None else "default"
    return EffectiveReasoning(
        intent=intent, mode=ReasoningMode.NONE, thinking_enabled=enabled, strip_stray_think=strip_stray,
        clear_conflicting_keys=False, payload_pairs=(),
        telemetry_budget=decision.thinking_budget_tokens, header_budget=hdr,
    )


def resolve_effective_reasoning(
    decision: RouteDecision,
    spec: BackendSpec,
    *,
    thinking_override: str = "auto",
    chat_template_kwargs_supported: bool = True,
    strip_when_disabled: bool = True,
) -> EffectiveReasoning:
    """Risolve in modo puro e deterministico l'algebra di precedenza e il dialetto reasoning del backend."""
    intent = _classify_reasoning_intent(decision.source, thinking_override)
    if intent == ReasoningIntent.SIDECAR:
        return _resolve_sidecar_reasoning(spec, strip_when_disabled=strip_when_disabled)
    r_spec = spec.reasoning
    if r_spec.mode in (
        ReasoningMode.REASONING_BUDGET_TOKENS,
        ReasoningMode.THINKING_BUDGET_TOKENS,
        ReasoningMode.REASONING_EFFORT,
    ):
        return _resolve_level_mode_reasoning(decision, r_spec, intent, strip_when_disabled=strip_when_disabled)
    return _resolve_boolean_mode_reasoning(
        decision,
        r_spec,
        intent,
        ctk_supported=chat_template_kwargs_supported,
        strip_when_disabled=strip_when_disabled,
    )


def apply_effective_reasoning(
    payload: dict[str, Any],
    eff: EffectiveReasoning,
    spec: BackendSpec,
) -> bool:
    """Applica EffectiveReasoning al payload in modo idempotente; restituisce True se ha iniettato chat_template_kwargs."""
    existing_ctk = dict(payload.get("chat_template_kwargs") or {}) if eff.injected_ctk else {}
    if eff.clear_conflicting_keys:
        for key in _CONFLICTING_REASONING_KEYS:
            payload.pop(key, None)
    if eff.intent != ReasoningIntent.SIDECAR:
        for k, v in spec.extra_payload_params.items():
            payload.setdefault(k, v)
    patch = eff.payload_patch
    if eff.injected_ctk and "chat_template_kwargs" in patch:
        patch["chat_template_kwargs"] = {**existing_ctk, **patch["chat_template_kwargs"]}
    payload.update(patch)
    return eff.injected_ctk


def apply_backend_reasoning(
    payload: dict[str, Any],
    decision: RouteDecision,
    spec: BackendSpec,
    *,
    chat_template_kwargs_supported: bool = True,
    thinking_override: str = "auto",
) -> bool:
    """Applica il contratto reasoning/budget del BackendSpec; restituisce True se ha iniettato chat_template_kwargs."""
    eff = resolve_effective_reasoning(
        decision,
        spec,
        thinking_override=thinking_override,
        chat_template_kwargs_supported=chat_template_kwargs_supported,
    )
    return apply_effective_reasoning(payload, eff, spec)


def strip_unsupported_params(payload: dict[str, Any], spec: BackendSpec) -> None:
    """Rimuove le chiavi non supportate dal backend per evitare HTTP 400."""
    for key in spec.strip_extra_params:
        payload.pop(key, None)


def _strip_history_think_text(text: str, *, implicit_open_think: bool = False) -> str:
    return strip_leading_think_blocks(
        text,
        preserve_horizontal_indent=True,
        implicit_open_think=implicit_open_think,
    )


def _clean_content_parts(parts: list[Any], *, implicit_open_think: bool) -> tuple[list[Any], bool]:
    changed = False
    new_parts: list[Any] = []
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
            cleaned_part = _strip_history_think_text(part["text"], implicit_open_think=implicit_open_think)
            if cleaned_part != part["text"]:
                changed = True
                new_parts.append({**part, "text": cleaned_part})
                continue
        new_parts.append(part)
    return new_parts, changed


def _clean_assistant_message(msg: dict[str, Any], *, implicit_open_think: bool = False) -> dict[str, Any]:
    has_reasoning_key = ("reasoning_content" in msg) or ("reasoning" in msg)
    content = msg.get("content")
    if isinstance(content, str):
        cleaned_str = _strip_history_think_text(content, implicit_open_think=implicit_open_think)
        if not has_reasoning_key and cleaned_str == content:
            return msg
        out = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
        out["content"] = cleaned_str
        return out
    if isinstance(content, list):
        new_parts, changed = _clean_content_parts(content, implicit_open_think=implicit_open_think)
        if not has_reasoning_key and not changed:
            return msg
        out = {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}
        out["content"] = new_parts
        return out
    if not has_reasoning_key:
        return msg
    return {k: v for k, v in msg.items() if k not in ("reasoning_content", "reasoning")}


def sanitize_history_thinking(
    messages: list[dict[str, Any]],
    *,
    implicit_open_think: bool = False,
) -> list[dict[str, Any]]:
    """
    Ripulisce blocchi <think> e reasoning_content SOLO dai turni assistant precedenti
    all'ultimo messaggio umano (preservando i loop tool_calls del turno corrente) senza mutare in-place.
    """
    last_human_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if classify_message(messages[idx]) == TurnKind.HUMAN_USER:
            last_human_idx = idx
            break
    if last_human_idx <= 0:
        return list(messages)

    return [
        _clean_assistant_message(msg, implicit_open_think=implicit_open_think)
        if (idx < last_human_idx and msg.get("role") == "assistant")
        else msg
        for idx, msg in enumerate(messages)
    ]
