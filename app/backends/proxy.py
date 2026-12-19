from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, suppress
from typing import Any

import anyio
import httpx
import psutil
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.backends.disconnect_guard import (
    DisconnectChecker,
    iter_bytes_with_disconnect_guard,
    send_with_disconnect_guard,
)
from app.backends.spec import (
    BackendSpec,
    EffectiveReasoning,
    ReasoningMode,
    apply_effective_reasoning,
    resolve_effective_reasoning,
    sanitize_history_thinking,
    spec_from_tier_config,
    strip_unsupported_params,
)
from app.backends.sse_normalizer import (
    StreamMetricsAccumulator,
    ThinkSSEFilter,
    extract_completion_diagnostics,
    extract_llama_timings,
    extract_predicted_tokens,
    strip_think_from_json_body,
    strip_think_tags_text,
)
from app.config import RouterConfig, RoutingMode, TierConfig
from app.router.consult import ArchitectConsultant
from app.router.pruner import MonotonicContextPruner
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.router.unified_rules import compute_likely_overrouted
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RouteDecision,
    RoutingSource,
    TierName,
    sanitize_header_value,
)
from app.state.residency import ResidencyManager
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB
from app.system.optimizer import GpuSnapshot, ResourceOptimizer
from app.system.win_runtime import KeepAwake

logger = logging.getLogger("sysrouter.proxy")

# Alias compatibili per import esistenti nei test unitari
_ThinkSSEFilter = ThinkSSEFilter
_strip_think_tags_text = strip_think_tags_text
_send_with_disconnect_guard = send_with_disconnect_guard


class UpstreamStatusError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body


def diagnose_low_tps(
    gpu_snap: GpuSnapshot | None,
    ram_free_gib: float,
    cache_hit_ratio: float | None,
    on_battery: bool,
) -> list[str]:
    """Diagnostica le cause probabili quando decode tok/s scende sotto la soglia."""
    causes: list[str] = []
    reasons_lower = [r.lower() for r in (gpu_snap.throttle_reasons if gpu_snap else [])]
    if on_battery or any("power" in r or "hw_slowdown" in r for r in reasons_lower):
        causes.append("POWER_CAP_OR_BATTERY")
    if gpu_snap and gpu_snap.available and (gpu_snap.temp_c >= 85 or any("thermal" in r for r in reasons_lower)):
        causes.append("THERMAL_THROTTLING")
    if gpu_snap and gpu_snap.available and gpu_snap.vram_free_mb < 900:
        causes.append("VRAM_CONTENTION")
    if ram_free_gib < 3.2:
        causes.append("RAM_PAGING")
    if cache_hit_ratio is not None and cache_hit_ratio < 0.50:
        causes.append("PREFIX_CACHE_MISS")
    if not causes:
        causes.append("CPU_OR_MOE_BOTTLENECK")
    return causes


def _default_resource_probe() -> tuple[GpuSnapshot | None, float, bool]:
    gpu = ResourceOptimizer()._query_nvidia_smi()
    ram_free_gib = psutil.virtual_memory().available / (1024**3)
    on_battery = False
    try:
        batt = psutil.sensors_battery()
        on_battery = bool(batt is not None and batt.power_plugged is False)
    except Exception:
        on_battery = False
    return gpu, ram_free_gib, on_battery


def _log_truncation_warnings(
    request_id: str,
    engine_name: str,
    finish_reason: str | None,
    empty_on_length: bool,
    truncated_tool: bool,
) -> None:
    if empty_on_length:
        logger.warning(
            "REQ=%s | [%s] finish_reason=length con content visibile vuoto (budget esaurito in thinking!)",
            request_id[:8],
            engine_name,
        )
    if truncated_tool:
        logger.warning(
            "REQ=%s | [%s] tool_calls JSON troncato o malformato (finish_reason=%s)",
            request_id[:8],
            engine_name,
            finish_reason or "unknown",
        )


class InferenceProxy:
    def __init__(
        self,
        client: httpx.AsyncClient,
        residency: ResidencyManager,
        pruner: MonotonicContextPruner,
        consultant: ArchitectConsultant,
        telemetry: TelemetryDB,
        tool_trimmer: CacheSafeToolTrimmer | None = None,
        resource_probe: Callable[[], tuple[GpuSnapshot | None, float, bool]] | None = None,
        live_ring: LiveTelemetryRing | None = None,
        keep_awake: KeepAwake | None = None,
    ) -> None:
        self._client = client
        self._residency = residency
        self._pruner = pruner
        self._consultant = consultant
        self._telemetry = telemetry
        self._tool_trimmer = tool_trimmer or CacheSafeToolTrimmer()
        self._resource_probe = resource_probe or _default_resource_probe
        self._live_ring = live_ring
        self._keep_awake = keep_awake
        self._low_tps_streak: int = 0
        self._last_tps_diagnosis: list[str] = []
        self._chat_template_kwargs_supported: bool = True

    def _context_limit(self, spec: BackendSpec) -> int:
        if self._live_ring is not None:
            return int(self._live_ring.snapshot(limit=0).get("context_limit_tokens", spec.num_ctx))
        return int(spec.num_ctx)

    def _resolve_spec(self, tier: TierName, tier_cfg: TierConfig, cfg: RouterConfig, backend_spec: BackendSpec | None) -> BackendSpec:
        if backend_spec is not None and tier == TierName.WORKER_FAST:
            return backend_spec
        return spec_from_tier_config(tier_cfg, cfg.thinking_budget)

    async def _observe_tps(
        self,
        request_id: str,
        cfg: RouterConfig,
        prompt_n: int | None,
        cache_n: int | None,
        decode_tps: float | None,
        ttft_ms: float | None,
        *,
        predicted_n: int | None = None,
        is_sidecar: bool = False,
        spec: BackendSpec,
    ) -> float | None:
        cache_hit_ratio: float | None = None
        if prompt_n is not None and cache_n is not None and (prompt_n + cache_n) > 0:
            cache_hit_ratio = cache_n / (prompt_n + cache_n)

        if not is_sidecar and (prompt_n is not None or cache_n is not None or predicted_n is not None):
            ctx_used = int(prompt_n or 0) + int(cache_n or 0) + int(predicted_n or 0)
            ctx_limit = self._context_limit(spec)
            ctx_pct = (ctx_used / max(1, ctx_limit)) * 100.0
            if ctx_pct >= 80.0:
                logger.warning(
                    "REQ=%s | Contesto al %.1f%% (%d/%d tok): consigliata nuova chat IDE per evitare context-shift",
                    request_id[:8],
                    ctx_pct,
                    ctx_used,
                    ctx_limit,
                )

        if decode_tps is None:
            return cache_hit_ratio

        cache_str = f"{cache_hit_ratio * 100.0:.1f}%" if cache_hit_ratio is not None else "n/a"
        ttft_str = f"{ttft_ms:.0f}ms" if ttft_ms is not None else "n/a"
        logger.info(
            "REQ=%s | [%s] TPS=%.1f tok/s | cache=%s | TTFT=%s",
            request_id[:8],
            spec.name,
            decode_tps,
            cache_str,
            ttft_str,
        )
        if decode_tps < cfg.tps_alert_threshold:
            self._low_tps_streak += 1
            if self._low_tps_streak >= 2:
                gpu_snap, ram_free_gib, on_battery = await asyncio.to_thread(self._resource_probe)
                causes = diagnose_low_tps(gpu_snap, ram_free_gib, cache_hit_ratio, on_battery)
                self._last_tps_diagnosis = causes
                logger.warning(
                    "TPS Guard (%d turni < %.1f tok/s, ultimo=%.1f): cause=%s",
                    self._low_tps_streak,
                    cfg.tps_alert_threshold,
                    decode_tps,
                    ", ".join(causes),
                )
        else:
            self._low_tps_streak = 0
            self._last_tps_diagnosis = []
        return cache_hit_ratio

    def _build_headers(
        self,
        request_id: str,
        decision: RouteDecision,
        spec: BackendSpec,
        eff: EffectiveReasoning,
        model_name: str,
        fallback_used: bool,
        *,
        prompt_tokens_est: int = 0,
    ) -> dict[str, str]:
        ctx_limit = self._context_limit(spec)
        ctx_est_pct = round(min(999.9, (max(0, prompt_tokens_est) / max(1, ctx_limit)) * 100.0), 1)
        return {
            "X-SysRouter-Request-Id": sanitize_header_value(request_id, 64),
            "X-SysRouter-Engine": sanitize_header_value(spec.name, 40),
            "X-SysRouter-Decided-Tier": decision.decided_tier.value,
            "X-SysRouter-Executed-Tier": decision.executed_tier.value,
            "X-SysRouter-Mode": decision.mode.value,
            "X-SysRouter-Model": sanitize_header_value(model_name, 80),
            "X-SysRouter-Source": decision.source.value,
            "X-SysRouter-Shadow": str(decision.shadow_active).lower(),
            "X-SysRouter-Shadow-Effort": sanitize_header_value(decision.shadow_effort or "na", 32),
            "X-SysRouter-S1-Backend": sanitize_header_value(decision.system1_backend or "none", 32),
            "X-SysRouter-P-Arch": f"{decision.p_architect:.3f}" if decision.p_architect is not None else "na",
            "X-SysRouter-Complexity": decision.complexity.value,
            "X-SysRouter-Tool-Profile": decision.tool_profile.value,
            "X-SysRouter-Saved-Tool-Tokens": str(decision.saved_tool_tokens),
            "X-SysRouter-Pruning-Level": decision.pruning_level.value,
            "X-SysRouter-Thinking": str(eff.thinking_enabled).lower(),
            "X-SysRouter-Thinking-Budget": sanitize_header_value(eff.header_budget, 32),
            "X-SysRouter-Context-Est-Pct": f"{ctx_est_pct:.1f}",
            "X-SysRouter-Max-Tokens-Cap": str(decision.max_tokens_cap or "none"),
            "X-SysRouter-Abstained": str(decision.abstained).lower(),
            "X-SysRouter-Latency-Ms": f"{decision.router_latency_ms:.1f}",
            "X-SysRouter-Consult-Ms": f"{decision.consult_latency_ms:.1f}",
            "X-SysRouter-Pruned-Tokens": str(decision.pruned_tokens),
            "X-SysRouter-Vram-Switched": str(decision.vram_switched).lower(),
            "X-SysRouter-Fallback": str(fallback_used).lower(),
            "X-SysRouter-Reason": sanitize_header_value(decision.reason, 120),
        }

    def _compute_effective_reasoning(
        self,
        decision: RouteDecision,
        spec: BackendSpec,
        cfg: RouterConfig,
        thinking_override: str,
    ) -> EffectiveReasoning:
        return resolve_effective_reasoning(
            decision,
            spec,
            thinking_override=thinking_override,
            chat_template_kwargs_supported=self._chat_template_kwargs_supported,
            strip_when_disabled=bool(cfg.output_budget.strip_stray_think_when_disabled),
        )

    def _prepare_payload(
        self,
        req: ChatCompletionRequest,
        messages: list[dict[str, Any]],
        trimmed_tools: list[dict[str, Any]] | None,
        decision: RouteDecision,
        spec: BackendSpec,
        eff: EffectiveReasoning,
        model_name: str,
    ) -> tuple[dict[str, Any], bool]:
        """Costruisce il payload OpenAI secondo il contratto dichiarativo BackendSpec (zero if engine == ...)."""
        clean_messages = (
            sanitize_history_thinking(messages, implicit_open_think=spec.reasoning.implicit_open_think)
            if spec.strip_history_think_blocks
            else messages
        )
        payload = req.model_dump(exclude_none=True)
        payload["messages"] = clean_messages
        payload["model"] = model_name

        if trimmed_tools is None:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
        else:
            payload["tools"] = trimmed_tools

        if decision.max_tokens_cap is not None:
            existing = payload.get("max_tokens")
            if isinstance(existing, int) and existing > 0:
                payload["max_tokens"] = min(existing, decision.max_tokens_cap)
            else:
                payload["max_tokens"] = decision.max_tokens_cap

        injected_ctk = apply_effective_reasoning(payload, eff, spec)
        strip_unsupported_params(payload, spec)
        return payload, injected_ctk

    async def execute(
        self,
        request_id: str,
        session_key: str,
        req: ChatCompletionRequest,
        decision: RouteDecision,
        cfg: RouterConfig,
        prompt_tokens_est: int,
        had_input_error: bool,
        probe_snippet: str | None = None,
        on_consult_outcome: Callable[[bool], None] | None = None,
        *,
        backend_spec: BackendSpec | None = None,
        is_disconnected: DisconnectChecker | None = None,
    ) -> StreamingResponse | JSONResponse:
        messages, pruned_tokens = self._pruner.apply(
            session_key,
            req.messages,
            cfg.pruning,
            level=decision.pruning_level,
        )
        decision.pruned_tokens = pruned_tokens

        trimmed_tools, saved_tool_tokens = self._tool_trimmer.apply(
            req.tools,
            decision.tool_profile,
            cfg.tool_trimming,
        )
        decision.saved_tool_tokens = saved_tool_tokens

        if (
            cfg.routing_mode == RoutingMode.DUAL_TIER
            and decision.mode == ExecutionMode.CONSULT_THEN_WORKER
            and not decision.shadow_active
            and TierName.ARCHITECT_MOE in cfg.tiers
        ):
            async with self._residency.acquire_tier(TierName.ARCHITECT_MOE, cfg, is_consult=True) as sw:
                decision.vram_switched = decision.vram_switched or sw
                advice, consult_ms = await self._consultant.consult(
                    messages,
                    cfg.tiers[TierName.ARCHITECT_MOE],
                    cfg.consult,
                )
                decision.consult_latency_ms = consult_ms
            if on_consult_outcome is not None:
                on_consult_outcome(bool(advice))
            if advice:
                messages = self._consultant.inject_advice_into_last_turn(messages, advice)

        target_tier = (
            TierName.WORKER_FAST
            if (cfg.routing_mode == RoutingMode.UNIFIED or decision.executed_tier not in cfg.tiers)
            else decision.executed_tier
        )
        decision.executed_tier = target_tier
        target_cfg = cfg.tiers.get(target_tier) or cfg.tiers[TierName.WORKER_FAST]
        target_spec = self._resolve_spec(target_tier, target_cfg, cfg, backend_spec)
        thinking_override = self._live_ring.get_thinking_override() if self._live_ring is not None else "auto"
        target_eff = self._compute_effective_reasoning(decision, target_spec, cfg, thinking_override)
        decision.thinking_enabled = target_eff.thinking_enabled
        if target_eff.mode != ReasoningMode.NONE or target_eff.telemetry_budget is not None:
            decision.thinking_budget_tokens = target_eff.telemetry_budget

        await self._telemetry.record_start(
            request_id=request_id,
            session_key=session_key,
            decision=decision,
            prompt_tokens_est=prompt_tokens_est,
            had_input_error=had_input_error,
            probe_snippet=probe_snippet,
            engine=target_spec.name,
            model=target_cfg.effective_model,
        )

        t_exec_start = time.perf_counter()
        try:
            return await self._dispatch_with_residency(
                request_id,
                session_key,
                req,
                messages,
                trimmed_tools,
                target_tier,
                decision,
                cfg,
                fallback_used=False,
                prompt_tokens_est=prompt_tokens_est,
                backend_spec=backend_spec,
                is_disconnected=is_disconnected,
                thinking_override=thinking_override,
                precomputed_eff=target_eff,
            )
        except (httpx.ConnectError, httpx.TimeoutException, httpx.RemoteProtocolError, UpstreamStatusError) as exc:
            is_retryable_status = not isinstance(exc, UpstreamStatusError) or exc.status_code >= 500
            if (
                cfg.routing_mode == RoutingMode.DUAL_TIER
                and is_retryable_status
                and target_tier == TierName.ARCHITECT_MOE
                and TierName.WORKER_FAST in cfg.tiers
            ):
                logger.warning("Fallback su worker_fast da architect_moe (%s)", exc)
                decision.executed_tier = TierName.WORKER_FAST
                decision.reason = f"Fallback({type(exc).__name__}): {decision.reason}"
                return await self._dispatch_with_residency(
                    request_id,
                    session_key,
                    req,
                    messages,
                    trimmed_tools,
                    TierName.WORKER_FAST,
                    decision,
                    cfg,
                    fallback_used=True,
                    prompt_tokens_est=prompt_tokens_est,
                    backend_spec=backend_spec,
                    is_disconnected=is_disconnected,
                    thinking_override=thinking_override,
                )
            await self._telemetry.record_finish(
                request_id,
                "upstream_error",
                None,
                (time.perf_counter() - t_exec_start) * 1000,
                False,
                target_tier.value,
                engine=target_spec.name,
                model=target_cfg.effective_model,
            )
            raise

    async def _send_with_ctk_fallback(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout,
        *,
        stream: bool,
        injected_ctk: bool,
        is_disconnected: DisconnectChecker | None,
    ) -> httpx.Response:
        req = self._client.build_request("POST", url, json=payload, headers=headers, timeout=timeout)
        resp = await _send_with_disconnect_guard(self._client, req, stream=stream, is_disconnected=is_disconnected)
        if resp.status_code in (400, 422) and injected_ctk:
            err_status = resp.status_code
            await resp.aread()
            await resp.aclose()
            logger.warning(
                "Upstream ha rifiutato chat_template_kwargs (HTTP %d): disattivo il parametro per compatibilità (#33743)",
                err_status,
            )
            self._chat_template_kwargs_supported = False
            payload.pop("chat_template_kwargs", None)
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError("Client disconnesso prima del retry fallback #33743")
            retry_req = self._client.build_request("POST", url, json=payload, headers=headers, timeout=timeout)
            resp = await _send_with_disconnect_guard(
                self._client, retry_req, stream=stream, is_disconnected=is_disconnected
            )
        return resp

    def _build_upstream_headers(
        self,
        tier_cfg: TierConfig,
        spec: BackendSpec,
        session_key: str,
    ) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {tier_cfg.api_key}",
            "Content-Type": "application/json",
            **tier_cfg.extra_headers,
        }
        if spec.forward_session_header and session_key:
            headers.setdefault("X-Session-Id", sanitize_header_value(session_key, 64))
        return headers

    async def _dispatch_with_residency(
        self,
        request_id: str,
        session_key: str,
        req: ChatCompletionRequest,
        messages: list[dict[str, Any]],
        trimmed_tools: list[dict[str, Any]] | None,
        tier: TierName,
        decision: RouteDecision,
        cfg: RouterConfig,
        fallback_used: bool,
        *,
        prompt_tokens_est: int = 0,
        backend_spec: BackendSpec | None = None,
        is_disconnected: DisconnectChecker | None = None,
        thinking_override: str = "auto",
        precomputed_eff: EffectiveReasoning | None = None,
    ) -> StreamingResponse | JSONResponse:
        tier_cfg = cfg.tiers.get(tier) or cfg.tiers[TierName.WORKER_FAST]
        spec = self._resolve_spec(tier, tier_cfg, cfg, backend_spec)
        eff = precomputed_eff or self._compute_effective_reasoning(decision, spec, cfg, thinking_override)
        decision.thinking_enabled = eff.thinking_enabled
        model_name = tier_cfg.effective_model
        payload, injected_ctk = self._prepare_payload(req, messages, trimmed_tools, decision, spec, eff, model_name)
        strip_stray_think = eff.strip_stray_think

        url = f"{tier_cfg.base_url.rstrip('/')}/chat/completions"
        headers = self._build_upstream_headers(tier_cfg, spec, session_key)
        timeout = httpx.Timeout(connect=spec.connect_timeout_s, read=spec.read_timeout_s, write=30.0, pool=10.0)
        t_start = time.perf_counter()

        stack = AsyncExitStack()
        is_sidecar = decision.source == RoutingSource.SIDECAR_BYPASS
        if self._keep_awake is not None:
            self._keep_awake.acquire()
        if self._live_ring is not None:
            self._live_ring.request_started()

        released_lifecycle = False

        def _release_lifecycle(
            outcome_val: str,
            decode_tps_val: float | None = None,
            ttft_val: float | None = None,
            cache_hit_val: float | None = None,
            prompt_n_val: int | None = None,
            cache_n_val: int | None = None,
            predicted_n_val: int | None = None,
            finish_reason_val: str | None = None,
        ) -> None:
            nonlocal released_lifecycle
            if released_lifecycle:
                return
            released_lifecycle = True
            if self._live_ring is not None:
                self._live_ring.request_finished(
                    request_id=request_id,
                    outcome=outcome_val,
                    tier=tier.value,
                    decode_tps=decode_tps_val,
                    ttft_ms=ttft_val,
                    cache_hit_ratio=cache_hit_val,
                    prompt_tokens=prompt_n_val,
                    cache_tokens=cache_n_val,
                    predicted_tokens=predicted_n_val,
                    is_sidecar=is_sidecar,
                    thinking_enabled=eff.thinking_enabled,
                    complexity=decision.complexity.value,
                    low_tps_streak=self._low_tps_streak,
                    tps_diagnosis=self._last_tps_diagnosis,
                    engine=spec.name,
                    model=model_name,
                    finish_reason=finish_reason_val,
                )
            if self._keep_awake is not None:
                self._keep_awake.release()

        try:
            switched = await stack.enter_async_context(self._residency.acquire_tier(tier, cfg))
        except Exception:
            _release_lifecycle("upstream_error")
            raise
        decision.vram_switched = decision.vram_switched or switched
        diag_headers = self._build_headers(
            request_id,
            decision,
            spec,
            eff,
            model_name,
            fallback_used,
            prompt_tokens_est=prompt_tokens_est,
        )

        if payload.get("stream"):
            return await self._handle_streaming(
                request_id=request_id,
                url=url,
                payload=payload,
                headers=headers,
                timeout=timeout,
                injected_ctk=injected_ctk,
                strip_stray_think=strip_stray_think,
                tier=tier,
                decision=decision,
                cfg=cfg,
                spec=spec,
                model_name=model_name,
                fallback_used=fallback_used,
                is_sidecar=is_sidecar,
                t_start=t_start,
                stack=stack,
                diag_headers=diag_headers,
                release_lifecycle=_release_lifecycle,
                is_disconnected=is_disconnected,
            )

        return await self._handle_non_streaming(
            request_id=request_id,
            url=url,
            payload=payload,
            headers=headers,
            timeout=timeout,
            injected_ctk=injected_ctk,
            strip_stray_think=strip_stray_think,
            tier=tier,
            decision=decision,
            cfg=cfg,
            spec=spec,
            model_name=model_name,
            fallback_used=fallback_used,
            is_sidecar=is_sidecar,
            t_start=t_start,
            stack=stack,
            diag_headers=diag_headers,
            release_lifecycle=_release_lifecycle,
            is_disconnected=is_disconnected,
        )

    async def _handle_streaming(
        self,
        *,
        request_id: str,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout,
        injected_ctk: bool,
        strip_stray_think: bool,
        tier: TierName,
        decision: RouteDecision,
        cfg: RouterConfig,
        spec: BackendSpec,
        model_name: str,
        fallback_used: bool,
        is_sidecar: bool,
        t_start: float,
        stack: AsyncExitStack,
        diag_headers: dict[str, str],
        release_lifecycle: Callable[..., None],
        is_disconnected: DisconnectChecker | None,
    ) -> StreamingResponse:
        try:
            upstream_resp = await self._send_with_ctk_fallback(
                url,
                payload,
                headers,
                timeout,
                stream=True,
                injected_ctk=injected_ctk,
                is_disconnected=is_disconnected,
            )
            if upstream_resp.status_code >= 400:
                err_body = (await upstream_resp.aread()).decode("utf-8", "ignore")[:512]
                await upstream_resp.aclose()
                raise UpstreamStatusError(upstream_resp.status_code, err_body)
        except asyncio.CancelledError:
            with anyio.CancelScope(shield=True):
                await stack.aclose()
                total_ms = (time.perf_counter() - t_start) * 1000
                await self._telemetry.record_finish(
                    request_id,
                    "client_cancelled",
                    None,
                    total_ms,
                    fallback_used,
                    tier.value,
                    engine=spec.name,
                    model=model_name,
                )
            release_lifecycle("client_cancelled")
            raise
        except Exception:
            await stack.aclose()
            release_lifecycle("upstream_error")
            raise

        ttft_ms: float | None = None
        outcome = "ok"
        stream_metrics = StreamMetricsAccumulator()
        finalized = False
        stream_active = False
        sse_filter = (
            ThinkSSEFilter(implicit_open_think=spec.reasoning.implicit_open_think)
            if strip_stray_think
            else None
        )

        async def _finalize_stream() -> None:
            nonlocal finalized
            if finalized:
                return
            finalized = True
            prompt_n: int | None = None
            cache_n: int | None = None
            predicted_n: int | None = None
            decode_tps: float | None = None
            cache_hit_ratio: float | None = None
            finish_reason: str | None = None
            with anyio.CancelScope(shield=True):
                try:
                    try:
                        await upstream_resp.aclose()
                    finally:
                        await stack.aclose()
                    total_ms = (time.perf_counter() - t_start) * 1000
                    prompt_n, cache_n, decode_tps, thinking_tok, output_tok, had_tools = stream_metrics.finalize()
                    predicted_n = stream_metrics.predicted_n
                    finish_reason = stream_metrics.finish_reason
                    empty_len = stream_metrics.empty_content_on_length
                    trunc_tool = stream_metrics.truncated_tool_call
                    _log_truncation_warnings(request_id, spec.name, finish_reason, empty_len, trunc_tool)
                    cache_hit_ratio = await self._observe_tps(
                        request_id,
                        cfg,
                        prompt_n,
                        cache_n,
                        decode_tps,
                        ttft_ms,
                        predicted_n=predicted_n,
                        is_sidecar=is_sidecar,
                        spec=spec,
                    )
                    overrouted = compute_likely_overrouted(
                        decision.complexity,
                        had_tools,
                        thinking_tok,
                        output_tok,
                        cfg.unified_rules,
                    )
                    await self._telemetry.record_finish(
                        request_id,
                        outcome,
                        ttft_ms,
                        total_ms,
                        fallback_used,
                        tier.value,
                        prompt_tokens_real=prompt_n,
                        cache_tokens=cache_n,
                        decode_tps=decode_tps,
                        thinking_tokens=thinking_tok,
                        output_tokens=output_tok,
                        had_tool_calls=had_tools,
                        likely_overrouted=overrouted,
                        finish_reason=finish_reason,
                        empty_content_on_length=empty_len,
                        truncated_tool_call=trunc_tool,
                        engine=spec.name,
                        model=model_name,
                    )
                finally:
                    release_lifecycle(
                        outcome,
                        decode_tps_val=decode_tps,
                        ttft_val=ttft_ms,
                        cache_hit_val=cache_hit_ratio,
                        prompt_n_val=prompt_n,
                        cache_n_val=cache_n,
                        predicted_n_val=predicted_n,
                        finish_reason_val=finish_reason,
                    )

        async def safe_byte_stream() -> AsyncIterator[bytes]:
            nonlocal ttft_ms, outcome, stream_active
            stream_active = True
            try:
                async for chunk in iter_bytes_with_disconnect_guard(upstream_resp.aiter_raw(), is_disconnected):
                    if ttft_ms is None and chunk:
                        ttft_ms = (time.perf_counter() - t_start) * 1000
                    if chunk:
                        stream_metrics.feed(chunk)
                    if sse_filter is not None:
                        out_chunk = sse_filter.process_chunk(chunk)
                        if out_chunk:
                            yield out_chunk
                    else:
                        yield chunk
                if sse_filter is not None:
                    rem = sse_filter.finalize()
                    if rem:
                        yield rem
            except (asyncio.CancelledError, GeneratorExit):
                outcome = "client_cancelled"
                raise
            except Exception as exc:
                outcome = "stream_aborted"
                logger.error("Stream interrotto a metà (%s/%s): %s", spec.name, tier.value, exc)
                err_frame = json.dumps(
                    {"error": {"message": f"SysRouter stream interrupted: {exc}", "type": "upstream_stream_error"}}
                )
                yield f"\ndata: {err_frame}\n\ndata: [DONE]\n\n".encode()
            finally:
                stream_active = False
                await _finalize_stream()

        stream_gen = safe_byte_stream()

        async def _ensure_closed() -> None:
            nonlocal outcome
            if finalized:
                return
            outcome = "client_cancelled"
            if stream_active:
                with suppress(RuntimeError):
                    await stream_gen.aclose()
            await _finalize_stream()

        return StreamingResponse(
            stream_gen,
            media_type="text/event-stream",
            headers={**diag_headers, "Cache-Control": "no-cache", "Connection": "keep-alive"},
            background=BackgroundTask(_ensure_closed),
        )

    async def _handle_non_streaming(
        self,
        *,
        request_id: str,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout: httpx.Timeout,
        injected_ctk: bool,
        strip_stray_think: bool,
        tier: TierName,
        decision: RouteDecision,
        cfg: RouterConfig,
        spec: BackendSpec,
        model_name: str,
        fallback_used: bool,
        is_sidecar: bool,
        t_start: float,
        stack: AsyncExitStack,
        diag_headers: dict[str, str],
        release_lifecycle: Callable[..., None],
        is_disconnected: DisconnectChecker | None,
    ) -> JSONResponse:
        non_stream_outcome = "upstream_error"
        prompt_n_ns: int | None = None
        cache_n_ns: int | None = None
        predicted_n_ns: int | None = None
        decode_tps_ns: float | None = None
        cache_hit_ns: float | None = None
        total_ms_ns: float | None = None
        finish_reason_ns: str | None = None
        try:
            resp = await self._send_with_ctk_fallback(
                url,
                payload,
                headers,
                timeout,
                stream=False,
                injected_ctk=injected_ctk,
                is_disconnected=is_disconnected,
            )
            if resp.status_code >= 400:
                raise UpstreamStatusError(resp.status_code, resp.text[:512])
            body = resp.json()
            total_ms_ns = (time.perf_counter() - t_start) * 1000
            prompt_n_ns, cache_n_ns, decode_tps_ns = extract_llama_timings(body)
            predicted_n_ns = extract_predicted_tokens(body)
            diag = extract_completion_diagnostics(body)
            finish_reason_ns = diag.finish_reason
            _log_truncation_warnings(
                request_id, spec.name, finish_reason_ns, diag.empty_content_on_length, diag.truncated_tool_call
            )
            if strip_stray_think and isinstance(body, dict):
                body = strip_think_from_json_body(
                    body,
                    implicit_open_think=spec.reasoning.implicit_open_think,
                )
            overrouted_ns = compute_likely_overrouted(
                decision.complexity,
                diag.had_tool_calls,
                diag.thinking_tokens,
                diag.output_tokens,
                cfg.unified_rules,
            )
            cache_hit_ns = await self._observe_tps(
                request_id,
                cfg,
                prompt_n_ns,
                cache_n_ns,
                decode_tps_ns,
                total_ms_ns,
                predicted_n=predicted_n_ns,
                is_sidecar=is_sidecar,
                spec=spec,
            )
            if decode_tps_ns is not None:
                diag_headers["X-SysRouter-Decode-TPS"] = f"{decode_tps_ns:.2f}"
            if cache_hit_ns is not None:
                diag_headers["X-SysRouter-Cache-Hit"] = f"{cache_hit_ns:.4f}"
            if prompt_n_ns is not None or cache_n_ns is not None or predicted_n_ns is not None:
                ctx_used_ns = int(prompt_n_ns or 0) + int(cache_n_ns or 0) + int(predicted_n_ns or 0)
                ctx_pct_ns = round(min(999.9, (ctx_used_ns / max(1, self._context_limit(spec))) * 100.0), 1)
                diag_headers["X-SysRouter-Context-Used"] = str(ctx_used_ns)
                diag_headers["X-SysRouter-Context-Pct"] = f"{ctx_pct_ns:.1f}"
            await self._telemetry.record_finish(
                request_id,
                "ok",
                total_ms_ns,
                total_ms_ns,
                fallback_used,
                tier.value,
                prompt_tokens_real=prompt_n_ns,
                cache_tokens=cache_n_ns,
                decode_tps=decode_tps_ns,
                thinking_tokens=diag.thinking_tokens,
                output_tokens=diag.output_tokens,
                had_tool_calls=diag.had_tool_calls,
                likely_overrouted=overrouted_ns,
                finish_reason=finish_reason_ns,
                empty_content_on_length=diag.empty_content_on_length,
                truncated_tool_call=diag.truncated_tool_call,
                engine=spec.name,
                model=model_name,
            )
            non_stream_outcome = "ok"
            return JSONResponse(content=body, headers=diag_headers)
        except asyncio.CancelledError:
            non_stream_outcome = "client_cancelled"
            with anyio.CancelScope(shield=True):
                total_ms = (time.perf_counter() - t_start) * 1000
                await self._telemetry.record_finish(
                    request_id,
                    "client_cancelled",
                    None,
                    total_ms,
                    fallback_used,
                    tier.value,
                    engine=spec.name,
                    model=model_name,
                )
            raise
        finally:
            with anyio.CancelScope(shield=True):
                await stack.aclose()
            release_lifecycle(
                non_stream_outcome,
                decode_tps_val=decode_tps_ns,
                ttft_val=total_ms_ns,
                cache_hit_val=cache_hit_ns,
                prompt_n_val=prompt_n_ns,
                cache_n_val=cache_n_ns,
                predicted_n_val=predicted_n_ns,
                finish_reason_val=finish_reason_ns,
            )
