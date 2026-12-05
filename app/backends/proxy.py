from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from typing import Any

import anyio
import httpx
import psutil
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.config import BackendKind, RouterConfig, RoutingMode, ThinkingParamMode, TierConfig
from app.router.consult import ArchitectConsultant
from app.router.pruner import MonotonicContextPruner
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.schemas import (
    ChatCompletionRequest,
    ComplexityClass,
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


class UpstreamStatusError(Exception):
    def __init__(self, status_code: int, body: str) -> None:
        super().__init__(f"HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body


def _extract_llama_timings(data: dict[str, Any]) -> tuple[int | None, int | None, float | None]:
    """Estrae prompt_n, cache_n e predicted_per_second dai timings di llama-server."""
    timings = data.get("timings")
    if not isinstance(timings, dict):
        return None, None, None
    raw_prompt = timings.get("prompt_n")
    raw_cache = timings.get("cache_n")
    raw_tps = timings.get("predicted_per_second")

    prompt_n = int(raw_prompt) if isinstance(raw_prompt, (int, float)) and not isinstance(raw_prompt, bool) else None
    cache_n = int(raw_cache) if isinstance(raw_cache, (int, float)) and not isinstance(raw_cache, bool) else None
    decode_tps = (
        round(float(raw_tps), 2) if isinstance(raw_tps, (int, float)) and not isinstance(raw_tps, bool) else None
    )
    return prompt_n, cache_n, decode_tps


def _extract_timings_from_sse_tail(tail_bytes: bytes) -> tuple[int | None, int | None, float | None]:
    """Scandisce la coda degli ultimi chunk SSE per estrarre i timings finali di llama-server."""
    if not tail_bytes:
        return None, None, None
    text = tail_bytes.decode("utf-8", errors="ignore")
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload_str = stripped[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            obj = json.loads(payload_str)
        except Exception:
            continue
        if isinstance(obj, dict):
            prompt_n, cache_n, decode_tps = _extract_llama_timings(obj)
            if prompt_n is not None or cache_n is not None or decode_tps is not None:
                return prompt_n, cache_n, decode_tps
    return None, None, None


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
    ram_free_gib = psutil.virtual_memory().available / (1024 ** 3)
    on_battery = False
    try:
        batt = psutil.sensors_battery()
        on_battery = bool(batt is not None and batt.power_plugged is False)
    except Exception:
        on_battery = False
    return gpu, ram_free_gib, on_battery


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

    async def _observe_tps(
        self,
        request_id: str,
        cfg: RouterConfig,
        prompt_n: int | None,
        cache_n: int | None,
        decode_tps: float | None,
        ttft_ms: float | None,
    ) -> float | None:
        cache_hit_ratio: float | None = None
        if prompt_n is not None and cache_n is not None and (prompt_n + cache_n) > 0:
            cache_hit_ratio = cache_n / (prompt_n + cache_n)

        if decode_tps is not None:
            cache_str = f"{cache_hit_ratio * 100.0:.1f}%" if cache_hit_ratio is not None else "n/a"
            ttft_str = f"{ttft_ms:.0f}ms" if ttft_ms is not None else "n/a"
            logger.info("REQ=%s | TPS=%.1f tok/s | cache=%s | TTFT=%s", request_id[:8], decode_tps, cache_str, ttft_str)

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
        tier_cfg: TierConfig,
        fallback_used: bool,
    ) -> dict[str, str]:
        return {
            "X-SysRouter-Request-Id": sanitize_header_value(request_id, 64),
            "X-SysRouter-Decided-Tier": decision.decided_tier.value,
            "X-SysRouter-Executed-Tier": decision.executed_tier.value,
            "X-SysRouter-Mode": decision.mode.value,
            "X-SysRouter-Model": sanitize_header_value(tier_cfg.effective_model, 80),
            "X-SysRouter-Source": decision.source.value,
            "X-SysRouter-Shadow": str(decision.shadow_active).lower(),
            "X-SysRouter-P-Arch": f"{decision.p_architect:.3f}" if decision.p_architect is not None else "na",
            "X-SysRouter-Complexity": decision.complexity.value,
            "X-SysRouter-Tool-Profile": decision.tool_profile.value,
            "X-SysRouter-Saved-Tool-Tokens": str(decision.saved_tool_tokens),
            "X-SysRouter-Pruning-Level": decision.pruning_level.value,
            "X-SysRouter-Thinking": str(decision.thinking_enabled).lower(),
            "X-SysRouter-Max-Tokens-Cap": str(decision.max_tokens_cap or "none"),
            "X-SysRouter-Abstained": str(decision.abstained).lower(),
            "X-SysRouter-Latency-Ms": f"{decision.router_latency_ms:.1f}",
            "X-SysRouter-Consult-Ms": f"{decision.consult_latency_ms:.1f}",
            "X-SysRouter-Pruned-Tokens": str(decision.pruned_tokens),
            "X-SysRouter-Vram-Switched": str(decision.vram_switched).lower(),
            "X-SysRouter-Fallback": str(fallback_used).lower(),
            "X-SysRouter-Reason": sanitize_header_value(decision.reason, 120),
        }

    def _apply_budget_and_thinking(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        tier_cfg: TierConfig,
    ) -> None:
        """Applica cap adattivo max_tokens e controllo thinking senza rompere backend stretti."""
        if decision.max_tokens_cap is not None:
            existing = payload.get("max_tokens")
            if isinstance(existing, int) and existing > 0:
                payload["max_tokens"] = min(existing, decision.max_tokens_cap)
            else:
                payload["max_tokens"] = decision.max_tokens_cap

        if tier_cfg.thinking_param_mode == ThinkingParamMode.OLLAMA_THINK:
            payload["think"] = decision.thinking_enabled
        elif tier_cfg.thinking_param_mode == ThinkingParamMode.REASONING_EFFORT:
            if not decision.thinking_enabled:
                payload["reasoning_effort"] = "none"
            elif decision.complexity == ComplexityClass.WORKER_THINK:
                payload["reasoning_effort"] = "low"
            else:
                payload["reasoning_effort"] = "high"
        elif tier_cfg.thinking_param_mode == ThinkingParamMode.LLAMA_CHAT_TEMPLATE_KWARGS:
            ctk = dict(payload.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = bool(decision.thinking_enabled)
            payload["chat_template_kwargs"] = ctk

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
    ) -> StreamingResponse | JSONResponse:
        # 1. Potatura monotona prefix-cache safe (livello deciso da Laya)
        messages, pruned_tokens = self._pruner.apply(
            session_key,
            req.messages,
            cfg.pruning,
            level=decision.pruning_level,
        )
        decision.pruned_tokens = pruned_tokens

        # 2. Taglio cache-safe degli schemi Tool (risparmia 3-8k token in input)
        trimmed_tools, saved_tool_tokens = self._tool_trimmer.apply(
            req.tools,
            decision.tool_profile,
            cfg.tool_trimming,
        )
        decision.saved_tool_tokens = saved_tool_tokens

        # 3. Modalità Consulto (solo in dual_tier e non in shadow mode): breve giro su MoE -> iniezione su worker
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

        # Registra inizio evento su SQLite
        await self._telemetry.record_start(
            request_id=request_id,
            session_key=session_key,
            decision=decision,
            prompt_tokens_est=prompt_tokens_est,
            had_input_error=had_input_error,
            probe_snippet=probe_snippet,
        )

        # 4. Esecuzione sul tier scelto (in unified sempre WORKER_FAST, nessun fallback su sé stesso)
        target_tier = (
            TierName.WORKER_FAST
            if (cfg.routing_mode == RoutingMode.UNIFIED or decision.executed_tier not in cfg.tiers)
            else decision.executed_tier
        )
        decision.executed_tier = target_tier
        try:
            return await self._dispatch_with_residency(
                request_id, req, messages, trimmed_tools, target_tier, decision, cfg, fallback_used=False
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
                    request_id, req, messages, trimmed_tools, TierName.WORKER_FAST, decision, cfg, fallback_used=True
                )
            await self._telemetry.record_finish(request_id, "upstream_error", None, 0.0, False, target_tier.value)
            raise

    async def _dispatch_with_residency(
        self,
        request_id: str,
        req: ChatCompletionRequest,
        messages: list[dict[str, Any]],
        trimmed_tools: list[dict[str, Any]] | None,
        tier: TierName,
        decision: RouteDecision,
        cfg: RouterConfig,
        fallback_used: bool,
    ) -> StreamingResponse | JSONResponse:
        tier_cfg = cfg.tiers.get(tier) or cfg.tiers[TierName.WORKER_FAST]
        payload = req.model_dump(exclude_none=True)
        payload["messages"] = messages
        payload["model"] = tier_cfg.effective_model

        if trimmed_tools is None:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
        else:
            payload["tools"] = trimmed_tools

        self._apply_budget_and_thinking(payload, decision, tier_cfg)
        if tier_cfg.backend == BackendKind.LLAMA_CPP and decision.source == RoutingSource.SIDECAR_BYPASS:
            # Protegge lo slot -np 1 Gated DeltaNet dalla sovrascrittura causata dai sidecar IDE
            payload["cache_prompt"] = False

        url = f"{tier_cfg.base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {tier_cfg.api_key}",
            "Content-Type": "application/json",
            **tier_cfg.extra_headers,
        }
        timeout = httpx.Timeout(connect=5.0, read=tier_cfg.timeout_s, write=30.0, pool=10.0)
        t_start = time.perf_counter()

        # Usa AsyncExitStack così il lock di residenza resta attivo per tutta la durata dello stream SSE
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
                    is_sidecar=is_sidecar,
                    low_tps_streak=self._low_tps_streak,
                    tps_diagnosis=self._last_tps_diagnosis,
                )
            if self._keep_awake is not None:
                self._keep_awake.release()

        try:
            switched = await stack.enter_async_context(self._residency.acquire_tier(tier, cfg))
        except Exception:
            _release_lifecycle("upstream_error")
            raise
        decision.vram_switched = decision.vram_switched or switched
        diag_headers = self._build_headers(request_id, decision, tier_cfg, fallback_used)

        if payload.get("stream"):
            try:
                upstream_req = self._client.build_request("POST", url, json=payload, headers=headers, timeout=timeout)
                upstream_resp = await self._client.send(upstream_req, stream=True)
                if upstream_resp.status_code >= 400:
                    err_body = (await upstream_resp.aread()).decode("utf-8", "ignore")[:512]
                    await upstream_resp.aclose()
                    raise UpstreamStatusError(upstream_resp.status_code, err_body)
            except Exception:
                await stack.aclose()
                _release_lifecycle("upstream_error")
                raise

            ttft_ms: float | None = None
            outcome = "ok"
            tail_buf = bytearray()
            finalized = False

            async def _finalize_stream() -> None:
                nonlocal finalized
                if finalized:
                    return
                finalized = True
                prompt_n: int | None = None
                cache_n: int | None = None
                decode_tps: float | None = None
                cache_hit_ratio: float | None = None
                with anyio.CancelScope(shield=True):
                    try:
                        try:
                            await upstream_resp.aclose()
                        finally:
                            await stack.aclose()
                        total_ms = (time.perf_counter() - t_start) * 1000
                        prompt_n, cache_n, decode_tps = _extract_timings_from_sse_tail(bytes(tail_buf))
                        cache_hit_ratio = await self._observe_tps(
                            request_id, cfg, prompt_n, cache_n, decode_tps, ttft_ms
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
                        )
                    finally:
                        _release_lifecycle(
                            outcome,
                            decode_tps_val=decode_tps,
                            ttft_val=ttft_ms,
                            cache_hit_val=cache_hit_ratio,
                            prompt_n_val=prompt_n,
                            cache_n_val=cache_n,
                        )

            async def safe_byte_stream() -> AsyncIterator[bytes]:
                nonlocal ttft_ms, outcome
                try:
                    async for chunk in upstream_resp.aiter_raw():
                        if ttft_ms is None and chunk:
                            ttft_ms = (time.perf_counter() - t_start) * 1000
                        if chunk:
                            tail_buf.extend(chunk)
                            if len(tail_buf) > 8192:
                                del tail_buf[:-8192]
                        yield chunk
                except (asyncio.CancelledError, GeneratorExit):
                    outcome = "client_cancelled"
                    raise
                except Exception as exc:
                    outcome = "stream_aborted"
                    logger.error("Stream interrotto a metà (%s): %s", tier.value, exc)
                    # Bug 8 fix: emette un frame SSE di errore pulito invece di troncare silenziosamente
                    err_frame = json.dumps(
                        {"error": {"message": f"SysRouter stream interrupted: {exc}", "type": "upstream_stream_error"}}
                    )
                    yield f"\ndata: {err_frame}\n\ndata: [DONE]\n\n".encode()
                finally:
                    await _finalize_stream()

            stream_gen = safe_byte_stream()

            async def _ensure_closed() -> None:
                nonlocal outcome
                if not finalized:
                    outcome = "client_cancelled"
                    try:
                        await stream_gen.aclose()
                    finally:
                        await _finalize_stream()

            return StreamingResponse(
                stream_gen,
                media_type="text/event-stream",
                headers={**diag_headers, "Cache-Control": "no-cache", "Connection": "keep-alive"},
                background=BackgroundTask(_ensure_closed),
            )

        # Modalità non-streaming
        non_stream_outcome = "upstream_error"
        prompt_n_ns: int | None = None
        cache_n_ns: int | None = None
        decode_tps_ns: float | None = None
        cache_hit_ns: float | None = None
        total_ms_ns: float | None = None
        try:
            resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code >= 400:
                raise UpstreamStatusError(resp.status_code, resp.text[:512])
            body = resp.json()
            total_ms_ns = (time.perf_counter() - t_start) * 1000
            prompt_n_ns, cache_n_ns, decode_tps_ns = _extract_llama_timings(body)
            cache_hit_ns = await self._observe_tps(
                request_id, cfg, prompt_n_ns, cache_n_ns, decode_tps_ns, total_ms_ns
            )
            if decode_tps_ns is not None:
                diag_headers["X-SysRouter-Decode-TPS"] = f"{decode_tps_ns:.2f}"
            if cache_hit_ns is not None:
                diag_headers["X-SysRouter-Cache-Hit"] = f"{cache_hit_ns:.4f}"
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
            )
            non_stream_outcome = "ok"
            return JSONResponse(content=body, headers=diag_headers)
        finally:
            await stack.aclose()
            _release_lifecycle(
                non_stream_outcome,
                decode_tps_val=decode_tps_ns,
                ttft_val=total_ms_ns,
                cache_hit_val=cache_hit_ns,
                prompt_n_val=prompt_n_ns,
                cache_n_val=cache_n_ns,
            )
