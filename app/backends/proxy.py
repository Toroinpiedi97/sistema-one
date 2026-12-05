from __future__ import annotations

import asyncio
import codecs
import json
import logging
import math
import re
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
from app.router.unified_rules import compute_likely_overrouted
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
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_OPEN_TAG = "<think>"
_CLOSE_TAG = "</think>"


def _strip_think_tags_text(text: str) -> str:
    """Rimuove eventuali blocchi <think>...</think> spuri quando il thinking è disabilitato."""
    if not text or "<think" not in text.lower():
        return text
    return _THINK_BLOCK_RE.sub("", text)


def _strip_think_from_json_body(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices")
    if not isinstance(choices, list):
        return body
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if isinstance(msg, dict):
            msg.pop("reasoning_content", None)
            msg.pop("reasoning", None)
            if isinstance(msg.get("content"), str):
                msg["content"] = _strip_think_tags_text(msg["content"])
    return body


class _ThinkTextFilter:
    """State-machine O(1) che rimuove <think>...</think> anche se spezzati tra chunk SSE."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._trim_leading_ws = False

    def feed(self, text: str) -> str:
        if not text:
            return ""
        data = self._buf + text
        self._buf = ""
        out: list[str] = []
        i = 0
        n = len(data)
        while i < n:
            if not self._in_think:
                idx = data.lower().find(_OPEN_TAG, i)
                if idx != -1:
                    chunk = data[i:idx]
                    if self._trim_leading_ws:
                        chunk = chunk.lstrip()
                        if chunk:
                            self._trim_leading_ws = False
                    if chunk:
                        out.append(chunk)
                    self._in_think = True
                    i = idx + len(_OPEN_TAG)
                    continue
                # Controlla possibile prefisso parziale di "<think>" in coda
                tail_start = max(i, n - (len(_OPEN_TAG) - 1))
                hold_at = -1
                for pos in range(tail_start, n):
                    if _OPEN_TAG.startswith(data[pos:].lower()):
                        hold_at = pos
                        break
                emit = data[i:hold_at] if hold_at != -1 else data[i:]
                if self._trim_leading_ws:
                    emit = emit.lstrip()
                    if emit:
                        self._trim_leading_ws = False
                if emit:
                    out.append(emit)
                if hold_at != -1:
                    self._buf = data[hold_at:]
                break
            else:
                idx = data.lower().find(_CLOSE_TAG, i)
                if idx != -1:
                    self._in_think = False
                    self._trim_leading_ws = True
                    i = idx + len(_CLOSE_TAG)
                    continue
                tail_start = max(i, n - (len(_CLOSE_TAG) - 1))
                for pos in range(tail_start, n):
                    if _CLOSE_TAG.startswith(data[pos:].lower()):
                        self._buf = data[pos:]
                        break
                break
        return "".join(out)

    def flush(self) -> str:
        if self._in_think or not self._buf:
            self._buf = ""
            return ""
        rem = self._buf.lstrip() if self._trim_leading_ws else self._buf
        self._buf = ""
        self._trim_leading_ws = False
        return rem


class _ThinkSSEFilter:
    """Filtra blocchi <think>...</think> e reasoning_content nei frame SSE preservando timings, tool_calls e [DONE]."""

    def __init__(self) -> None:
        self._line_buf = ""
        self._text_filter = _ThinkTextFilter()
        self._last_template: dict[str, Any] | None = None

    def _process_line(self, line: str) -> str | None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return line
        payload_str = stripped[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return line
        try:
            obj = json.loads(payload_str)
        except Exception:
            return line
        if not isinstance(obj, dict):
            return line
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return line
        choice0 = choices[0]
        if not isinstance(choice0, dict):
            return line
        delta = choice0.get("delta")
        if not isinstance(delta, dict):
            return line

        self._last_template = obj
        had_reasoning = ("reasoning_content" in delta) or ("reasoning" in delta)
        delta.pop("reasoning_content", None)
        delta.pop("reasoning", None)

        content = delta.get("content")
        changed_content = False
        if isinstance(content, str):
            cleaned = self._text_filter.feed(content)
            if cleaned != content:
                changed_content = True
                delta["content"] = cleaned

        if not had_reasoning and not changed_content:
            return line

        cur_content = delta.get("content")
        no_visible_text = cur_content is None or cur_content == ""
        if no_visible_text and not delta.get("tool_calls") and choice0.get("finish_reason") is None and "timings" not in obj:
            return None
        ending = "\n" if line.endswith("\n") else ""
        return f"data: {json.dumps(obj, ensure_ascii=False)}{ending}"

    def process_chunk(self, raw_chunk: bytes) -> bytes:
        text = self._line_buf + raw_chunk.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            self._line_buf = lines.pop()
        else:
            self._line_buf = ""

        out_parts: list[str] = []
        for line in lines:
            processed = self._process_line(line)
            if processed is not None:
                out_parts.append(processed)
        return "".join(out_parts).encode("utf-8")

    def finalize(self) -> bytes:
        out_parts: list[str] = []
        if self._line_buf:
            processed = self._process_line(self._line_buf)
            self._line_buf = ""
            if processed is not None:
                out_parts.append(processed)
        rem = self._text_filter.flush()
        if rem and self._last_template is not None:
            flush_obj = {
                "id": self._last_template.get("id", "flush"),
                "object": self._last_template.get("object", "chat.completion.chunk"),
                "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": None}],
            }
            out_parts.append(f"data: {json.dumps(flush_obj, ensure_ascii=False)}\n\n")
        return "".join(out_parts).encode("utf-8")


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


def _extract_predicted_tokens(data: dict[str, Any]) -> int | None:
    timings = data.get("timings")
    if isinstance(timings, dict):
        raw_pred = timings.get("predicted_n")
        if isinstance(raw_pred, (int, float)) and not isinstance(raw_pred, bool):
            return int(raw_pred)
    usage = data.get("usage")
    if isinstance(usage, dict):
        raw_comp = usage.get("completion_tokens")
        if isinstance(raw_comp, (int, float)) and not isinstance(raw_comp, bool):
            return int(raw_comp)
    return None


def _extract_usage_tokens(obj: dict[str, Any]) -> tuple[int | None, int | None]:
    """Estrae (reasoning_tokens, completion_tokens) dal blocco usage OpenAI/llama-server."""
    usage = obj.get("usage")
    if not isinstance(usage, dict):
        return None, None
    comp = usage.get("completion_tokens")
    comp_n = int(comp) if isinstance(comp, (int, float)) and not isinstance(comp, bool) else None
    details = usage.get("completion_tokens_details")
    reason_n: int | None = None
    if isinstance(details, dict):
        raw_r = details.get("reasoning_tokens")
        if isinstance(raw_r, (int, float)) and not isinstance(raw_r, bool):
            reason_n = int(raw_r)
    return reason_n, comp_n


def _resolve_token_counts(
    reason_n: int | None,
    comp_n: int | None,
    reasoning_chars: int,
    content_chars: int,
    had_tool_calls: bool,
) -> tuple[int | None, int | None]:
    """Evita di sottrarre stime in caratteri da contatori reali quando reasoning_tokens non è esplicito."""
    if reason_n is not None:
        thinking = reason_n
        output = max(0, comp_n - reason_n) if comp_n is not None else (math.ceil(content_chars / 3.6) if content_chars > 0 else 0)
        return thinking, output

    thinking = math.ceil(reasoning_chars / 3.6) if reasoning_chars > 0 else (0 if (comp_n is not None or content_chars > 0) else None)
    if content_chars > 0:
        output = math.ceil(content_chars / 3.6)
    elif comp_n is not None and reasoning_chars == 0:
        output = comp_n
    else:
        output = 0 if had_tool_calls else None
    return thinking, output


def _extract_completion_metrics(body: dict[str, Any]) -> tuple[int | None, int | None, bool]:
    """Estrae (thinking_tokens, output_tokens, had_tool_calls) da una risposta non-streaming."""
    had_tool_calls = False
    reasoning_chars = 0
    content_chars = 0
    for ch in body.get("choices") or []:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        if msg.get("tool_calls") or msg.get("function_call"):
            had_tool_calls = True
        r_txt = msg.get("reasoning_content") or msg.get("reasoning") or ""
        c_txt = msg.get("content") or ""
        if isinstance(r_txt, str):
            reasoning_chars += len(r_txt)
        if isinstance(c_txt, str):
            content_chars += len(c_txt)

    reason_n, comp_n = _extract_usage_tokens(body)
    thinking, output = _resolve_token_counts(reason_n, comp_n, reasoning_chars, content_chars, had_tool_calls)
    return thinking, output, had_tool_calls


class StreamMetricsAccumulator:
    """Raccoglie metriche thinking/output/tool_calls/timings/predicted_n da uno stream SSE con UTF-8 incrementale."""

    _MAX_BUF_CHARS = 65536

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        self._buf = ""
        self.prompt_n: int | None = None
        self.cache_n: int | None = None
        self.predicted_n: int | None = None
        self.decode_tps: float | None = None
        self._usage_reasoning: int | None = None
        self._usage_completion: int | None = None
        self._reasoning_chars = 0
        self._content_chars = 0
        self.had_tool_calls = False

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        self._buf += self._decoder.decode(chunk, final=False)
        lines = self._buf.splitlines(keepends=True)
        if lines and not lines[-1].endswith(("\n", "\r")):
            tail = lines.pop()
            self._buf = tail[-self._MAX_BUF_CHARS :] if len(tail) > self._MAX_BUF_CHARS else tail
        else:
            self._buf = ""
        for line in lines:
            self._process_line(line)

    def _process_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return
        payload_str = stripped[5:].strip()
        if not payload_str or payload_str == "[DONE]":
            return
        try:
            obj = json.loads(payload_str)
        except Exception:
            return
        if not isinstance(obj, dict):
            return
        p_n, c_n, tps = _extract_llama_timings(obj)
        if p_n is not None:
            self.prompt_n = p_n
        if c_n is not None:
            self.cache_n = c_n
        if tps is not None:
            self.decode_tps = tps
        pred_n = _extract_predicted_tokens(obj)
        if pred_n is not None:
            self.predicted_n = pred_n
        r_tok, comp_tok = _extract_usage_tokens(obj)
        if r_tok is not None:
            self._usage_reasoning = r_tok
        if comp_tok is not None:
            self._usage_completion = comp_tok
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta")
            if not isinstance(delta, dict):
                continue
            if delta.get("tool_calls") or delta.get("function_call"):
                self.had_tool_calls = True
            r_txt = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(r_txt, str):
                self._reasoning_chars += len(r_txt)
            c_txt = delta.get("content")
            if isinstance(c_txt, str):
                self._content_chars += len(c_txt)

    def finalize(self) -> tuple[int | None, int | None, float | None, int | None, int | None, bool]:
        self._buf += self._decoder.decode(b"", final=True)
        if self._buf:
            self._process_line(self._buf)
            self._buf = ""
        thinking, output = _resolve_token_counts(
            self._usage_reasoning,
            self._usage_completion,
            self._reasoning_chars,
            self._content_chars,
            self.had_tool_calls,
        )
        return (
            self.prompt_n,
            self.cache_n,
            self.decode_tps,
            thinking,
            output,
            self.had_tool_calls,
        )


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
        self._chat_template_kwargs_supported: bool = True

    def _context_limit(self, tier_cfg: TierConfig | None = None) -> int:
        if self._live_ring is not None:
            return int(self._live_ring.snapshot(limit=0).get("context_limit_tokens", 32768))
        if tier_cfg is not None and tier_cfg.num_ctx:
            return int(tier_cfg.num_ctx)
        return 32768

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
        tier_cfg: TierConfig | None = None,
    ) -> float | None:
        cache_hit_ratio: float | None = None
        if prompt_n is not None and cache_n is not None and (prompt_n + cache_n) > 0:
            cache_hit_ratio = cache_n / (prompt_n + cache_n)

        if not is_sidecar and (prompt_n is not None or cache_n is not None or predicted_n is not None):
            ctx_used = int(prompt_n or 0) + int(cache_n or 0) + int(predicted_n or 0)
            ctx_limit = self._context_limit(tier_cfg)
            ctx_pct = (ctx_used / max(1, ctx_limit)) * 100.0
            if ctx_pct >= 80.0:
                logger.warning(
                    "REQ=%s | Contesto al %.1f%% (%d/%d tok): consigliata nuova chat IDE per evitare context-shift e perdita KV cache",
                    request_id[:8],
                    ctx_pct,
                    ctx_used,
                    ctx_limit,
                )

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
        *,
        prompt_tokens_est: int = 0,
    ) -> dict[str, str]:
        ctx_limit = self._context_limit(tier_cfg)
        ctx_est_pct = round(min(999.9, (max(0, prompt_tokens_est) / max(1, ctx_limit)) * 100.0), 1)
        budget_hdr = str(decision.thinking_budget_tokens) if decision.thinking_budget_tokens is not None else "default"
        return {
            "X-SysRouter-Request-Id": sanitize_header_value(request_id, 64),
            "X-SysRouter-Decided-Tier": decision.decided_tier.value,
            "X-SysRouter-Executed-Tier": decision.executed_tier.value,
            "X-SysRouter-Mode": decision.mode.value,
            "X-SysRouter-Model": sanitize_header_value(tier_cfg.effective_model, 80),
            "X-SysRouter-Source": decision.source.value,
            "X-SysRouter-Shadow": str(decision.shadow_active).lower(),
            "X-SysRouter-Shadow-Effort": sanitize_header_value(decision.shadow_effort or "na", 32),
            "X-SysRouter-S1-Backend": sanitize_header_value(decision.system1_backend or "none", 32),
            "X-SysRouter-P-Arch": f"{decision.p_architect:.3f}" if decision.p_architect is not None else "na",
            "X-SysRouter-Complexity": decision.complexity.value,
            "X-SysRouter-Tool-Profile": decision.tool_profile.value,
            "X-SysRouter-Saved-Tool-Tokens": str(decision.saved_tool_tokens),
            "X-SysRouter-Pruning-Level": decision.pruning_level.value,
            "X-SysRouter-Thinking": str(decision.thinking_enabled).lower(),
            "X-SysRouter-Thinking-Budget": budget_hdr,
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

    def _apply_budget_and_thinking(
        self,
        payload: dict[str, Any],
        decision: RouteDecision,
        tier_cfg: TierConfig,
    ) -> bool:
        """Applica budget cache-safe lato sampler (thinking_budget_tokens), cap max_tokens e controllo thinking."""
        injected_ctk = False
        if decision.max_tokens_cap is not None:
            existing = payload.get("max_tokens")
            if isinstance(existing, int) and existing > 0:
                payload["max_tokens"] = min(existing, decision.max_tokens_cap)
            else:
                payload["max_tokens"] = decision.max_tokens_cap

        # Leva cache-safe lato sampler per llama-server (non altera il prompt renderizzato né prefix cache)
        if tier_cfg.backend == BackendKind.LLAMA_CPP and decision.thinking_budget_tokens is not None:
            payload["thinking_budget_tokens"] = decision.thinking_budget_tokens

        if tier_cfg.thinking_param_mode == ThinkingParamMode.OLLAMA_THINK:
            payload["think"] = decision.thinking_enabled
        elif tier_cfg.thinking_param_mode == ThinkingParamMode.REASONING_EFFORT:
            if not decision.thinking_enabled:
                payload["reasoning_effort"] = "none"
            elif decision.complexity == ComplexityClass.WORKER_THINK:
                payload["reasoning_effort"] = "low"
            else:
                payload["reasoning_effort"] = "high"
        elif (
            tier_cfg.thinking_param_mode == ThinkingParamMode.LLAMA_CHAT_TEMPLATE_KWARGS
            and self._chat_template_kwargs_supported
        ):
            ctk = dict(payload.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = bool(decision.thinking_enabled)
            payload["chat_template_kwargs"] = ctk
            injected_ctk = True
        return injected_ctk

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
        # 1. Potatura monotona prefix-cache safe (OFF nei profili unified / Qwen4)
        messages, pruned_tokens = self._pruner.apply(
            session_key,
            req.messages,
            cfg.pruning,
            level=decision.pruning_level,
        )
        decision.pruned_tokens = pruned_tokens

        # 2. Taglio cache-safe degli schemi Tool
        trimmed_tools, saved_tool_tokens = self._tool_trimmer.apply(
            req.tools,
            decision.tool_profile,
            cfg.tool_trimming,
        )
        decision.saved_tool_tokens = saved_tool_tokens

        # 3. Modalità Consulto (solo in dual_tier e non in shadow mode)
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
                request_id,
                req,
                messages,
                trimmed_tools,
                target_tier,
                decision,
                cfg,
                fallback_used=False,
                prompt_tokens_est=prompt_tokens_est,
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
                    req,
                    messages,
                    trimmed_tools,
                    TierName.WORKER_FAST,
                    decision,
                    cfg,
                    fallback_used=True,
                    prompt_tokens_est=prompt_tokens_est,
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
        *,
        prompt_tokens_est: int = 0,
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

        injected_ctk = self._apply_budget_and_thinking(payload, decision, tier_cfg)
        if tier_cfg.backend == BackendKind.LLAMA_CPP and decision.source == RoutingSource.SIDECAR_BYPASS:
            # Protegge lo slot -np 1 Gated DeltaNet dalla sovrascrittura causata dai sidecar IDE
            payload["cache_prompt"] = False

        strip_stray_think = (
            not decision.thinking_enabled
            and bool(cfg.output_budget.strip_stray_think_when_disabled)
        )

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
            predicted_n_val: int | None = None,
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
                    thinking_enabled=decision.thinking_enabled,
                    complexity=decision.complexity.value,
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
        diag_headers = self._build_headers(
            request_id,
            decision,
            tier_cfg,
            fallback_used,
            prompt_tokens_est=prompt_tokens_est,
        )

        if payload.get("stream"):
            try:
                upstream_req = self._client.build_request("POST", url, json=payload, headers=headers, timeout=timeout)
                upstream_resp = await self._client.send(upstream_req, stream=True)
                if upstream_resp.status_code in (400, 422) and injected_ctk:
                    err_status = upstream_resp.status_code
                    await upstream_resp.aread()
                    await upstream_resp.aclose()
                    logger.warning(
                        "Upstream ha rifiutato chat_template_kwargs (HTTP %d): disattivo il parametro per compatibilità (#33743)",
                        err_status,
                    )
                    self._chat_template_kwargs_supported = False
                    payload.pop("chat_template_kwargs", None)
                    upstream_req = self._client.build_request(
                        "POST", url, json=payload, headers=headers, timeout=timeout
                    )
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
            stream_metrics = StreamMetricsAccumulator()
            finalized = False
            sse_filter = _ThinkSSEFilter() if strip_stray_think else None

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
                with anyio.CancelScope(shield=True):
                    try:
                        try:
                            await upstream_resp.aclose()
                        finally:
                            await stack.aclose()
                        total_ms = (time.perf_counter() - t_start) * 1000
                        (
                            prompt_n,
                            cache_n,
                            decode_tps,
                            thinking_tok,
                            output_tok,
                            had_tools,
                        ) = stream_metrics.finalize()
                        predicted_n = stream_metrics.predicted_n
                        cache_hit_ratio = await self._observe_tps(
                            request_id,
                            cfg,
                            prompt_n,
                            cache_n,
                            decode_tps,
                            ttft_ms,
                            predicted_n=predicted_n,
                            is_sidecar=is_sidecar,
                            tier_cfg=tier_cfg,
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
                        )
                    finally:
                        _release_lifecycle(
                            outcome,
                            decode_tps_val=decode_tps,
                            ttft_val=ttft_ms,
                            cache_hit_val=cache_hit_ratio,
                            prompt_n_val=prompt_n,
                            cache_n_val=cache_n,
                            predicted_n_val=predicted_n,
                        )

            async def safe_byte_stream() -> AsyncIterator[bytes]:
                nonlocal ttft_ms, outcome
                try:
                    async for chunk in upstream_resp.aiter_raw():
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
                    logger.error("Stream interrotto a metà (%s): %s", tier.value, exc)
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
        predicted_n_ns: int | None = None
        decode_tps_ns: float | None = None
        cache_hit_ns: float | None = None
        total_ms_ns: float | None = None
        try:
            resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code in (400, 422) and injected_ctk:
                logger.warning(
                    "Upstream ha rifiutato chat_template_kwargs (HTTP %d): disattivo il parametro per compatibilità (#33743)",
                    resp.status_code,
                )
                self._chat_template_kwargs_supported = False
                payload.pop("chat_template_kwargs", None)
                resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code >= 400:
                raise UpstreamStatusError(resp.status_code, resp.text[:512])
            body = resp.json()
            total_ms_ns = (time.perf_counter() - t_start) * 1000
            prompt_n_ns, cache_n_ns, decode_tps_ns = _extract_llama_timings(body)
            predicted_n_ns = _extract_predicted_tokens(body)
            thinking_tok_ns, output_tok_ns, had_tools_ns = _extract_completion_metrics(body)
            if strip_stray_think and isinstance(body, dict):
                body = _strip_think_from_json_body(body)
            overrouted_ns = compute_likely_overrouted(
                decision.complexity,
                had_tools_ns,
                thinking_tok_ns,
                output_tok_ns,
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
                tier_cfg=tier_cfg,
            )
            if decode_tps_ns is not None:
                diag_headers["X-SysRouter-Decode-TPS"] = f"{decode_tps_ns:.2f}"
            if cache_hit_ns is not None:
                diag_headers["X-SysRouter-Cache-Hit"] = f"{cache_hit_ns:.4f}"
            if prompt_n_ns is not None or cache_n_ns is not None or predicted_n_ns is not None:
                ctx_used_ns = int(prompt_n_ns or 0) + int(cache_n_ns or 0) + int(predicted_n_ns or 0)
                ctx_pct_ns = round(min(999.9, (ctx_used_ns / max(1, self._context_limit(tier_cfg))) * 100.0), 1)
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
                thinking_tokens=thinking_tok_ns,
                output_tokens=output_tok_ns,
                had_tool_calls=had_tools_ns,
                likely_overrouted=overrouted_ns,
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
                predicted_n_val=predicted_n_ns,
            )

