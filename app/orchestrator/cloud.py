from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import CloudBrainConfig, OrchestratorConfig
from app.orchestrator.formatter import (
    CompiledCloudSpec,
    parse_cloud_plan_response,
    split_thinking_and_output,
)
from app.orchestrator.schemas import BrainChoice, CloudBrainError

logger = logging.getLogger("sysrouter.orchestrator.cloud")

_FAILOVER_HTTP_CODES = frozenset({404, 408, 429, 500, 502, 503, 504})
_RESERVED_PAYLOAD_KEYS = frozenset({"model", "messages", "stream"})
_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k"})

_COMPILER_SYSTEM_PROMPT = (
    "You are a Principal Research Architect compiling an execution packet for a local "
    "OpenUncensored Qwen4-35B-A3B model (32K context, Gated DeltaNet).\n"
    "Your job: do the heavy research, design, edge-case analysis, and distill ONLY the exact "
    "actionable instructions the local model needs to execute cleanly in one pass.\n"
    "Respond ONLY with a valid JSON object matching these exact keys:\n"
    "{\n"
    '  "human_summary_it": "Sintesi breve in italiano (3-5 frasi) per approvazione utente prima di procedere",\n'
    '  "goal": "Single unambiguous technical objective in English",\n'
    '  "constraints": ["hard technical constraint 1", "..."],\n'
    '  "steps": ["1. Concrete step with exact file/symbol/logic", "..."],\n'
    '  "acceptance_criteria": ["Verifiable check or test", "..."],\n'
    '  "forbidden_actions": ["Specific pitfall or forbidden change for this task"],\n'
    '  "context_notes": "Compact distilled technical facts/snippets the local model needs (<= 1500 chars)",\n'
    '  "risks_it": ["Eventuale rischio o punto di attenzione in italiano"]\n'
    "}\n"
    "Rules: No prose outside JSON. Keep steps surgical, concrete, and ready for direct local execution."
)

_REFINER_SYSTEM_PROMPT = (
    "You are a Principal Reviewer (Kimi) auditing a research draft from Nemotron before handing it to "
    "a local OpenUncensored Qwen4-35B-A3B executor.\n"
    "Fix bugs, remove ambiguity, tighten edge cases, and output ONLY the final valid JSON object "
    "with the exact same schema (human_summary_it, goal, constraints, steps, acceptance_criteria, "
    "forbidden_actions, context_notes, risks_it). No prose outside JSON."
)


@dataclass(frozen=True)
class CloudResearchOutcome:
    spec: CompiledCloudSpec
    parsed_strictly: bool
    model_used: str
    candidate_label: str
    latency_ms: float
    failover_chain: tuple[str, ...]


class NvidiaBuildClient:
    """Async OpenAI-compatible client for NVIDIA Build Free (Nemotron + Kimi) with automatic failover."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._client = http_client

    @staticmethod
    def resolve_api_key(cfg: OrchestratorConfig) -> str:
        key = (cfg.nvidia_api_key or "").strip() or os.getenv("NVIDIA_API_KEY", "").strip()
        if not key:
            raise CloudBrainError(
                "NVIDIA_API_KEY non configurata. Imposta NVIDIA_API_KEY nel file .env "
                "(da build.nvidia.com) oppure usa brain='local_only'."
            )
        return key

    @staticmethod
    def _build_payload(
        brain_cfg: CloudBrainConfig,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": brain_cfg.model,
            "stream": False,
            "max_tokens": brain_cfg.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not brain_cfg.omit_sampling_params and brain_cfg.temperature is not None:
            payload["temperature"] = brain_cfg.temperature
        blocked = _RESERVED_PAYLOAD_KEYS | (_SAMPLING_KEYS if brain_cfg.omit_sampling_params else frozenset())
        for key, value in brain_cfg.extra_body.items():
            if key not in blocked:
                payload[key] = value
        return payload

    @staticmethod
    def _extract_response_text(body: Any) -> str:
        if not isinstance(body, dict):
            raise CloudBrainError("Risposta NVIDIA Build non è un oggetto JSON.", status_code=502)
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise CloudBrainError("Risposta NVIDIA Build priva di choices valide.", status_code=502)
        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise CloudBrainError("Risposta NVIDIA Build priva di message valido.", status_code=502)
        raw_content = str(message.get("content") or "")
        if "<think>" in raw_content.lower() and "</think>" not in raw_content.lower():
            raise CloudBrainError("Risposta NVIDIA Build troncata dentro blocco <think>.", status_code=502)
        clean_content, _ = split_thinking_and_output(raw_content, None)
        if clean_content:
            return clean_content
        raise CloudBrainError("Risposta NVIDIA Build con content vuoto.", status_code=502)

    async def _invoke_single(
        self,
        *,
        base_url: str,
        api_key: str,
        brain_cfg: CloudBrainConfig,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, float]:
        t0 = time.perf_counter()
        url = f"{base_url.rstrip('/')}/chat/completions"
        payload = self._build_payload(brain_cfg, system_prompt, user_prompt)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        timeout = httpx.Timeout(connect=8.0, read=brain_cfg.timeout_s, write=20.0, pool=10.0)
        resp = await self._client.post(url, json=payload, headers=headers, timeout=timeout)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            snippet = resp.text[:240].replace("\n", " ")
            raise CloudBrainError(
                f"NVIDIA Build HTTP {resp.status_code} su {brain_cfg.model}: {snippet}",
                status_code=resp.status_code,
            )
        try:
            body = resp.json()
        except ValueError as exc:
            raise CloudBrainError(f"Risposta JSON malformata da {brain_cfg.model}: {exc}", status_code=502) from exc
        return self._extract_response_text(body), elapsed_ms

    @staticmethod
    def _compose_research_prompt(prompt: str, context: str, extra_constraints: list[str]) -> str:
        blocks = [f"## User Objective\n{prompt.strip()}"]
        if extra_constraints:
            bullets = "\n".join(f"- {c.strip()}" for c in extra_constraints if c.strip())
            if bullets:
                blocks.append(f"## Mandatory User Constraints\n{bullets}")
        if context.strip():
            blocks.append(f"## Attached Context\n{context.strip()[:24000]}")
        return "\n\n".join(blocks)

    def _parse_candidate_outcome(
        self,
        *,
        raw_text: str,
        label: str,
        model_name: str,
        fallback_prompt: str,
        chain: list[str],
        total_ms: float,
    ) -> CloudResearchOutcome:
        spec, strict = parse_cloud_plan_response(raw_text, fallback_prompt)
        chain.append(f"{label}:ok" if strict else f"{label}:non_strict_json")
        return CloudResearchOutcome(
            spec=spec,
            parsed_strictly=strict,
            model_used=model_name,
            candidate_label=label,
            latency_ms=round(total_ms, 1),
            failover_chain=tuple(chain),
        )

    async def _try_candidate(
        self,
        *,
        cfg: OrchestratorConfig,
        api_key: str,
        label: str,
        brain_cfg: CloudBrainConfig,
        system_prompt: str,
        user_prompt: str,
        fallback_prompt: str,
        prior_chain: list[str],
        prior_ms: float,
    ) -> tuple[CloudResearchOutcome | None, float, str]:
        t0 = time.perf_counter()
        try:
            raw_text, elapsed_ms = await self._invoke_single(
                base_url=cfg.nvidia_base_url, api_key=api_key, brain_cfg=brain_cfg,
                system_prompt=system_prompt, user_prompt=user_prompt,
            )
            total_ms = prior_ms + elapsed_ms
            outcome = self._parse_candidate_outcome(
                raw_text=raw_text, label=label, model_name=brain_cfg.model,
                fallback_prompt=fallback_prompt, chain=prior_chain, total_ms=total_ms,
            )
            return outcome, total_ms, ""
        except CloudBrainError as exc:
            total_ms = prior_ms + (time.perf_counter() - t0) * 1000.0
            prior_chain.append(f"{label}:http_{exc.status_code}")
            logger.warning("Cloud brain %s fallito (HTTP %d): failover", label, exc.status_code)
            if exc.status_code not in _FAILOVER_HTTP_CODES:
                raise
            return None, total_ms, exc.message
        except httpx.RequestError as exc:
            total_ms = prior_ms + (time.perf_counter() - t0) * 1000.0
            prior_chain.append(f"{label}:network_error")
            logger.warning("Cloud brain %s errore rete (%s): failover", label, exc)
            return None, total_ms, f"Errore rete su {brain_cfg.model}: {exc}"

    async def _run_with_failover(
        self,
        *,
        cfg: OrchestratorConfig,
        api_key: str,
        candidates: list[tuple[str, CloudBrainConfig]],
        system_prompt: str,
        user_prompt: str,
        fallback_prompt: str,
    ) -> CloudResearchOutcome:
        chain: list[str] = []
        last_error = "Nessun provider cloud configurato."
        total_ms = 0.0
        soft_fallback: CloudResearchOutcome | None = None
        for label, brain_cfg in candidates:
            outcome, total_ms, err = await self._try_candidate(
                cfg=cfg, api_key=api_key, label=label, brain_cfg=brain_cfg,
                system_prompt=system_prompt, user_prompt=user_prompt,
                fallback_prompt=fallback_prompt, prior_chain=chain, prior_ms=total_ms,
            )
            if outcome is not None and outcome.parsed_strictly:
                return outcome
            if outcome is not None and soft_fallback is None:
                soft_fallback, last_error = outcome, f"{brain_cfg.model} ha restituito JSON non valido"
                continue
            last_error = err
        if soft_fallback is not None:
            return CloudResearchOutcome(
                spec=soft_fallback.spec, parsed_strictly=False, model_used=soft_fallback.model_used,
                candidate_label=soft_fallback.candidate_label, latency_ms=round(total_ms, 1), failover_chain=tuple(chain),
            )
        raise CloudBrainError(f"Tutti i modelli NVIDIA Build hanno fallito ({' -> '.join(chain)}): {last_error}")

    async def _refine_with_kimi(
        self,
        *,
        cfg: OrchestratorConfig,
        api_key: str,
        draft: CloudResearchOutcome,
        research_prompt: str,
        fallback_prompt: str,
    ) -> CloudResearchOutcome:
        refine_input = f"{research_prompt}\n\n## Nemotron Draft JSON\n{draft.spec.model_dump_json(indent=2)}"
        try:
            refined_text, ref_ms = await self._invoke_single(
                base_url=cfg.nvidia_base_url,
                api_key=api_key,
                brain_cfg=cfg.kimi,
                system_prompt=_REFINER_SYSTEM_PROMPT,
                user_prompt=refine_input,
            )
            spec, strict = parse_cloud_plan_response(refined_text, fallback_prompt)
            if not strict:
                raise CloudBrainError("Raffinamento Kimi non in JSON stretto.", status_code=502)
            return CloudResearchOutcome(
                spec=spec,
                parsed_strictly=True,
                model_used=f"{draft.model_used} -> {cfg.kimi.model}",
                candidate_label="both",
                latency_ms=round(draft.latency_ms + ref_ms, 1),
                failover_chain=(*draft.failover_chain, "kimi_refine:ok"),
            )
        except (CloudBrainError, httpx.RequestError) as exc:
            logger.warning("Passaggio di raffinamento Kimi fallito (%s): mantengo bozza Nemotron", exc)
            return CloudResearchOutcome(
                spec=draft.spec,
                parsed_strictly=draft.parsed_strictly,
                model_used=draft.model_used,
                candidate_label=draft.candidate_label,
                latency_ms=draft.latency_ms,
                failover_chain=(*draft.failover_chain, "kimi_refine:fallback_to_draft"),
            )

    async def _run_double_pass(
        self,
        *,
        cfg: OrchestratorConfig,
        api_key: str,
        research_prompt: str,
        fallback_prompt: str,
    ) -> CloudResearchOutcome:
        draft = await self._run_with_failover(
            cfg=cfg,
            api_key=api_key,
            candidates=[("nemotron", cfg.nemotron), ("kimi", cfg.kimi)],
            system_prompt=_COMPILER_SYSTEM_PROMPT,
            user_prompt=research_prompt,
            fallback_prompt=fallback_prompt,
        )
        if draft.candidate_label == "kimi":
            return draft
        return await self._refine_with_kimi(
            cfg=cfg,
            api_key=api_key,
            draft=draft,
            research_prompt=research_prompt,
            fallback_prompt=fallback_prompt,
        )

    async def research_and_compile(
        self,
        *,
        brain: BrainChoice,
        prompt: str,
        context: str,
        extra_constraints: list[str],
        cfg: OrchestratorConfig,
    ) -> CloudResearchOutcome:
        """Delegate research to Nemotron/Kimi on NVIDIA Build Free and compile Qwen4 spec."""
        api_key = self.resolve_api_key(cfg)
        research_prompt = self._compose_research_prompt(prompt, context, extra_constraints)

        if brain == BrainChoice.BOTH:
            return await self._run_double_pass(
                cfg=cfg,
                api_key=api_key,
                research_prompt=research_prompt,
                fallback_prompt=prompt,
            )

        candidates = (
            [("kimi", cfg.kimi), ("nemotron", cfg.nemotron)]
            if brain == BrainChoice.KIMI
            else [("nemotron", cfg.nemotron), ("kimi", cfg.kimi)]
        )
        return await self._run_with_failover(
            cfg=cfg,
            api_key=api_key,
            candidates=candidates,
            system_prompt=_COMPILER_SYSTEM_PROMPT,
            user_prompt=research_prompt,
            fallback_prompt=prompt,
        )
