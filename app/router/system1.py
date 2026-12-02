from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Any

import httpx

from app.config import System1Config, System1Engine
from app.router.inspector import classify_message
from app.schemas import (
    ChatCompletionRequest,
    RouteDecision,
    RoutingSource,
    TierName,
    extract_message_text,
)

logger = logging.getLogger("sysrouter.system1")

# Prefisso costante per massimizzare il riuso della prefix cache
_FIXED_SYSTEM_PROMPT = (
    "Classificatore binario di routing per coding locale.\n"
    "Rispondi con UNA SOLA LETTERA senza spiegazioni:\n"
    "A = task esecutivo (CRUD, boilerplate, test unitari, fix locali, tool calling lineare, refactor 1-2 file).\n"
    "B = task profondo (architettura, concurrency/deadlock, audit sicurezza, refactor multi-file complesso, algoritmi difficili).\n"
    "Output ammesso: A oppure B."
)

_LAYA_QUESTION = (
    "Does this coding turn require a deep architect/MoE model "
    "(architecture, concurrency/deadlock, security audit, complex multi-file refactor, hard debugging)?"
)


class System1Classifier:
    """Classificatore System 1 pluggable: Ollama 1-token logprobs (CPU) oppure Laya non-autoregressivo."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._laya_agent: Any = None
        self._laya_model_loaded: str | None = None

    def build_probe(self, req: ChatCompletionRequest) -> str:
        """Estrae uno snippet compatto degli ultimi 3 messaggi per classificazione e training."""
        snippets: list[str] = []
        for msg in req.messages[-3:]:
            kind = classify_message(msg)
            text = extract_message_text(msg).strip()
            if len(text) > 450:
                text = f"{text[:280]} ... {text[-140:]}"
            snippets.append(f"[{kind.value}] {text}")
        return f"turns={len(req.messages)} tools={len(req.tools or [])}\n" + "\n".join(snippets) + "\nClasse:"

    def _extract_p_architect(self, data: dict[str, Any]) -> tuple[float, str]:
        """Calcola P(B) normalizzata tra i logprobs di 'A' e 'B'. Fallback pulito sul token grezzo."""
        token_text = str(data.get("message", {}).get("content", "")).strip().upper()[:1]
        logprobs_list = data.get("logprobs") or []

        lp_a: float | None = None
        lp_b: float | None = None

        if isinstance(logprobs_list, list) and logprobs_list:
            first = logprobs_list[0]
            candidates = first.get("top_logprobs") or [first]
            for cand in candidates:
                tok = str(cand.get("token", "")).strip().upper()
                lp = cand.get("logprob")
                if not isinstance(lp, (int, float)):
                    continue
                if tok == "A" and lp_a is None:
                    lp_a = float(lp)
                elif tok == "B" and lp_b is None:
                    lp_b = float(lp)

        if lp_a is not None and lp_b is not None:
            # Softmax numericamente stabile su {A, B}
            m = max(lp_a, lp_b)
            ea, eb = math.exp(lp_a - m), math.exp(lp_b - m)
            return eb / (ea + eb), f"logprobs(A={lp_a:.2f},B={lp_b:.2f})"

        if lp_b is not None:
            return min(1.0, math.exp(lp_b)), f"logprob(B={lp_b:.2f})"
        if lp_a is not None:
            return max(0.0, 1.0 - math.exp(lp_a)), f"logprob(A={lp_a:.2f})"

        # Se la versione di Ollama/modello non espone top_logprobs, usa il token binario
        if token_text == "B":
            return 0.85, "token=B (no logprobs)"
        return 0.15, f"token={token_text or 'empty'} (no logprobs)"

    def _predict_laya_inprocess(self, probe: str, model_name: str) -> tuple[float, str]:
        """Invoca il pacchetto opzionale `laya` in-process (senza generare token)."""
        if self._laya_agent is None or self._laya_model_loaded != model_name:
            import laya  # type: ignore[import-not-found]

            self._laya_agent = laya.Agent(model=model_name)
            self._laya_model_loaded = model_name

        result = self._laya_agent.predict(
            state=probe,
            questions=[{"question": _LAYA_QUESTION, "type": "yes_no"}],
        )
        # Supporta sia formato dict sia lista di dict restituiti dalle varie release di laya
        item = result[0] if isinstance(result, list) and result else result
        if isinstance(item, dict):
            probs = item.get("probabilities") or item.get("probs") or {}
            if isinstance(probs, dict) and "yes" in probs:
                p_arch = float(probs["yes"])
            elif "probability" in item:
                ans = str(item.get("answer", "")).lower()
                raw_p = float(item["probability"])
                p_arch = raw_p if ans in ("yes", "true", "b", "architect") else 1.0 - raw_p
            else:
                p_arch = 0.5
            p_arch = max(0.0, min(1.0, p_arch))
            return p_arch, f"laya_local({model_name})"
        return 0.15, "laya_local(unparsed)"

    async def _classify_laya(
        self,
        probe: str,
        cfg: System1Config,
        t0: float,
    ) -> RouteDecision:
        if cfg.laya_endpoint:
            resp = await self._client.post(
                cfg.laya_endpoint,
                json={
                    "state": probe,
                    "question": _LAYA_QUESTION,
                    "choices": ["worker_fast", "architect_moe"],
                },
                timeout=cfg.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            probs = data.get("probabilities") or {}
            if "architect_moe" in probs:
                p_arch = float(probs["architect_moe"])
            elif "yes" in probs:
                p_arch = float(probs["yes"])
            elif "p_architect" in data:
                p_arch = float(data["p_architect"])
            else:
                p_arch = 0.15
            p_arch = max(0.0, min(1.0, p_arch))
            detail = "laya_http"
        else:
            p_arch, detail = await asyncio.to_thread(self._predict_laya_inprocess, probe, cfg.laya_model)

        tier = TierName.ARCHITECT_MOE if p_arch >= cfg.architect_prob_threshold else TierName.WORKER_FAST
        return RouteDecision(
            decided_tier=tier,
            executed_tier=tier,
            source=RoutingSource.SYSTEM1_LAYA,
            p_architect=round(p_arch, 4),
            reason=f"P(B)={p_arch:.3f} soglia={cfg.architect_prob_threshold:.2f} [{detail}]",
            router_latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def _classify_ollama(
        self,
        probe: str,
        cfg: System1Config,
        t0: float,
    ) -> RouteDecision:
        payload = {
            "model": cfg.model,
            "stream": False,
            "think": False,
            "keep_alive": cfg.keep_alive,
            "logprobs": True,
            "top_logprobs": 5,
            "options": {
                "temperature": 0.0,
                "num_predict": 1,
                "num_ctx": cfg.num_ctx,
                "num_gpu": cfg.num_gpu,
            },
            "messages": [
                {"role": "system", "content": _FIXED_SYSTEM_PROMPT},
                {"role": "user", "content": probe},
            ],
        }
        resp = await self._client.post(
            f"{cfg.base_url.rstrip('/')}/api/chat",
            json=payload,
            timeout=cfg.timeout_s,
        )
        resp.raise_for_status()
        p_arch, detail = self._extract_p_architect(resp.json())
        tier = TierName.ARCHITECT_MOE if p_arch >= cfg.architect_prob_threshold else TierName.WORKER_FAST
        return RouteDecision(
            decided_tier=tier,
            executed_tier=tier,
            source=RoutingSource.SYSTEM1_LOGPROB,
            p_architect=round(p_arch, 4),
            reason=f"P(B)={p_arch:.3f} soglia={cfg.architect_prob_threshold:.2f} [{detail}]",
            router_latency_ms=(time.perf_counter() - t0) * 1000,
        )

    async def classify(
        self,
        req: ChatCompletionRequest,
        cfg: System1Config,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        if not cfg.enabled:
            return RouteDecision(
                decided_tier=TierName.WORKER_FAST,
                executed_tier=TierName.WORKER_FAST,
                source=RoutingSource.FALLBACK_SAFE,
                reason="System 1 disabilitato",
                router_latency_ms=(time.perf_counter() - t0) * 1000,
            )

        probe = self.build_probe(req)
        try:
            if cfg.engine == System1Engine.LAYA:
                return await self._classify_laya(probe, cfg, t0)
            return await self._classify_ollama(probe, cfg, t0)
        except Exception as exc:
            logger.warning("System 1 (%s) fallback su worker_fast: %s", cfg.engine.value, exc)
            return RouteDecision(
                decided_tier=TierName.WORKER_FAST,
                executed_tier=TierName.WORKER_FAST,
                source=RoutingSource.FALLBACK_SAFE,
                reason=f"System 1 errore ({type(exc).__name__})",
                router_latency_ms=(time.perf_counter() - t0) * 1000,
            )
