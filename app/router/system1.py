from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.config import OutputBudgetConfig, RouterConfig, System1Config, System1Engine
from app.router.heuristics import apply_output_budget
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
    extract_message_text,
)
from app.state.session_store import TurnObservation

logger = logging.getLogger("sysrouter.system1")

# Prefisso costante per modalità opzionale Ollama 1-token
_FIXED_SYSTEM_PROMPT = (
    "Classificatore binario di routing per coding locale.\n"
    "Rispondi con UNA SOLA LETTERA senza spiegazioni:\n"
    "A = task esecutivo (CRUD, boilerplate, test unitari, fix locali, tool calling lineare, refactor 1-2 file).\n"
    "B = task profondo (architettura, concurrency/deadlock, audit sicurezza, refactor multi-file complesso, algoritmi difficili).\n"
    "Output ammesso: A oppure B."
)

# 4 domande tipizzate valutate da Laya in un singolo passaggio sullo stato del turno
LAYA_MULTI_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "routing_deep",
        "question": (
            "Does this Python/TypeScript/Web coding turn require deep architectural reasoning, "
            "concurrency/async debugging, multi-file redesign, or hard root-cause analysis?"
        ),
        "type": "yes_no",
    },
    {
        "id": "needs_tools",
        "question": (
            "Does this turn require calling filesystem, terminal, or code-editing tools "
            "(as opposed to a pure explanation, Q&A, or quick conceptual answer)?"
        ),
        "type": "yes_no",
    },
    {
        "id": "needs_heavy_pruning",
        "question": (
            "Is the conversation long/noisy with repetitive terminal or build logs where "
            "aggressive historical log pruning is safe and saves context?"
        ),
        "type": "yes_no",
    },
    {
        "id": "is_trivial",
        "question": (
            "Is this a short, trivial request (quick question, small typo/lint fix, tiny snippet, "
            "or simple confirmation) that needs only a concise answer without extended thinking?"
        ),
        "type": "yes_no",
    },
]

_DEEP_SIGNALS = re.compile(
    r"(?i)\b(async|race|deadlock|memory leak|refactor|architettur|design pattern|migrazion|security|auth|"
    r"state management|hydration|circular|concurrency|performance|bottleneck|websocket|distributed|cache invalidation)\b"
)
_TRIVIAL_SIGNALS = re.compile(
    r"(?i)^(cosa fa|spiega|explain|che cos'è|what is|come si|how do i|rinomina|rename|fix typo|"
    r"aggiungi commento|add docstring|formatta|lint|ok|grazie|thanks|si|sì|procedi)\b"
)
_ACTION_TOOL_SIGNALS = re.compile(
    r"(?i)\b(modifica|edita|crea file|scrivi|esegui|lancia|run|pytest|npm|pnpm|yarn|tsc|eslint|"
    r"cerca nel repo|leggi|apri|fixa|correggi il file|implementa|aggiorna|refactor|install)\b"
)


@dataclass
class MultiHeadScores:
    p_deep: float
    p_needs_tools: float
    p_heavy_pruning: float
    p_trivial: float
    abstained: bool
    detail: str
    source: RoutingSource


class System1Classifier:
    """
    Motore decisionale System 1 (0 MB VRAM, 100% CPU):
    - Primario: Laya puro su CPU (convaiinnovations/laya multilingua o checkpoint addestrato locale)
      con 4 teste decisionali tipizzate in un solo passaggio + policy a 3 zone Anti-Swap VRAM.
    - Opzionale: endpoint HTTP Laya oppure Ollama 1-token logprobs.
    - Safety fallback: scorer locale deterministico a costo zero se `laya` non è ancora installato.
    """

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._laya_agent: Any = None
        self._laya_loaded_id: str | None = None

    def reset_cached_model(self) -> None:
        """Forza il ricaricamento del checkpoint Laya al prossimo turno (usato su /v1/admin/reload)."""
        self._laya_agent = None
        self._laya_loaded_id = None

    def build_probe(self, req: ChatCompletionRequest) -> str:
        """Estrae uno snippet compatto degli ultimi 3 messaggi per classificazione e training."""
        snippets: list[str] = []
        for msg in req.messages[-3:]:
            kind = classify_message(msg)
            text = extract_message_text(msg).strip()
            if len(text) > 450:
                text = f"{text[:280]} ... {text[-140:]}"
            snippets.append(f"[{kind.value}] {text}")
        return f"turns={len(req.messages)} tools={len(req.tools or [])}\n" + "\n".join(snippets)

    def _parse_yes_prob(self, item: Any, default: float = 0.5) -> tuple[float, bool]:
        """Estrae (p_yes, abstained) da un singolo risultato tipizzato di Laya."""
        if not isinstance(item, dict):
            return default, False
        abstained = bool(item.get("abstained") or str(item.get("answer", "")).lower() == "abstain")
        probs = item.get("probabilities") or item.get("probs") or {}
        if isinstance(probs, dict):
            for key in ("yes", "true", "architect_moe", "b", "1"):
                if key in probs:
                    return max(0.0, min(1.0, float(probs[key]))), abstained
        if "probability" in item:
            raw_p = max(0.0, min(1.0, float(item["probability"])))
            ans = str(item.get("answer", "")).lower()
            p_yes = raw_p if ans in ("yes", "true", "b", "architect", "architect_moe") else 1.0 - raw_p
            return p_yes, abstained
        return default, abstained

    def _load_laya_agent(self, cfg: System1Config) -> tuple[Any, str]:
        ckpt = Path(cfg.laya_checkpoint_path) if cfg.laya_checkpoint_path else None
        target_id = str(ckpt) if (ckpt and ckpt.exists()) else f"{cfg.laya_model}:{cfg.laya_variant}"

        if self._laya_agent is not None and self._laya_loaded_id == target_id:
            return self._laya_agent, target_id

        import laya  # type: ignore[import-not-found]

        if ckpt and ckpt.exists():
            logger.info("Caricamento checkpoint Laya addestrato locale su CPU: %s", ckpt)
            self._laya_agent = laya.Agent(model=str(ckpt), device=cfg.laya_device)
        else:
            logger.info("Caricamento modello Laya base su CPU: %s (%s)", cfg.laya_model, cfg.laya_variant)
            try:
                self._laya_agent = laya.Agent(model=cfg.laya_model, variant=cfg.laya_variant, device=cfg.laya_device)
            except TypeError:
                self._laya_agent = laya.Agent(model=cfg.laya_model)

        self._laya_loaded_id = target_id
        return self._laya_agent, target_id

    def _predict_laya_inprocess(self, probe: str, cfg: System1Config) -> MultiHeadScores:
        agent, loaded_id = self._load_laya_agent(cfg)
        raw_results = agent.predict(state=probe, questions=LAYA_MULTI_QUESTIONS)
        items = raw_results if isinstance(raw_results, list) else [raw_results]

        p_deep, abs_deep = self._parse_yes_prob(items[0] if len(items) > 0 else {}, default=0.5)
        p_tools, _ = self._parse_yes_prob(items[1] if len(items) > 1 else {}, default=0.7)
        p_prune, _ = self._parse_yes_prob(items[2] if len(items) > 2 else {}, default=0.3)
        p_trivial, _ = self._parse_yes_prob(items[3] if len(items) > 3 else {}, default=0.3)

        abstained = abs_deep or (abs(p_deep - 0.5) <= cfg.abstain_margin)
        return MultiHeadScores(
            p_deep=p_deep,
            p_needs_tools=p_tools,
            p_heavy_pruning=p_prune,
            p_trivial=p_trivial,
            abstained=abstained,
            detail=f"laya_cpu({Path(loaded_id).name})",
            source=RoutingSource.SYSTEM1_LAYA,
        )

    async def _predict_laya_http(self, probe: str, cfg: System1Config) -> MultiHeadScores:
        assert cfg.laya_endpoint is not None
        resp = await self._client.post(
            cfg.laya_endpoint,
            json={"state": probe, "questions": LAYA_MULTI_QUESTIONS},
            timeout=cfg.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()

        # Supporta risposta multi-head {"results": [...]} o risposta compatibile singola {"probabilities": {...}}
        if isinstance(data.get("results"), list) and data["results"]:
            items = data["results"]
            p_deep, abs_deep = self._parse_yes_prob(items[0], default=0.5)
            p_tools, _ = self._parse_yes_prob(items[1] if len(items) > 1 else {}, default=0.7)
            p_prune, _ = self._parse_yes_prob(items[2] if len(items) > 2 else {}, default=0.3)
            p_trivial, _ = self._parse_yes_prob(items[3] if len(items) > 3 else {}, default=0.3)
        else:
            probs = data.get("probabilities") or {}
            if "architect_moe" in probs:
                p_deep = float(probs["architect_moe"])
            elif "yes" in probs:
                p_deep = float(probs["yes"])
            elif "p_architect" in data:
                p_deep = float(data["p_architect"])
            else:
                p_deep = 0.5
            abs_deep = bool(data.get("abstained", False))
            p_tools = float(data.get("p_needs_tools", 0.7))
            p_prune = float(data.get("p_heavy_pruning", 0.3))
            p_trivial = float(data.get("p_trivial", max(0.0, 1.0 - p_deep)))

        abstained = abs_deep or (abs(p_deep - 0.5) <= cfg.abstain_margin)
        return MultiHeadScores(
            p_deep=max(0.0, min(1.0, p_deep)),
            p_needs_tools=max(0.0, min(1.0, p_tools)),
            p_heavy_pruning=max(0.0, min(1.0, p_prune)),
            p_trivial=max(0.0, min(1.0, p_trivial)),
            abstained=abstained,
            detail="laya_http",
            source=RoutingSource.SYSTEM1_LAYA,
        )

    def _predict_local_fallback(self, req: ChatCompletionRequest, cfg: System1Config) -> MultiHeadScores:
        """
        Scorer deterministico leggero usato SOLO se il pacchetto `laya` non è installato
        o l'endpoint non risponde: mantiene comunque attive le 4 teste a costo ~0 ms.
        """
        last_text = extract_message_text(req.messages[-1]).strip() if req.messages else ""
        turns = len(req.messages)
        deep_hits = len(_DEEP_SIGNALS.findall(last_text))
        trivial_hit = bool(_TRIVIAL_SIGNALS.search(last_text)) and len(last_text) < 160
        action_hit = bool(_ACTION_TOOL_SIGNALS.search(last_text))

        p_deep = min(0.92, 0.18 + 0.28 * deep_hits + (0.12 if len(last_text) > 500 else 0.0))
        if trivial_hit and deep_hits == 0:
            p_deep = 0.10

        p_trivial = 0.82 if (trivial_hit and deep_hits == 0) else (0.15 if deep_hits > 0 or len(last_text) > 220 else 0.40)
        p_tools = 0.85 if (action_hit or turns > 3) else (0.15 if trivial_hit else 0.65)
        p_prune = 0.80 if turns >= 14 else (0.45 if turns >= 8 else 0.15)
        abstained = abs(p_deep - 0.5) <= cfg.abstain_margin

        return MultiHeadScores(
            p_deep=p_deep,
            p_needs_tools=p_tools,
            p_heavy_pruning=p_prune,
            p_trivial=p_trivial,
            abstained=abstained,
            detail="local_feature_fallback(install laya)",
            source=RoutingSource.SYSTEM1_FALLBACK_LOCAL,
        )

    def _extract_p_architect_ollama(self, data: dict[str, Any]) -> tuple[float, str]:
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
            m = max(lp_a, lp_b)
            ea, eb = math.exp(lp_a - m), math.exp(lp_b - m)
            return eb / (ea + eb), f"logprobs(A={lp_a:.2f},B={lp_b:.2f})"
        if lp_b is not None:
            return min(1.0, math.exp(lp_b)), f"logprob(B={lp_b:.2f})"
        if lp_a is not None:
            return max(0.0, 1.0 - math.exp(lp_a)), f"logprob(A={lp_a:.2f})"
        if token_text == "B":
            return 0.85, "token=B"
        return 0.15, f"token={token_text or 'empty'}"

    async def _predict_ollama(self, probe: str, req: ChatCompletionRequest, cfg: System1Config) -> MultiHeadScores:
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
                {"role": "user", "content": probe + "\nClasse:"},
            ],
        }
        resp = await self._client.post(
            f"{cfg.base_url.rstrip('/')}/api/chat",
            json=payload,
            timeout=cfg.timeout_s,
        )
        resp.raise_for_status()
        p_deep, detail = self._extract_p_architect_ollama(resp.json())
        heur = self._predict_local_fallback(req, cfg)
        return MultiHeadScores(
            p_deep=p_deep,
            p_needs_tools=heur.p_needs_tools,
            p_heavy_pruning=heur.p_heavy_pruning,
            p_trivial=heur.p_trivial if p_deep < cfg.worker_direct_max_prob else 0.1,
            abstained=abs(p_deep - 0.5) <= cfg.abstain_margin,
            detail=detail,
            source=RoutingSource.SYSTEM1_LOGPROB,
        )

    def _scores_to_decision(
        self,
        scores: MultiHeadScores,
        cfg: System1Config,
        output_budget: OutputBudgetConfig,
        obs: TurnObservation | None,
        consult_enabled: bool,
        t0: float,
    ) -> RouteDecision:
        """
        Policy a 3 zone Anti-Swap VRAM (tarata per GPU 12 GB + 32 GB RAM):
        - Zona 1 (P < 0.50 e non astenuto): Worker diretto (thinking OFF, cap Trivial o Standard).
        - Zona 2 (0.50 <= P < 0.75 oppure astensione): Worker con thinking breve (0 VRAM swap!).
        - Zona 3 (P >= 0.75): Consulto MoE prima (3.6k tok -> 450 tok), Full Architect solo dopo
          max_consults_before_escalate consulti già effettuati o se consulto disabilitato.
        """
        total_consults = obs.total_consults if obs else 0

        if scores.p_deep >= cfg.architect_prob_threshold and not scores.abstained:
            use_consult = (
                consult_enabled
                and cfg.consult_before_escalate
                and total_consults < cfg.max_consults_before_escalate
            )
            if use_consult:
                decided_tier = TierName.ARCHITECT_MOE
                executed_tier = TierName.WORKER_FAST
                mode = ExecutionMode.CONSULT_THEN_WORKER
                complexity = ComplexityClass.WORKER_THINK
                zone_note = "Z3:Consulto"
            else:
                decided_tier = TierName.ARCHITECT_MOE
                executed_tier = TierName.ARCHITECT_MOE
                mode = ExecutionMode.DIRECT
                complexity = ComplexityClass.DEEP
                zone_note = "Z3:Architect"
        elif scores.p_deep >= cfg.worker_direct_max_prob or scores.abstained:
            decided_tier = TierName.WORKER_FAST
            executed_tier = TierName.WORKER_FAST
            mode = ExecutionMode.DIRECT
            complexity = ComplexityClass.WORKER_THINK
            zone_note = "Z2:WorkerThink(abstain)" if scores.abstained else "Z2:WorkerThink"
        else:
            decided_tier = TierName.WORKER_FAST
            executed_tier = TierName.WORKER_FAST
            mode = ExecutionMode.DIRECT
            complexity = (
                ComplexityClass.TRIVIAL
                if scores.p_trivial >= cfg.trivial_prob_threshold
                else ComplexityClass.STANDARD
            )
            zone_note = "Z1:Trivial" if complexity == ComplexityClass.TRIVIAL else "Z1:Standard"

        # Testa #2: Profilo Tool (NONE / CORE / FULL)
        if scores.p_needs_tools < (1.0 - cfg.tool_trim_prob_threshold) and complexity in (
            ComplexityClass.TRIVIAL,
            ComplexityClass.STANDARD,
        ):
            tool_profile = ToolProfile.NONE
        elif decided_tier == TierName.ARCHITECT_MOE and mode == ExecutionMode.DIRECT:
            tool_profile = ToolProfile.FULL
        else:
            tool_profile = ToolProfile.CORE

        # Testa #3: Livello Pruning (MINIMAL / EPOCH_STANDARD / AGGRESSIVE)
        if scores.p_heavy_pruning >= cfg.aggressive_prune_prob_threshold:
            pruning_level = PruningLevel.AGGRESSIVE
        elif complexity == ComplexityClass.DEEP:
            pruning_level = PruningLevel.MINIMAL
        else:
            pruning_level = PruningLevel.EPOCH_STANDARD

        decision = RouteDecision(
            decided_tier=decided_tier,
            executed_tier=executed_tier,
            mode=mode,
            source=scores.source,
            p_architect=round(scores.p_deep, 4),
            reason=(
                f"{zone_note} P={scores.p_deep:.2f} tools={tool_profile.value} "
                f"prune={pruning_level.value} [{scores.detail}]"
            ),
            router_latency_ms=(time.perf_counter() - t0) * 1000,
            complexity=complexity,
            tool_profile=tool_profile,
            pruning_level=pruning_level,
            abstained=scores.abstained,
        )
        return apply_output_budget(decision, output_budget)

    async def classify(
        self,
        req: ChatCompletionRequest,
        cfg: System1Config | RouterConfig,
        obs: TurnObservation | None = None,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        if isinstance(cfg, RouterConfig):
            s1_cfg = cfg.system1
            output_budget = cfg.output_budget
            consult_enabled = cfg.consult.enabled
        else:
            s1_cfg = cfg
            output_budget = OutputBudgetConfig()
            consult_enabled = True

        if not s1_cfg.enabled:
            dec = RouteDecision(
                decided_tier=TierName.WORKER_FAST,
                executed_tier=TierName.WORKER_FAST,
                source=RoutingSource.FALLBACK_SAFE,
                reason="System 1 disabilitato",
                router_latency_ms=(time.perf_counter() - t0) * 1000,
                complexity=ComplexityClass.STANDARD,
                tool_profile=ToolProfile.CORE,
            )
            return apply_output_budget(dec, output_budget)

        probe = self.build_probe(req)
        try:
            if s1_cfg.engine == System1Engine.LAYA:
                if s1_cfg.laya_endpoint:
                    scores = await self._predict_laya_http(probe, s1_cfg)
                else:
                    scores = await asyncio.to_thread(self._predict_laya_inprocess, probe, s1_cfg)
            else:
                scores = await self._predict_ollama(probe, req, s1_cfg)
        except Exception as exc:
            logger.warning("System 1 (%s) fallback locale: %s", s1_cfg.engine.value, exc)
            scores = self._predict_local_fallback(req, s1_cfg)

        return self._scores_to_decision(scores, s1_cfg, output_budget, obs, consult_enabled, t0)
