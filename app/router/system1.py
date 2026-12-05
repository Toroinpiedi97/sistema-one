from __future__ import annotations

import asyncio
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from app.config import OutputBudgetConfig, RouterConfig, RoutingMode, System1Config, System1Engine, ThinkingBudgetConfig
from app.router.heuristics import apply_output_budget
from app.router.inspector import classify_message
from app.router.unified_rules import ProbeContext, format_probe_header, strip_routing_directives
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

logger = logging.getLogger("sysrouter.system1")

_FIXED_SYSTEM_PROMPT = (
    "Classificatore binario di routing per coding locale.\n"
    "Rispondi con UNA SOLA LETTERA senza spiegazioni:\n"
    "A = task esecutivo (CRUD, boilerplate, test unitari, fix locali, tool calling lineare, refactor 1-2 file).\n"
    "B = task profondo (architettura, concurrency/deadlock, audit sicurezza, refactor multi-file complesso, algoritmi difficili).\n"
    "Output ammesso: A oppure B."
)

LAYA_EFFORT_QUESTIONS: dict[str, dict[str, Any]] = {
    "effort_level": {
        "type": "choice",
        "instructions": (
            "Classify the reasoning effort required for this local software engineering turn "
            "into trivial, standard, or deep."
        ),
        "criteria": {
            "trivial": (
                "Short factual Q&A, quick syntax check, small typo/rename/lint fix, "
                "or simple confirmation needing no extended thinking."
            ),
            "standard": (
                "Targeted bug fix, single function or endpoint edit, unit test, "
                "or routine coding iteration with tools."
            ),
            "deep": (
                "Multi-file refactoring, architectural design, concurrency/async/deadlock "
                "or memory-leak debugging, security audit, or complex root-cause analysis."
            ),
        },
    }
}

LAYA_ERROR_SEVERITY_QUESTIONS: dict[str, dict[str, Any]] = {
    "error_severity": {
        "type": "noul",
        "instructions": (
            "Is this tool error a structural, architectural, concurrency, or blocking failure "
            "that requires deep root-cause reasoning rather than a simple syntax or local fix?"
        ),
        "criteria": {
            "true": (
                "Structural or blocking failure: deadlock, race condition, memory leak, "
                "state corruption, circular dependency, or repeated failing root cause."
            ),
            "false": (
                "Local or simple error: typo, syntax error, missing import, lint warning, "
                "or straightforward single-line fix."
            ),
        },
    }
}

_EFFORT_FROM_STR: dict[str, ComplexityClass] = {
    "trivial": ComplexityClass.TRIVIAL,
    "standard": ComplexityClass.STANDARD,
    "deep": ComplexityClass.DEEP,
}
_DEEP_SIGNALS = re.compile(
    r"(?i)\b(async|race|deadlock|memory leak|refactor|architettur|design pattern|migrazion|security|auth|"
    r"state management|hydration|circular|concurrency|performance|bottleneck|websocket|distributed|cache invalidation)\b"
)
_TRIVIAL_SIGNALS = re.compile(
    r"(?i)^(cosa fa|spiega|spiegami|explain|che cos'[eè]|what is|come si|how do i|rinomina|rename|fix typo|"
    r"aggiungi commento|add docstring|formatta|lint|ok|grazie|thanks|si|sì|procedi)\b"
)
_STRUCTURAL_ERR_SIGNALS = re.compile(
    r"(?i)\b(deadlock|race condition|memory leak|oom|out of memory|segmentation fault|panic:|"
    r"circular|hydration|timeout|corrupt|recursionerror)\b"
)


@dataclass(frozen=True)
class System1Scores:
    """Contratto tipizzato unico per Laya (choice/noul), HTTP, Ollama e regex_fallback."""

    head: str
    effort_level: ComplexityClass
    probabilities: dict[str, float]
    raw_probabilities: dict[str, float]
    raw_logits: dict[str, float] | None
    error_severity_prob: float | None
    abstained: bool
    backend: str
    detail: str
    source: RoutingSource


def apply_temperature_scaling(probs: dict[str, float], temperature: float) -> dict[str, float]:
    """Applica temperature scaling p_i^(1/T) rinormalizzato quando non è attiva calibrazione nativa."""
    if not probs:
        return {}
    clean = {k: max(1e-9, min(1.0, float(v))) for k, v in probs.items()}
    if temperature <= 0.0 or abs(temperature - 1.0) < 1e-6:
        total = sum(clean.values()) or 1.0
        return {k: round(v / total, 6) for k, v in clean.items()}
    inv_t = 1.0 / temperature
    scaled = {k: math.pow(v, inv_t) for k, v in clean.items()}
    total = sum(scaled.values()) or 1.0
    return {k: round(v / total, 6) for k, v in scaled.items()}


def apply_safe_bump(
    effort: ComplexityClass,
    probs: dict[str, float],
    abstain_margin: float,
    native_abstain: bool = False,
) -> tuple[ComplexityClass, bool]:
    """Safe Bump (+1) se p1 - p2 <= abstain_margin o astensione esplicita: trivial->standard->deep."""
    ordered = sorted(probs.values(), reverse=True)
    margin = (ordered[0] - ordered[1]) if len(ordered) >= 2 else 1.0
    if not (native_abstain or margin <= abstain_margin):
        return effort, False
    if effort == ComplexityClass.TRIVIAL:
        return ComplexityClass.STANDARD, True
    return ComplexityClass.DEEP, True


def _parse_effort_answer(
    ans: dict[str, Any],
    cfg: System1Config,
    detail: str,
    *,
    raw_logits: dict[str, float] | None = None,
    has_native_calibration: bool = False,
) -> System1Scores:
    raw_probs_in = ans.get("probabilities")
    if not isinstance(raw_probs_in, dict) or not raw_probs_in:
        raise RuntimeError(f"Risposta Laya 'effort_level' priva di probabilities valide: {ans!r}")

    raw_probs = {
        key: max(0.0, min(1.0, float(raw_probs_in.get(key, 0.0))))
        for key in ("trivial", "standard", "deep")
    }
    temp = 1.0 if has_native_calibration else cfg.temperature_effort
    cal_probs = apply_temperature_scaling(raw_probs, temp)
    winner_key = max(cal_probs.items(), key=lambda kv: kv[1])[0]
    base_effort = _EFFORT_FROM_STR.get(winner_key, ComplexityClass.STANDARD)
    native_abstain = bool(ans.get("abstain") or ans.get("abstained") or ans.get("low_confidence"))
    final_effort, abstained = apply_safe_bump(base_effort, cal_probs, cfg.abstain_margin, native_abstain)

    return System1Scores(
        head="effort_level",
        effort_level=final_effort,
        probabilities=cal_probs,
        raw_probabilities=raw_probs,
        raw_logits=raw_logits,
        error_severity_prob=None,
        abstained=abstained,
        backend="laya",
        detail=detail,
        source=RoutingSource.SYSTEM1_LAYA,
    )


def _parse_error_severity_answer(
    ans: dict[str, Any],
    cfg: System1Config,
    detail: str,
    *,
    raw_logits: dict[str, float] | None = None,
    has_native_calibration: bool = False,
) -> System1Scores:
    if "noul" not in ans:
        raise RuntimeError(f"Risposta Laya 'error_severity' priva del campo 'noul': {ans!r}")
    p_true_raw = max(0.0, min(1.0, float(ans["noul"])))
    raw_probs = {"false": round(1.0 - p_true_raw, 6), "true": round(p_true_raw, 6)}
    temp = 1.0 if has_native_calibration else cfg.temperature_error_severity
    cal_probs = apply_temperature_scaling(raw_probs, temp)
    p_true = cal_probs["true"]
    native_abstain = bool(ans.get("abstain") or ans.get("abstained") or ans.get("low_confidence"))
    abstained = native_abstain or (abs(p_true - 0.5) <= cfg.abstain_margin)
    effort = (
        ComplexityClass.DEEP
        if (p_true >= cfg.error_severity_threshold or abstained)
        else ComplexityClass.STANDARD
    )
    return System1Scores(
        head="error_severity",
        effort_level=effort,
        probabilities=cal_probs,
        raw_probabilities=raw_probs,
        raw_logits=raw_logits,
        error_severity_prob=round(p_true, 4),
        abstained=abstained,
        backend="laya",
        detail=detail,
        source=RoutingSource.SYSTEM1_LAYA,
    )


def _run_agent_single_pass(
    agent: Any,
    probe: str,
    questions: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, float] | None]:
    """
    Esegue UN SOLO forward pass su laya.Agent estraendo sia `answers` sia `raw_logits` pre-temperatura.
    Sui mock/agent custom privi di `_encode_state`/`_forward`/`_decode_answers` usa `agent.predict()`.
    """
    has_internals = all(
        hasattr(agent, attr) for attr in ("_to_internal", "_encode_state", "_forward", "_decode_answers", "tok")
    )
    if not has_internals:
        res = agent.predict(state=probe, questions=questions)
        if not isinstance(res, dict) or not isinstance(res.get("answers"), dict):
            raise RuntimeError(f"Output inatteso da laya.Agent.predict: {type(res).__name__}")
        return res["answers"], None

    import torch  # type: ignore[import-not-found]
    from laya.agent import _option_logits  # type: ignore[import-not-found]
    from laya.common import collate_items  # type: ignore[import-not-found]

    ids = list(questions.keys())
    internal = {qid: agent._to_internal(qdef) for qid, qdef in questions.items()}
    items = agent._encode_state(probe, ids, internal)
    if not items or not ids:
        raise RuntimeError("laya._encode_state non ha prodotto item validi")
    batch = collate_items([items], agent.tok.pad_token_id)
    with torch.no_grad():
        logits, act = agent._forward(batch)
    answers = agent._decode_answers(logits, act, items, ids, internal, 0)
    raw_rows = _option_logits(logits, items, 0)
    q = internal[ids[0]]
    row = raw_rows[0]
    if q["t"] == "choice":
        raw_logits = {str(k): round(float(v), 5) for k, v in zip(list(q["crit"].keys()), row)}
    else:
        raw_logits = {"false": round(float(row[0]), 5), "true": round(float(row[1]), 5)}
    return answers, raw_logits


def _scores_payload(scores: System1Scores) -> dict[str, Any]:
    return {
        "head": scores.head,
        "effort_level": scores.effort_level.value,
        "probabilities": scores.probabilities,
        "raw_probabilities": scores.raw_probabilities,
        "raw_logits": scores.raw_logits,
        "error_severity_prob": scores.error_severity_prob,
        "abstained": scores.abstained,
    }


class System1Classifier:
    """
    Motore decisionale System 1 (0 MB VRAM, 100% CPU, thread-safe):
    - Primario: laya==0.5.12 encoder classico multilingua (mmBERT-base, subfolder='multilingual', vegaml=False)
      con 2 teste tipizzate: effort_level (choice) e error_severity (noul).
    - Opzionale: endpoint HTTP Laya oppure Ollama 1-token logprobs.
    - Fallback esplicito: regex_fallback (MAI silenzioso: logga ERROR e aggiorna stato/telemetria).
    """

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client
        self._load_lock = threading.Lock()
        self._torch_threads_set = False
        self._laya_agent: Any = None
        self._laya_loaded_id: str | None = None
        self._has_native_calibration = False
        self._last_backend: str = "uninitialized"
        self._last_error: str | None = None
        self._fallback_count: int = 0

    def reset_cached_model(self) -> None:
        """Forza il ricaricamento thread-safe del checkpoint Laya al prossimo turno o warmup."""
        with self._load_lock:
            self._laya_agent = None
            self._laya_loaded_id = None
            self._has_native_calibration = False
            self._last_error = None

    def get_status(self, *, enabled: bool | None = None) -> dict[str, Any]:
        """Espone stato e salute del classificatore per /health e /v1/admin/calibration."""
        backend = "disabled" if enabled is False else self._last_backend
        return {
            "system1_backend": backend,
            "system1_loaded_id": self._laya_loaded_id,
            "system1_fallback_count": self._fallback_count,
            "system1_last_error": self._last_error,
        }

    def build_probe(self, req: ChatCompletionRequest, ctx: ProbeContext | None = None) -> str:
        """Costruisce il probe strutturato (header compatto + ultimi 3 messaggi) strippando tag @override."""
        snippets: list[str] = []
        for msg in req.messages[-3:]:
            kind = classify_message(msg)
            raw_text = extract_message_text(msg).strip()
            text = strip_routing_directives(raw_text) if kind == TurnKind.HUMAN_USER else raw_text
            if len(text) > 450:
                text = f"{text[:280]} ... {text[-140:]}"
            snippets.append(f"[{kind.value}] {text}")
        header = (
            format_probe_header(ctx)
            if ctx is not None
            else f"[turn={len(req.messages)} ctx=0% tools={len(req.tools or [])} err_streak=0 files=0 code_blocks=0 last_effort=none]"
        )
        return header + "\n" + "\n".join(snippets)

    def _configure_cpu_threads_once(self, cfg: System1Config) -> None:
        if self._torch_threads_set or cfg.laya_device != "cpu" or cfg.laya_cpu_threads <= 0:
            return
        try:
            import torch  # type: ignore[import-not-found]

            torch.set_num_threads(cfg.laya_cpu_threads)
            self._torch_threads_set = True
        except Exception:
            pass

    def _load_laya_agent(self, cfg: System1Config) -> tuple[Any, str]:
        ckpt = Path(cfg.laya_checkpoint_path) if cfg.laya_checkpoint_path else None
        cal = Path(cfg.laya_calibration_path) if cfg.laya_calibration_path else None
        has_local_ckpt = bool(ckpt and ckpt.exists() and (ckpt / "rl_agent_config.json").exists())
        cal_arg = str(cal) if (cal and cal.exists()) else None
        target_id = f"{ckpt if has_local_ckpt else f'{cfg.laya_model}/{cfg.laya_subfolder}'}|cal={cal_arg or 'none'}"

        if self._laya_agent is not None and self._laya_loaded_id == target_id:
            return self._laya_agent, target_id

        with self._load_lock:
            if self._laya_agent is not None and self._laya_loaded_id == target_id:
                return self._laya_agent, target_id

            os.environ.setdefault("USE_TF", "0")
            import laya  # type: ignore[import-not-found]

            self._configure_cpu_threads_once(cfg)
            loader = getattr(laya, "load", laya.Agent)
            kwargs: dict[str, Any] = {"device": cfg.laya_device, "vegaml": False}
            if cal_arg is not None:
                kwargs["calibration"] = cal_arg

            if has_local_ckpt and ckpt is not None:
                logger.info("Caricamento checkpoint Laya locale su %s: %s", cfg.laya_device, ckpt)
                self._laya_agent = loader(str(ckpt), **kwargs)
            else:
                logger.info(
                    "Caricamento encoder Laya multilingua su %s: %s (subfolder=%s)",
                    cfg.laya_device,
                    cfg.laya_model,
                    cfg.laya_subfolder,
                )
                self._laya_agent = loader(cfg.laya_model, subfolder=cfg.laya_subfolder, **kwargs)

            self._laya_loaded_id = target_id
            self._has_native_calibration = cal_arg is not None or has_local_ckpt
            self._last_backend = "laya"
            self._last_error = None
            return self._laya_agent, target_id

    async def warmup(self, cfg: System1Config) -> bool:
        """Precarica Laya su CPU all'avvio/reload così il primo turno utente non paga 5-15s di cold load."""
        if not cfg.enabled or cfg.engine != System1Engine.LAYA or cfg.laya_endpoint or not cfg.laya_warmup_on_start:
            return False
        try:
            await asyncio.to_thread(self._load_laya_agent, cfg)
            return True
        except Exception as exc:
            self._fallback_count += 1
            self._last_backend = "regex_fallback"
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("Warmup Laya su CPU fallito — fallback attivo su regex_fallback: %s", exc, exc_info=True)
            return False

    def _predict_laya_inprocess(
        self,
        probe: str,
        is_tool_error: bool,
        cfg: System1Config,
    ) -> System1Scores:
        agent, loaded_id = self._load_laya_agent(cfg)
        questions = LAYA_ERROR_SEVERITY_QUESTIONS if is_tool_error else LAYA_EFFORT_QUESTIONS
        answers, raw_logits = _run_agent_single_pass(agent, probe, questions)
        detail = f"laya_cpu({Path(loaded_id.split('|', 1)[0]).name})"
        if is_tool_error:
            return _parse_error_severity_answer(
                answers.get("error_severity", {}),
                cfg,
                detail,
                raw_logits=raw_logits,
                has_native_calibration=self._has_native_calibration,
            )
        return _parse_effort_answer(
            answers.get("effort_level", {}),
            cfg,
            detail,
            raw_logits=raw_logits,
            has_native_calibration=self._has_native_calibration,
        )

    async def _predict_laya_http(
        self,
        probe: str,
        is_tool_error: bool,
        cfg: System1Config,
    ) -> System1Scores:
        assert cfg.laya_endpoint is not None
        questions = LAYA_ERROR_SEVERITY_QUESTIONS if is_tool_error else LAYA_EFFORT_QUESTIONS
        resp = await self._client.post(
            cfg.laya_endpoint,
            json={"state": probe, "questions": questions},
            timeout=cfg.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise RuntimeError(f"Risposta HTTP Laya priva del blocco 'answers': {data!r}")
        answers = data["answers"]
        if is_tool_error:
            return _parse_error_severity_answer(answers.get("error_severity", {}), cfg, "laya_http")
        return _parse_effort_answer(answers.get("effort_level", {}), cfg, "laya_http")

    def _predict_local_fallback(
        self,
        req: ChatCompletionRequest,
        is_tool_error: bool,
        cfg: System1Config,
        err_note: str = "fallback",
    ) -> System1Scores:
        """Fallback deterministico esplicito (`regex_fallback`), MAI silenzioso."""
        last_text = extract_message_text(req.messages[-1]).strip() if req.messages else ""
        if is_tool_error:
            severe = bool(_STRUCTURAL_ERR_SIGNALS.search(last_text)) or len(last_text) > 700
            p_true = 0.82 if severe else 0.24
            probs = {"false": round(1.0 - p_true, 4), "true": p_true}
            effort = ComplexityClass.DEEP if p_true >= cfg.error_severity_threshold else ComplexityClass.STANDARD
            return System1Scores(
                head="error_severity",
                effort_level=effort,
                probabilities=probs,
                raw_probabilities=probs,
                raw_logits=None,
                error_severity_prob=p_true,
                abstained=False,
                backend="regex_fallback",
                detail=f"regex_fallback({err_note})",
                source=RoutingSource.SYSTEM1_FALLBACK_LOCAL,
            )

        deep_hits = len(_DEEP_SIGNALS.findall(last_text))
        trivial_hit = bool(_TRIVIAL_SIGNALS.search(last_text)) and len(last_text) < 180 and deep_hits == 0
        if deep_hits >= 1 or len(last_text) > 650:
            raw_probs, base_effort = {"trivial": 0.05, "standard": 0.20, "deep": 0.75}, ComplexityClass.DEEP
        elif trivial_hit:
            raw_probs, base_effort = {"trivial": 0.78, "standard": 0.18, "deep": 0.04}, ComplexityClass.TRIVIAL
        else:
            raw_probs, base_effort = {"trivial": 0.18, "standard": 0.64, "deep": 0.18}, ComplexityClass.STANDARD

        final_effort, abstained = apply_safe_bump(base_effort, raw_probs, cfg.abstain_margin)
        return System1Scores(
            head="effort_level",
            effort_level=final_effort,
            probabilities=raw_probs,
            raw_probabilities=raw_probs,
            raw_logits=None,
            error_severity_prob=None,
            abstained=abstained,
            backend="regex_fallback",
            detail=f"regex_fallback({err_note})",
            source=RoutingSource.SYSTEM1_FALLBACK_LOCAL,
        )

    def _extract_p_architect_ollama(self, data: dict[str, Any]) -> tuple[float, str]:
        token_text = str(data.get("message", {}).get("content", "")).strip().upper()[:1]
        logprobs_list = data.get("logprobs") or []
        lp_a: float | None = None
        lp_b: float | None = None
        if isinstance(logprobs_list, list) and logprobs_list:
            first = logprobs_list[0]
            for cand in first.get("top_logprobs") or [first]:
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
        return (0.85, "token=B") if token_text == "B" else (0.15, f"token={token_text or 'empty'}")

    async def _predict_ollama(self, probe: str, cfg: System1Config) -> System1Scores:
        payload = {
            "model": cfg.model,
            "stream": False,
            "think": False,
            "keep_alive": cfg.keep_alive,
            "logprobs": True,
            "top_logprobs": 5,
            "options": {"temperature": 0.0, "num_predict": 1, "num_ctx": cfg.num_ctx, "num_gpu": cfg.num_gpu},
            "messages": [
                {"role": "system", "content": _FIXED_SYSTEM_PROMPT},
                {"role": "user", "content": probe + "\nClasse:"},
            ],
        }
        resp = await self._client.post(f"{cfg.base_url.rstrip('/')}/api/chat", json=payload, timeout=cfg.timeout_s)
        resp.raise_for_status()
        p_deep, detail = self._extract_p_architect_ollama(resp.json())
        p_triv = round(max(0.0, (1.0 - p_deep) * 0.4), 4)
        p_std = round(max(0.0, 1.0 - p_deep - p_triv), 4)
        probs = {"trivial": p_triv, "standard": p_std, "deep": round(p_deep, 4)}
        base = (
            ComplexityClass.DEEP
            if p_deep >= cfg.architect_prob_threshold
            else (ComplexityClass.TRIVIAL if p_triv >= cfg.trivial_prob_threshold else ComplexityClass.STANDARD)
        )
        final_effort, abstained = apply_safe_bump(base, probs, cfg.abstain_margin, abs(p_deep - 0.5) <= cfg.abstain_margin)
        return System1Scores(
            head="effort_level",
            effort_level=final_effort,
            probabilities=probs,
            raw_probabilities=probs,
            raw_logits=None,
            error_severity_prob=None,
            abstained=abstained,
            backend="ollama_logprobs",
            detail=detail,
            source=RoutingSource.SYSTEM1_LOGPROB,
        )

    def _scores_to_unified_decision(
        self,
        scores: System1Scores,
        output_budget: OutputBudgetConfig,
        thinking_budget: ThinkingBudgetConfig,
        obs: TurnObservation | None,
        elapsed_ms: float,
    ) -> RouteDecision:
        locked_tools = obs.locked_tool_profile if obs is not None else None
        p_deep = scores.probabilities.get("deep", scores.error_severity_prob or 0.0)
        dec = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            mode=ExecutionMode.DIRECT,
            source=scores.source,
            p_architect=round(max(0.0, min(1.0, p_deep)), 4),
            reason=f"{scores.head}={scores.effort_level.value} [{scores.detail}]",
            router_latency_ms=elapsed_ms,
            complexity=scores.effort_level,
            tool_profile=locked_tools or ToolProfile.FULL,
            pruning_level=PruningLevel.MINIMAL,
            abstained=scores.abstained,
            system1_backend=scores.backend,
            system1_latency_ms=round(elapsed_ms, 2),
            system1_scores=_scores_payload(scores),
        )
        return apply_output_budget(dec, output_budget, thinking_budget)

    def _scores_to_dual_tier_decision(
        self,
        scores: System1Scores,
        cfg: System1Config,
        output_budget: OutputBudgetConfig,
        thinking_budget: ThinkingBudgetConfig,
        obs: TurnObservation | None,
        consult_enabled: bool,
        elapsed_ms: float,
    ) -> RouteDecision:
        total_consults = obs.total_consults if obs else 0
        p_deep = (
            scores.error_severity_prob
            if scores.error_severity_prob is not None
            else scores.probabilities.get("deep", 0.0)
        )
        if p_deep >= cfg.architect_prob_threshold and not scores.abstained:
            use_consult = consult_enabled and cfg.consult_before_escalate and total_consults < cfg.max_consults_before_escalate
            decided_tier = TierName.ARCHITECT_MOE
            executed_tier = TierName.WORKER_FAST if use_consult else TierName.ARCHITECT_MOE
            mode = ExecutionMode.CONSULT_THEN_WORKER if use_consult else ExecutionMode.DIRECT
            complexity = ComplexityClass.WORKER_THINK if use_consult else ComplexityClass.DEEP
            zone = "Z3:Consulto" if use_consult else "Z3:Architect"
        elif p_deep >= cfg.worker_direct_max_prob or scores.abstained:
            decided_tier, executed_tier, mode, complexity = (
                TierName.WORKER_FAST, TierName.WORKER_FAST, ExecutionMode.DIRECT, ComplexityClass.WORKER_THINK
            )
            zone = "Z2:WorkerThink(abstain)" if scores.abstained else "Z2:WorkerThink"
        else:
            decided_tier, executed_tier, mode, complexity = (
                TierName.WORKER_FAST, TierName.WORKER_FAST, ExecutionMode.DIRECT, scores.effort_level
            )
            zone = f"Z1:{complexity.value.capitalize()}"

        tool_profile = ToolProfile.FULL if (decided_tier == TierName.ARCHITECT_MOE and mode == ExecutionMode.DIRECT) else ToolProfile.CORE
        pruning_level = PruningLevel.MINIMAL if complexity == ComplexityClass.DEEP else PruningLevel.EPOCH_STANDARD
        dec = RouteDecision(
            decided_tier=decided_tier,
            executed_tier=executed_tier,
            mode=mode,
            source=scores.source,
            p_architect=round(max(0.0, min(1.0, p_deep)), 4),
            reason=f"{zone} P_deep={p_deep:.2f} [{scores.detail}]",
            router_latency_ms=elapsed_ms,
            complexity=complexity,
            tool_profile=tool_profile,
            pruning_level=pruning_level,
            abstained=scores.abstained,
            system1_backend=scores.backend,
            system1_latency_ms=round(elapsed_ms, 2),
            system1_scores=_scores_payload(scores),
        )
        return apply_output_budget(dec, output_budget, thinking_budget)

    async def _run_backend(
        self,
        probe: str,
        is_tool_error: bool,
        s1_cfg: System1Config,
    ) -> System1Scores:
        if s1_cfg.engine != System1Engine.LAYA:
            return await self._predict_ollama(probe, s1_cfg)
        if s1_cfg.laya_endpoint:
            return await self._predict_laya_http(probe, is_tool_error, s1_cfg)
        return await asyncio.wait_for(
            asyncio.to_thread(self._predict_laya_inprocess, probe, is_tool_error, s1_cfg),
            timeout=s1_cfg.timeout_s,
        )

    async def classify(
        self,
        req: ChatCompletionRequest,
        cfg: System1Config | RouterConfig,
        obs: TurnObservation | None = None,
        *,
        probe_ctx: ProbeContext | None = None,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        if isinstance(cfg, RouterConfig):
            s1_cfg, output_budget, thinking_budget = cfg.system1, cfg.output_budget, cfg.thinking_budget
            consult_enabled, routing_mode = cfg.consult.enabled, cfg.routing_mode
        else:
            s1_cfg, output_budget, thinking_budget = cfg, OutputBudgetConfig(), ThinkingBudgetConfig()
            consult_enabled, routing_mode = True, RoutingMode.DUAL_TIER

        if not s1_cfg.enabled:
            dec = RouteDecision(
                decided_tier=TierName.WORKER_FAST,
                executed_tier=TierName.WORKER_FAST,
                source=RoutingSource.FALLBACK_SAFE,
                reason="System 1 disabilitato",
                router_latency_ms=(time.perf_counter() - t0) * 1000.0,
                complexity=ComplexityClass.STANDARD,
                tool_profile=ToolProfile.CORE,
            )
            return apply_output_budget(dec, output_budget, thinking_budget)

        last_msg = req.messages[-1] if req.messages else {}
        is_tool_error = (
            classify_message(last_msg) == TurnKind.TOOL_OUTPUT
            and obs is not None
            and obs.latest_error_sig is not None
        )
        probe = self.build_probe(req, ctx=probe_ctx)

        try:
            scores = await self._run_backend(probe, is_tool_error, s1_cfg)
            self._last_backend = scores.backend
            self._last_error = None
        except Exception as exc:
            self._fallback_count += 1
            self._last_backend = "regex_fallback"
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("System 1 (%s) fallito — fallback esplicito su regex_fallback: %s", s1_cfg.engine.value, exc, exc_info=True)
            scores = self._predict_local_fallback(req, is_tool_error, s1_cfg, err_note=type(exc).__name__)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if routing_mode == RoutingMode.UNIFIED:
            return self._scores_to_unified_decision(scores, output_budget, thinking_budget, obs, elapsed_ms)
        return self._scores_to_dual_tier_decision(
            scores, s1_cfg, output_budget, thinking_budget, obs, consult_enabled, elapsed_ms
        )
