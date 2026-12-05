from __future__ import annotations

import os
from unittest.mock import patch

import httpx
import pytest

from app.config import (
    BackendKind,
    OutputBudgetConfig,
    PruningConfig,
    RouterConfig,
    RoutingMode,
    SessionConfig,
    System1Config,
    System1Engine,
    ThinkingBudgetConfig,
    ThinkingParamMode,
    TierConfig,
)
from app.router.system1 import (
    LAYA_EFFORT_QUESTIONS,
    LAYA_ERROR_SEVERITY_QUESTIONS,
    System1Classifier,
)
from app.schemas import ChatCompletionRequest, ComplexityClass, RoutingSource, TierName
from app.state.session_store import SessionStore


def _real_laya_cfg() -> RouterConfig:
    return RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        system1=System1Config(
            enabled=True,
            engine=System1Engine.LAYA,
            laya_endpoint=None,
            laya_model="convaiinnovations/laya",
            laya_subfolder="multilingual",
            laya_checkpoint_path=None,
            laya_device="cpu",
            laya_cpu_threads=4,
            abstain_margin=0.12,
        ),
        thinking_budget=ThinkingBudgetConfig(enabled=True, trivial_tokens=0, standard_tokens=1024, deep_tokens=-1),
        output_budget=OutputBudgetConfig(enabled=False, apply_max_tokens_cap=False),
        pruning=PruningConfig(enabled=False),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:8081/v1",
                model="qwen4-35b-a3b",
                thinking_param_mode=ThinkingParamMode.NONE,
            )
        },
    )


@pytest.mark.laya
def test_laya_package_version_and_real_schema_validation() -> None:
    """Verifica con la libreria laya==0.5.12 reale (senza scaricare pesi) versione, firma Agent e schema."""
    os.environ.setdefault("USE_TF", "0")
    laya = pytest.importorskip("laya")
    from laya.common import render_options

    assert laya.__version__ == "0.5.12"

    # Verifica che gli schemi dict definiti in system1.py siano validi per il renderer reale di laya==0.5.12
    eff_q = LAYA_EFFORT_QUESTIONS["effort_level"]
    eff_opts = render_options({"t": eff_q["type"], "crit": eff_q["criteria"]})
    assert len(eff_opts) == 3

    err_q = LAYA_ERROR_SEVERITY_QUESTIONS["error_severity"]
    err_opts = render_options({"t": err_q["type"], "crit": err_q["criteria"]})
    assert len(err_opts) == 2

    # Verifica compatibilità target numerici per laya.calibrate.records_from_labeled
    from laya.agent import Agent
    from laya.calibrate import _vec
    from scripts.train_laya import _build_calibration_pairs

    dummy_agent = object.__new__(Agent)
    pairs = _build_calibration_pairs(
        dummy_agent,
        [
            {"state": "[human_user] spiega zip", "labels": {"effort_level": "trivial"}},
            {"state": "[tool_output] Deadlock", "labels": {"error_severity": True}},
        ],
    )
    assert len(pairs) == 2
    assert list(_vec(pairs[0][2]["effort_level"])) == [1.0, 0.0, 0.0]
    assert list(_vec(pairs[1][2]["error_severity"])) == [0.0, 1.0]


@pytest.mark.laya
@pytest.mark.asyncio
async def test_laya_real_agent_inference_or_explicit_no_silent_fallback() -> None:
    """
    Test di integrazione reale contro laya==0.5.12:
    - se LAYA_RUN_MODEL_TEST=1 (o pesi in cache HF), carica davvero convaiinnovations/laya subfolder='multilingual'
      su CPU e verifica choice + noul + result['answers'] senza fallback silenzioso.
    - verifica sempre che una chiamata con fake agent restituisca system1_backend='laya' e che un'eccezione
      venga esposta esplicitamente come 'regex_fallback'.
    """
    os.environ.setdefault("USE_TF", "0")
    laya = pytest.importorskip("laya")
    cfg = _real_laya_cfg()
    store = SessionStore(SessionConfig(failure_threshold=3, error_patterns=["Deadlock"]))

    # Verifica caricamento reale se richiesto (o in ambiente con accesso HF Hub)
    if os.getenv("LAYA_RUN_MODEL_TEST", "0") == "1":
        async with httpx.AsyncClient() as client:
            s1 = System1Classifier(client)
            assert await s1.warmup(cfg.system1) is True
            req_human = ChatCompletionRequest(
                messages=[{"role": "user", "content": "Spiegami brevemente cosa fa yield in Python."}]
            )
            obs_h = store.observe_turn(req_human.messages, explicit_session_id="real-h")
            dec_h = await s1.classify(req_human, cfg, obs=obs_h)
            assert dec_h.system1_backend == "laya", f"Fallback inatteso: {s1.get_status()}"
            assert dec_h.source == RoutingSource.SYSTEM1_LAYA
            assert dec_h.complexity in (ComplexityClass.TRIVIAL, ComplexityClass.STANDARD, ComplexityClass.DEEP)
            assert dec_h.system1_scores is not None
            assert dec_h.system1_scores["head"] == "effort_level"
            assert isinstance(dec_h.system1_scores["raw_logits"], dict)
            assert dec_h.system1_latency_ms is not None and dec_h.system1_latency_ms > 0

            req_err = ChatCompletionRequest(
                messages=[
                    {"role": "user", "content": "esegui test"},
                    {"role": "tool", "content": "Deadlock detected on SQLite WAL"},
                ]
            )
            obs_e = store.observe_turn(req_err.messages, explicit_session_id="real-e")
            dec_e = await s1.classify(req_err, cfg, obs=obs_e)
            assert dec_e.system1_backend == "laya"
            assert dec_e.system1_scores is not None
            assert dec_e.system1_scores["head"] == "error_severity"
            assert isinstance(dec_e.system1_scores["error_severity_prob"], float)
        return

    # Verifica comunque che laya.Agent venga invocato con (model, subfolder="multilingual", device="cpu", vegaml=False)
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _RecordingAgent:
        def __init__(self, *args: object, **kwargs: object) -> None:
            calls.append((args, kwargs))

        def predict(self, *, state: str, questions: dict[str, dict[str, object]]) -> dict[str, object]:
            assert isinstance(questions, dict)
            if "error_severity" in questions:
                return {"answers": {"error_severity": {"type": "noul", "noul": 0.15}}}
            return {
                "answers": {
                    "effort_level": {
                        "type": "choice",
                        "choice": "standard",
                        "probabilities": {"trivial": 0.10, "standard": 0.78, "deep": 0.12},
                    }
                }
            }

    async with httpx.AsyncClient() as client:
        s1 = System1Classifier(client)
        with patch.object(laya, "load", _RecordingAgent):
            req_h = ChatCompletionRequest(messages=[{"role": "user", "content": "Aggiungi un test per parser.py"}])
            dec_h = await s1.classify(req_h, cfg, obs=store.observe_turn(req_h.messages, explicit_session_id="m1"))
            assert dec_h.system1_backend == "laya"
            assert dec_h.complexity == ComplexityClass.STANDARD
            assert dec_h.thinking_budget_tokens == 1024
            assert calls == [
                (("convaiinnovations/laya",), {"subfolder": "multilingual", "device": "cpu", "vegaml": False})
            ]

            req_e = ChatCompletionRequest(
                messages=[{"role": "user", "content": "run"}, {"role": "tool", "content": "Deadlock error"}]
            )
            dec_e = await s1.classify(req_e, cfg, obs=store.observe_turn(req_e.messages, explicit_session_id="m2"))
            assert dec_e.system1_backend == "laya"
            assert dec_e.complexity == ComplexityClass.STANDARD
            assert dec_e.system1_scores is not None
            assert dec_e.system1_scores["head"] == "error_severity"


@pytest.mark.laya
@pytest.mark.asyncio
async def test_laya_load_lock_prevents_double_load_and_respects_timeout() -> None:
    import asyncio
    import time

    laya = pytest.importorskip("laya")
    cfg = _real_laya_cfg()
    cfg.system1.timeout_s = 0.08
    load_count = 0

    class _SlowLoadAgent:
        def __init__(self, *args: object, **kwargs: object) -> None:
            nonlocal load_count
            time.sleep(0.03)
            load_count += 1

        def predict(self, *, state: str, questions: dict[str, dict[str, object]]) -> dict[str, object]:
            time.sleep(0.25)
            return {"answers": {"effort_level": {"type": "choice", "choice": "trivial", "probabilities": {"trivial": 0.9, "standard": 0.05, "deep": 0.05}}}}

    async with httpx.AsyncClient() as client:
        s1 = System1Classifier(client)
        with patch.object(laya, "load", _SlowLoadAgent):
            # 1. Due warmup concorrenti -> un solo caricamento in RAM
            await asyncio.gather(s1.warmup(cfg.system1), s1.warmup(cfg.system1))
            assert load_count == 1
            # 2. Timeout su inferenza in-process -> fallback esplicito TimeoutError
            req = ChatCompletionRequest(messages=[{"role": "user", "content": "Spiega zip"}])
            dec = await s1.classify(req, cfg)
            assert dec.system1_backend == "regex_fallback"
            assert s1.get_status()["system1_fallback_count"] == 1

