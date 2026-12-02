from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.backends.proxy import InferenceProxy
from app.config import (
    BackendKind,
    ConfigManager,
    PruningConfig,
    RouterConfig,
    SessionConfig,
    System1Config,
    System1Engine,
    TierConfig,
)
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.inspector import classify_message, is_file_read_message, is_sidecar_request
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier
from app.schemas import (
    ChatCompletionRequest,
    ExecutionMode,
    RouteDecision,
    RoutingSource,
    TierName,
    TurnKind,
    estimate_message_tokens,
    sanitize_header_value,
)
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.telemetry import TelemetryDB


def _make_config(
    *,
    architect_is_local: bool = True,
    consult_enabled: bool = True,
    shadow_mode: bool = False,
) -> RouterConfig:
    return RouterConfig(
        shadow_mode=shadow_mode,
        sqlite_path=":memory:",
        architect_keywords=["race condition", "deadlock", "architettura"],
        session=SessionConfig(
            failure_threshold=2,
            clean_turns_to_demote=3,
            error_patterns=[
                r"Traceback \(most recent call last\)",
                r"(?i)exit code:\s*[1-9]\d*",
                r"(?i)assertionerror",
            ],
        ),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.OLLAMA,
                is_local=True,
                base_url="http://127.0.0.1:11434/v1",
                model="gemma4:12b",
                derived_alias="sysrouter-worker:latest",
                num_ctx=32768,
            ),
            TierName.ARCHITECT_MOE: TierConfig(
                backend=BackendKind.OPENAI_COMPAT,
                is_local=architect_is_local,
                base_url="http://127.0.0.1:8000/v1" if architect_is_local else "https://openrouter.ai/api/v1",
                model="Qwen3.8-Flash-Next" if architect_is_local else "anthropic/claude-sonnet-5.5",
                api_key="test-key",
                extra_headers={"X-Title": "Sistema One"} if not architect_is_local else {},
            ),
        },
        consult={"enabled": consult_enabled, "max_brief_tokens": 3600, "max_advice_tokens": 400},
    )


# ---------------------------------------------------------------------------
# 1. Schemas & Inspector
# ---------------------------------------------------------------------------


def test_header_sanitization_and_token_estimation() -> None:
    dirty = "Linea 1\r\nSet-Cookie: evil\t\x00éè"
    clean = sanitize_header_value(dirty, max_len=40)
    assert "\r" not in clean and "\n" not in clean and "\t" not in clean
    assert all(32 <= ord(c) <= 126 for c in clean)

    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": "replace_in_file", "arguments": "x" * 360}}],
    }
    assert estimate_message_tokens(msg) > 100


def test_inspector_distinguishes_human_tool_in_user_and_file_reads() -> None:
    human = {"role": "user", "content": "Risolvi questa race condition nel worker"}
    cline_exec = {"role": "user", "content": "[execute_command for 'pytest']\nExit code: 1\nFAILED"}
    cline_read = {"role": "user", "content": "[read_file for 'app/main.py']\n1 | import os\n2 | print(1)"}
    sidecar = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Generate a concise title for this chat"}],
        max_tokens=32,
    )

    assert classify_message(human) == TurnKind.HUMAN_USER
    assert classify_message(cline_exec) == TurnKind.TOOL_OUTPUT
    assert classify_message(cline_read) == TurnKind.TOOL_OUTPUT
    assert is_file_read_message(cline_read) is True
    assert is_file_read_message(cline_exec) is False
    assert is_sidecar_request(sidecar) is True


# ---------------------------------------------------------------------------
# 2. SessionStore: anti-retry, circuit breaker, hysteresis
# ---------------------------------------------------------------------------


def test_session_store_anti_retry_breaker_and_hysteresis() -> None:
    cfg = _make_config()
    store = SessionStore(cfg.session)

    base = [
        {"role": "system", "content": "Sei un agente di coding"},
        {"role": "user", "content": "Aggiungi endpoint /health"},
    ]
    err_msg_1 = {"role": "user", "content": "<command_output>\nAssertionError at 0x7f1234\nExit code: 1"}
    err_msg_2 = {"role": "user", "content": "<command_output>\nAssertionError at 0x7f9999\nExit code: 1"}

    # Primo errore: streak = 1, non ancora tripped
    obs1 = store.observe_turn(base + [err_msg_1])
    assert obs1.latest_error_sig is not None
    assert obs1.breaker_tripped is False
    store.record_request_id(obs1.session_key, "req-1")

    # Retry identico: non deve far scattare il breaker
    obs_retry = store.observe_turn(base + [err_msg_1])
    assert obs_retry.is_retry is True
    assert obs_retry.breaker_tripped is False

    # Secondo errore con stesso pattern (indirizzo memoria diverso normalizzato) -> trip!
    obs2 = store.observe_turn(base + [err_msg_1, {"role": "assistant", "content": "riprovo"}, err_msg_2])
    assert obs2.is_retry is False
    assert obs2.repeated_prev_error is True
    assert obs2.breaker_tripped is True
    assert obs2.prev_request_id == "req-1"

    # Sticky tier con isteresi (clean_turns_to_demote = 3)
    store.set_sticky_tier(obs2.session_key, TierName.ARCHITECT_MOE)
    msgs = base + [err_msg_1, {"role": "assistant", "content": "fix"}, err_msg_2]
    for i in range(2):
        msgs = msgs + [{"role": "assistant", "content": f"ok {i}"}, {"role": "user", "content": f"avanti {i}"}]
        obs = store.observe_turn(msgs)
        assert obs.sticky_tier == TierName.ARCHITECT_MOE
        assert obs.demoted_now is False

    # 3° turno pulito -> demote automatico a WORKER_FAST
    msgs = msgs + [{"role": "assistant", "content": "ok 2"}, {"role": "user", "content": "grazie"}]
    obs_demote = store.observe_turn(msgs)
    assert obs_demote.sticky_tier == TierName.WORKER_FAST
    assert obs_demote.demoted_now is True


# ---------------------------------------------------------------------------
# 3. MonotonicContextPruner: epoch quantization + read_file immunity
# ---------------------------------------------------------------------------


def test_monotonic_pruner_preserves_file_reads_and_freezes_epochs() -> None:
    pruner = MonotonicContextPruner()
    pcfg = PruningConfig(enabled=True, keep_recent_turns=4, epoch_stride=4, min_tokens_to_prune=50, never_prune_file_reads=True)

    big_log = "\n".join([f"log line {i} " + ("x" * 30) for i in range(60)] + ["ERROR: connection refused"])
    big_file = "[read_file for 'foo.py']\n" + "\n".join([f"{i} | x = {i}" for i in range(1, 70)])

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "name": "execute_command", "content": big_log},
        {"role": "user", "content": big_file},
        {"role": "assistant", "content": "ok"},
    ]
    # Aggiungi abbastanza turni recenti da superare epoch_cutoff = 4
    for i in range(5):
        messages.append({"role": "user", "content": f"step {i}"})

    pruned1, saved1 = pruner.apply("sess-1", messages, pcfg)
    assert saved1 > 0
    assert "ERROR: connection refused" in pruned1[1]["content"]
    assert "SysRouter: potate" in pruned1[1]["content"]
    # read_file NON deve essere toccato
    assert pruned1[2]["content"] == big_file

    # Aggiungere 1 turno (epoch_cutoff resta 4) -> prefisso byte-identical
    pruned2, _ = pruner.apply("sess-1", messages + [{"role": "assistant", "content": "done"}], pcfg)
    assert pruned2[1]["content"] == pruned1[1]["content"]


# ---------------------------------------------------------------------------
# 4. Heuristics: keyword only on HUMAN_USER + Consult mode on breaker
# ---------------------------------------------------------------------------


def test_heuristics_ignores_keywords_in_tool_output_and_triggers_consult() -> None:
    cfg = _make_config(consult_enabled=True)
    store = SessionStore(cfg.session)

    # Parola "deadlock" dentro un read_file non deve mai scalare ad architect
    req_file = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "Controlla il file"},
            {"role": "user", "content": "[read_file for 'lock.py']\n1 | # Avoid deadlock here"},
        ]
    )
    obs = store.observe_turn(req_file.messages)
    dec = evaluate_tier0(req_file, cfg, obs)
    assert dec is not None
    assert dec.decided_tier == TierName.WORKER_FAST

    # Sul trip del breaker con consult abilitato -> CONSULT_THEN_WORKER
    obs.breaker_tripped = True
    obs.breaker_reason = "Stesso errore ripetuto 2 volte"
    dec_consult = evaluate_tier0(req_file, cfg, obs)
    assert dec_consult is not None
    assert dec_consult.mode == ExecutionMode.CONSULT_THEN_WORKER
    assert dec_consult.executed_tier == TierName.WORKER_FAST
    assert dec_consult.decided_tier == TierName.ARCHITECT_MOE


# ---------------------------------------------------------------------------
# 5. System1Classifier: Ollama logprobs softmax + Laya HTTP adapter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_system1_ollama_logprobs_and_laya_http() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/api/chat"):
            return httpx.Response(
                200,
                json={
                    "message": {"content": "B"},
                    "logprobs": [
                        {
                            "token": "B",
                            "logprob": -0.2,
                            "top_logprobs": [
                                {"token": "B", "logprob": -0.2},
                                {"token": "A", "logprob": -1.8},
                            ],
                        }
                    ],
                },
            )
        if str(request.url).endswith("/predict"):
            return httpx.Response(200, json={"probabilities": {"worker_fast": 0.2, "architect_moe": 0.8}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        s1 = System1Classifier(client)
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "Progetta un lock distribuito"}])

        # Test Ollama logprobs
        d_ollama = await s1.classify(req, System1Config(engine=System1Engine.OLLAMA_LOGPROBS, architect_prob_threshold=0.65))
        assert d_ollama.source == RoutingSource.SYSTEM1_LOGPROB
        assert d_ollama.decided_tier == TierName.ARCHITECT_MOE
        assert d_ollama.p_architect is not None and d_ollama.p_architect > 0.8

        # Test Laya HTTP
        d_laya = await s1.classify(
            req,
            System1Config(
                engine=System1Engine.LAYA,
                laya_endpoint="http://127.0.0.1:8100/predict",
                architect_prob_threshold=0.65,
            ),
        )
        assert d_laya.source == RoutingSource.SYSTEM1_LAYA
        assert d_laya.decided_tier == TierName.ARCHITECT_MOE
        assert d_laya.p_architect == 0.8


# ---------------------------------------------------------------------------
# 6. ResidencyManager: remote tier NEVER evicts local worker VRAM
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_residency_remote_architect_never_evicts_worker() -> None:
    evict_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal evict_calls
        if str(request.url).endswith("/api/generate"):
            evict_calls += 1
        return httpx.Response(200, json={"models": []})

    transport = httpx.MockTransport(handler)
    cfg = _make_config(architect_is_local=False)

    async with httpx.AsyncClient(transport=transport) as client:
        res = ResidencyManager(client)
        async with res.acquire_tier(TierName.WORKER_FAST, cfg) as sw_w:
            assert sw_w is False
            assert res.resident_tier == TierName.WORKER_FAST
            # Anche mentre worker_fast è attivo, una chiamata remota ad architect non blocca e non scarica nulla!
            async with res.acquire_tier(TierName.ARCHITECT_MOE, cfg, is_consult=True) as sw_a:
                assert sw_a is False
        assert evict_calls == 0
        assert res.resident_tier == TierName.WORKER_FAST


# ---------------------------------------------------------------------------
# 7. Config env var expansion + Telemetry + Proxy fallback & SSE error frame
# ---------------------------------------------------------------------------


def test_config_env_expansion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_ARCH_KEY", "sk-secret-123")
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text(
        """
tiers:
  worker_fast:
    backend: ollama
    base_url: "http://127.0.0.1:11434/v1"
    model: "gemma4:12b"
  architect_moe:
    backend: openai_compat
    is_local: false
    base_url: "${TEST_URL:-https://openrouter.ai/api/v1}"
    model: "anthropic/claude-sonnet-5.5"
    api_key: "${TEST_ARCH_KEY}"
""",
        encoding="utf-8",
    )
    mgr = ConfigManager(cfg_file)
    arch = mgr.current.tiers[TierName.ARCHITECT_MOE]
    assert arch.api_key == "sk-secret-123"
    assert arch.base_url == "https://openrouter.ai/api/v1"
    assert arch.is_local is False


@pytest.mark.asyncio
async def test_proxy_fallback_on_500_and_telemetry_buckets() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if "openrouter.ai" in str(request.url):
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(
            200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "ok from worker"}}]},
        )

    transport = httpx.MockTransport(handler)
    cfg = _make_config(architect_is_local=False)
    db = TelemetryDB(":memory:")

    async with httpx.AsyncClient(transport=transport) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=db,
        )
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "test"}], stream=False)
        decision = RouteDecision(
            decided_tier=TierName.ARCHITECT_MOE,
            executed_tier=TierName.ARCHITECT_MOE,
            source=RoutingSource.SYSTEM1_LOGPROB,
            p_architect=0.75,
            reason="test escalation",
            router_latency_ms=12.0,
        )
        resp = await proxy.execute("req-fb", "sess-fb", req, decision, cfg, 50, False, probe_snippet="test")
        assert resp.status_code == 200
        assert resp.headers["X-SysRouter-Fallback"] == "true"
        assert resp.headers["X-SysRouter-Executed-Tier"] == "worker_fast"
        assert len(calls) == 2

        await db.label_previous_turn("req-fb", had_error=True, repeated_error=True)
        report = await db.get_calibration_report()
        assert len(report["p_architect_buckets"]) == 1
        assert report["p_architect_buckets"][0]["p_bucket"] == "0.7-0.8"

        exported = await db.export_labeled_samples()
        assert len(exported) == 1
        assert exported[0]["probe_snippet"] == "test"

    db.close()
