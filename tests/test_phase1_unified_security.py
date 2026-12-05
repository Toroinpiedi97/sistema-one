from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.config import (
    BackendKind,
    ConfigManager,
    OptimizerAction,
    OptimizerConfig,
    RouterConfig,
    RoutingMode,
    SessionConfig,
    System1Config,
    TierConfig,
)
from app.main import app
from app.router.heuristics import evaluate_tier0
from app.schemas import ChatCompletionRequest, ExecutionMode, TierName
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.system.optimizer import ResourceOptimizer, SavedProcState


def _unified_cfg() -> RouterConfig:
    return RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        system1=System1Config(enabled=False),
        architect_keywords=["architettura", "migrazione"],
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:8081/v1",
                model="qwen4-35b-a3b",
                is_local=True,
            )
        },
    )


def test_all_admin_endpoints_protected_and_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    admin_routes = [
        ("GET", "/v1/admin/calibration"),
        ("GET", "/v1/admin/export-training"),
        ("GET", "/v1/admin/resources"),
        ("POST", "/v1/admin/reload"),
        ("POST", "/v1/admin/optimize"),
        ("POST", "/v1/admin/optimize/restore"),
    ]

    with TestClient(app) as client:
        # 1. Fail-closed senza SYSROUTER_ADMIN_TOKEN -> 403 su tutti gli endpoint admin
        monkeypatch.delenv("SYSROUTER_ADMIN_TOKEN", raising=False)
        for method, path in admin_routes:
            resp = client.request(method, path)
            assert resp.status_code == 403, f"{method} {path} deve essere 403 senza token env"

        # 2. Con token impostato ma header mancante/errato -> 401
        monkeypatch.setenv("SYSROUTER_ADMIN_TOKEN", "super-secret-token")
        for method, path in admin_routes:
            assert client.request(method, path).status_code == 401
            assert (
                client.request(method, path, headers={"Authorization": "Bearer wrong"}).status_code
                == 401
            )

        # 3. Origin cross-site bloccato anche con token valido -> 403
        resp_origin = client.get(
            "/v1/admin/export-training",
            headers={
                "Authorization": "Bearer super-secret-token",
                "Origin": "https://evil.example.com",
            },
        )
        assert resp_origin.status_code == 403

        # 4. Token valido su loopback -> 200 (incluso JSON body su POST /v1/admin/optimize)
        headers = {"Authorization": "Bearer super-secret-token"}
        assert client.get("/v1/admin/export-training", headers=headers).status_code == 200
        assert client.get("/v1/admin/resources", headers=headers).status_code == 200
        opt_resp = client.post(
            "/v1/admin/optimize",
            json={"dry_run": True, "mode": "throttle", "boost_llms": False},
            headers=headers,
        )
        assert opt_resp.status_code == 200
        assert opt_resp.json()["dry_run"] is True


def test_unified_mode_never_routes_to_missing_architect() -> None:
    cfg = _unified_cfg()
    store = SessionStore(SessionConfig(failure_threshold=2, error_patterns=["Traceback"]))

    # @architect, keyword, model alias e circuit-breaker devono risolvere TUTTI su WORKER_FAST + DIRECT
    cases = [
        ChatCompletionRequest(model="sysrouter/architect", messages=[{"role": "user", "content": "ciao"}]),
        ChatCompletionRequest(model="sysrouter/auto", messages=[{"role": "user", "content": "@architect rivedi tutto"}]),
        ChatCompletionRequest(model="sysrouter/auto", messages=[{"role": "user", "content": "progetta architettura"}]),
        ChatCompletionRequest(model="sysrouter/auto", messages=[{"role": "user", "content": "ciao semplice"}]),
    ]
    for req in cases:
        obs = store.observe_turn(req.messages)
        dec = evaluate_tier0(req, cfg, obs)
        assert dec is not None
        assert dec.executed_tier == TierName.WORKER_FAST
        assert dec.mode == ExecutionMode.DIRECT

    # Anche con breaker_tripped -> WORKER_FAST + DIRECT
    msgs = [{"role": "user", "content": "fai test"}]
    store.observe_turn(msgs)
    msgs.append({"role": "tool", "content": "Traceback error 1"})
    store.observe_turn(msgs)
    msgs.append({"role": "tool", "content": "Traceback error 1"})
    obs_trip = store.observe_turn(msgs)
    assert obs_trip.breaker_tripped is True
    dec_trip = evaluate_tier0(ChatCompletionRequest(model="sysrouter/auto", messages=msgs), cfg, obs_trip)
    assert dec_trip is not None
    assert dec_trip.executed_tier == TierName.WORKER_FAST
    assert dec_trip.mode == ExecutionMode.DIRECT


@pytest.mark.asyncio
async def test_residency_health_check_skips_ollama_for_llama_cpp() -> None:
    cfg = _unified_cfg()
    fake_client = MagicMock()

    async def fake_get(url: str, timeout: float = 2.0):
        resp = MagicMock()
        if url.endswith("/health"):
            resp.status_code = 200
            return resp
        raise AssertionError(f"Non doveva interrogare {url}")

    fake_client.get = fake_get
    rm = ResidencyManager(fake_client)
    status = await rm.health_check(cfg)
    assert status["routing_mode"] == "unified"
    assert status["ollama_reachable"] is None
    assert status["llama_cpp"]["worker_fast"]["reachable"] is True


def test_ai_focus_persistence_and_create_time_guard(tmp_path: Path) -> None:
    state_file = tmp_path / "ai_focus_state.json"

    # Processo 1: salva stato su disco
    opt1 = ResourceOptimizer(state_path=state_file)
    opt1._saved_states[12345] = SavedProcState(
        pid=12345, name="discord", prev_nice=0, was_suspended=True, create_time=1000.0
    )
    opt1._saved_states[67890] = SavedProcState(
        pid=67890, name="spotify", prev_nice=0, was_suspended=False, create_time=2000.0
    )
    opt1._save_state_to_disk()
    assert state_file.exists()

    # Processo 2 (nuova istanza separata): restore legge da disco e blocca PID riusato!
    opt2 = ResourceOptimizer(state_path=state_file)

    fake_proc_ok = MagicMock()
    fake_proc_ok.create_time.return_value = 1000.2  # match entro tolleranza

    fake_proc_reused = MagicMock()
    fake_proc_reused.create_time.return_value = 9999.0  # PID riusato -> NON deve toccarlo

    def fake_process_factory(pid: int):
        return fake_proc_ok if pid == 12345 else fake_proc_reused

    with patch("app.system.optimizer.psutil.Process", side_effect=fake_process_factory):
        res = opt2.restore()

    assert res["restored_count"] == 1
    assert res["failed_count"] == 1
    assert res["failed"][0]["error"] == "PidReused"
    fake_proc_ok.resume.assert_called_once()
    fake_proc_ok.nice.assert_called_once_with(0)
    fake_proc_reused.nice.assert_not_called()
    assert not state_file.exists()


def test_consult_attempts_vs_successes_prevents_retry_loop() -> None:
    store = SessionStore(SessionConfig(failure_threshold=2, error_patterns=["AssertionError"]))
    msgs = [{"role": "user", "content": "fix"}, {"role": "tool", "content": "AssertionError: a"}]
    store.observe_turn(msgs)
    msgs.append({"role": "tool", "content": "AssertionError: a"})
    obs1 = store.observe_turn(msgs)
    assert obs1.breaker_tripped is True

    # Consulto fallito (es. timeout 180s): incrementa consult_attempts ma NON resetta lo streak
    store.record_consult_outcome(obs1.session_key, succeeded=False)
    msgs.append({"role": "tool", "content": "AssertionError: a"})
    obs2 = store.observe_turn(msgs)
    assert obs2.total_consults == 1
    assert obs2.breaker_tripped is True


def test_all_yaml_profiles_have_auto_optimize_false() -> None:
    repo = Path(__file__).resolve().parent.parent
    for rel in ("config.yaml", "profiles/config.local.yaml", "profiles/config.hybrid.yaml", "profiles/config.omen_qwen4.yaml"):
        cfg = ConfigManager(repo / rel).current
        assert cfg.optimizer.auto_optimize_on_start is False, f"{rel} deve avere auto_optimize_on_start: false"


@pytest.mark.asyncio
async def test_proxy_llama_cpp_sidecar_disables_cache_prompt_and_captures_timings(tmp_path: Path) -> None:
    import sqlite3

    import httpx

    from app.backends.proxy import InferenceProxy
    from app.router.consult import ArchitectConsultant
    from app.router.pruner import MonotonicContextPruner
    from app.router.tool_trimmer import CacheSafeToolTrimmer
    from app.schemas import ComplexityClass, RouteDecision, RoutingSource, ToolProfile
    from app.storage.telemetry import TelemetryDB

    # 1. Verifica migrazione automatica su DB legacy senza le nuove colonne
    db_file = tmp_path / "legacy_telemetry.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE routing_events (
            request_id TEXT PRIMARY KEY,
            ts REAL NOT NULL,
            session_key TEXT NOT NULL,
            decided_tier TEXT NOT NULL,
            executed_tier TEXT NOT NULL,
            mode TEXT NOT NULL,
            source TEXT NOT NULL,
            shadow_active INTEGER NOT NULL,
            p_architect REAL,
            router_latency_ms REAL NOT NULL,
            consult_latency_ms REAL NOT NULL,
            ttft_ms REAL,
            total_latency_ms REAL,
            prompt_tokens_est INTEGER NOT NULL,
            pruned_tokens INTEGER NOT NULL,
            vram_switched INTEGER NOT NULL,
            fallback_used INTEGER NOT NULL DEFAULT 0,
            had_input_error INTEGER NOT NULL,
            outcome_status TEXT NOT NULL DEFAULT 'pending',
            next_turn_had_error INTEGER,
            next_turn_repeated_error INTEGER,
            reason TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    db = TelemetryDB(str(db_file))
    captured_payloads: list[dict] = []

    class _AsyncChunkStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for ch in self._chunks:
                yield ch

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                stream=_AsyncChunkStream(
                    [
                        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n',
                        b'data: {"choices":[],"timings":{"prompt_n":200,"cache_n":800,"predicted_per_second":28.5}}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                ),
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "timings": {"prompt_n": 100, "cache_n": 900, "predicted_per_second": 31.5},
            },
        )

    transport = httpx.MockTransport(handler)
    cfg_llama = _unified_cfg()
    cfg_ollama = _unified_cfg()
    cfg_ollama.tiers[TierName.WORKER_FAST] = TierConfig(
        backend=BackendKind.OLLAMA,
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3",
        is_local=True,
    )

    async with httpx.AsyncClient(transport=transport) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=db,
            tool_trimmer=CacheSafeToolTrimmer(),
        )

        # A. Sidecar su llama_cpp -> inietta cache_prompt: False (non-streaming)
        dec_sidecar = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.SIDECAR_BYPASS,
            reason="sidecar",
            router_latency_ms=1.0,
            complexity=ComplexityClass.TRIVIAL,
            tool_profile=ToolProfile.NONE,
            thinking_enabled=False,
        )
        req_sidecar = ChatCompletionRequest(messages=[{"role": "user", "content": "title"}], stream=False)
        await proxy.execute("req-sc-llama", "sidecar", req_sidecar, dec_sidecar, cfg_llama, 50, False)
        assert captured_payloads[-1].get("cache_prompt") is False

        # B. Sidecar su ollama -> NON inietta cache_prompt
        await proxy.execute("req-sc-ollama", "sidecar", req_sidecar, dec_sidecar, cfg_ollama, 50, False)
        assert "cache_prompt" not in captured_payloads[-1]

        # C. Richiesta normale su llama_cpp in streaming SSE -> NON inietta cache_prompt e cattura timings
        dec_norm = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.HEURISTIC_FASTPATH,
            reason="coding",
            router_latency_ms=1.0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=ToolProfile.CORE,
            thinking_enabled=False,
        )
        req_stream = ChatCompletionRequest(messages=[{"role": "user", "content": "scrivi test"}], stream=True)
        resp_stream = await proxy.execute("req-sse", "sess-1", req_stream, dec_norm, cfg_llama, 1000, False)
        assert "cache_prompt" not in captured_payloads[-1]
        async for _chunk in resp_stream.body_iterator:
            pass

    report = await db.get_calibration_report(retrain_min_samples=1)
    assert report["llama_timings"]["measured_events"] == 3
    # Non-streaming: 900/1000 = 0.90 (2 volte) + SSE: 800/1000 = 0.80 -> media 0.8667
    assert report["llama_timings"]["avg_cache_hit_ratio"] == pytest.approx(0.8667, abs=1e-3)
    assert report["llama_timings"]["avg_decode_tps"] == pytest.approx(30.5, abs=0.1)
    db.close()

