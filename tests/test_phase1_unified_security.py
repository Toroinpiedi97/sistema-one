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
