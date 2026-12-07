from __future__ import annotations

import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.system.control_recipes import (
    DEFAULT_PRESET,
    build_recipes,
    build_recipes_for_state,
    detect_installed_variants,
    get_system_state,
    step_to_command,
)
from scripts import control, engine, setup_model


def _make_state(
    *,
    engine_running: bool = False,
    active_variant: str = "iq4_xs",
    active_variant_installed: bool = True,
) -> dict[str, Any]:
    return {
        "preset_path": str(DEFAULT_PRESET),
        "preset_name": "qwen4-35b-a3b",
        "runtime_dir": "/tmp/fake-runtime",
        "runtime_artifacts_present": [],
        "engine_running": engine_running,
        "pid_alive": engine_running,
        "router_port_busy": engine_running,
        "llama_port_busy": engine_running,
        "router_base_url": "http://127.0.0.1:4000",
        "engine_url": "http://127.0.0.1:4000/v1",
        "llama_url": "http://127.0.0.1:8081/v1",
        "model_name": "sysrouter/auto",
        "ram_free_gib": 22.0,
        "ram_total_gib": 32.0,
        "gpu": {"name": "RTX 5070 Ti", "temp_c": 52, "vram_used_mib": 1200, "vram_total_mib": 12288},
        "on_battery": False,
        "default_variant": "iq4_xs",
        "active_variant": active_variant,
        "active_variant_installed": active_variant_installed,
        "installed_variants": [active_variant] if active_variant_installed else [],
        "variants": [
            {"name": "iq4_xs", "expected_size_gb": 32.3, "installed": active_variant == "iq4_xs" and active_variant_installed, "guided_allowed": True},
            {"name": "q4_k_m", "expected_size_gb": 37.4, "installed": active_variant == "q4_k_m" and active_variant_installed, "guided_allowed": True},
            {"name": "base_iq4_xs", "expected_size_gb": 32.3, "installed": active_variant == "base_iq4_xs" and active_variant_installed, "guided_allowed": True},
        ],
        "suggested_recipe_id": "start_coding" if not engine_running else "verify_quick",
    }


def test_all_recipes_valid_against_real_argparse_and_guardrails() -> None:
    eng_parser = engine.build_parser()
    setup_parser = setup_model.build_parser()

    # Verifica che engine accetti --variant sia prima che dopo i sottocomandi
    for argv in (
        ["--variant", "iq4_xs", "up"],
        ["up", "--variant", "iq4_xs"],
        ["--variant", "q4_k_m", "doctor", "--verify-sha256"],
        ["doctor", "--variant", "q4_k_m", "--verify-sha256"],
        ["tune", "--variant", "iq4_xs", "--runs", "2"],
    ):
        ns = eng_parser.parse_args(argv)
        assert ns.variant in ("iq4_xs", "q4_k_m")

    recipes = build_recipes(DEFAULT_PRESET, active_variant="iq4_xs")
    by_id = {r.id: r for r in recipes}

    # q5_k_m esclusa dai bottoni guidati 1-click per sicurezza RAM 32 GB
    assert all("q5_k_m" not in rid for rid in by_id)
    for r in recipes:
        for step in r.steps:
            assert "q5_k_m" not in step.args
            if step.script == "engine":
                parsed = eng_parser.parse_args(list(step.args))
                assert parsed.cmd is not None
            elif step.script == "setup":
                parsed = setup_parser.parse_args(list(step.args))
                assert parsed.variant in ("iq4_xs", "q4_k_m", "base_iq4_xs")
            else:
                pytest.fail(f"Script inatteso nella ricetta {r.id}: {step.script}")

    # Verifica che bench passi sempre dal router (:4000) evitando 401 vs LLAMA_API_KEY
    bench_step = by_id["verify_quick"].steps[0]
    bench_ns = eng_parser.parse_args(list(bench_step.args))
    assert bench_ns.cmd == "bench"
    assert bench_ns.url == "http://127.0.0.1:4000"
    assert bench_ns.model == "sysrouter/auto"

    # step_to_command rifiuta script non in whitelist
    with pytest.raises(ValueError):
        step_to_command(control.RecipeStep("bad", "bash", ("-c", "echo hi")))


def test_auto_detect_installed_variant_after_replace(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()

    # Nessun file GGUF presente -> default q5_k_m (non installato) -> suggerisce model_iq4_xs
    empty_info = detect_installed_variants(DEFAULT_PRESET, models_dir_override=models_dir)
    assert empty_info["active_variant"] == "q5_k_m"
    assert empty_info["active_variant_installed"] is False

    state_empty = get_system_state(DEFAULT_PRESET, runtime_dir=rt_dir, models_dir_override=models_dir)
    assert state_empty["suggested_recipe_id"] == "model_iq4_xs"

    # Dopo --replace verso q4_k_m -> solo q4_k_m su disco -> start_coding deve usare q4_k_m
    (models_dir / "OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf").write_bytes(b"FAKE-GGUF")
    after_info = detect_installed_variants(DEFAULT_PRESET, models_dir_override=models_dir)
    assert after_info["active_variant"] == "q4_k_m"
    assert after_info["active_variant_installed"] is True

    state_q4 = get_system_state(DEFAULT_PRESET, runtime_dir=rt_dir, models_dir_override=models_dir)
    recipes = build_recipes_for_state(state_q4, models_dir_override=models_dir)
    up_args = recipes["start_coding"].steps[1].args
    idx = up_args.index("--variant")
    assert up_args[idx + 1] == "q4_k_m"


def test_webui_security_csrf_origin_whitelist_and_no_runtime_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    monkeypatch.setenv("SYSROUTER_RUNTIME_DIR", str(rt_dir))

    app = control.create_control_app(
        DEFAULT_PRESET,
        state_provider=lambda: _make_state(engine_running=False),
        ui_token="secret-ui-token",
    )
    client = TestClient(app, base_url="http://127.0.0.1:4040")

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "text/html" in html_resp.headers["content-type"]
    # Offline-first: nessuno script/stylesheet da URL esterni
    assert "<script src=\"http" not in html_resp.text.lower()
    assert "<link" not in html_resp.text.lower()

    st_resp = client.get("/api/state")
    assert st_resp.status_code == 200
    payload = st_resp.json()
    ids = {r["id"] for r in payload["recipes"]}
    assert {"start_coding", "stop_and_audit", "doctor_full", "model_iq4_xs"} <= ids
    assert "model_q5_k_m" not in ids

    # Anti-CSRF: assente / errato / Origin esterno / Host non loopback -> 403
    assert client.post("/api/run", json={"recipe_id": "doctor_full"}).status_code == 403
    assert (
        client.post(
            "/api/run",
            json={"recipe_id": "doctor_full"},
            headers={"X-Omen-Token": "wrong-token"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/run",
            json={"recipe_id": "doctor_full"},
            headers={"X-Omen-Token": "secret-ui-token", "Origin": "https://evil.example"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/run",
            json={"recipe_id": "doctor_full"},
            headers={"X-Omen-Token": "secret-ui-token", "Host": "evil.example:4040"},
        ).status_code
        == 403
    )

    # Whitelist stretta: recipe_id sconosciuto -> 400
    assert (
        client.post(
            "/api/run",
            json={"recipe_id": "arbitrary_cmd"},
            headers={"X-Omen-Token": "secret-ui-token"},
        ).status_code
        == 400
    )

    # Nessun file .runtime/admin.token toccato dalla WebUI
    assert not (rt_dir / "admin.token").exists()


def test_webui_job_lifecycle_stop_on_fail_lock_and_cancel() -> None:
    executed_steps: list[str] = []

    def fail_on_first(
        step: control.RecipeStep,
        cmd: list[str],
        log_cb: Any,
        cancel_event: threading.Event,
    ) -> int:
        executed_steps.append(step.label)
        log_cb("doctor check failed simulated")
        return 2

    runner = control.JobRunner(step_runner=fail_on_first)
    app = control.create_control_app(
        DEFAULT_PRESET,
        runner=runner,
        state_provider=lambda: _make_state(engine_running=False),
        ui_token="tok-1",
    )
    client = TestClient(app, base_url="http://127.0.0.1:4040")
    headers = {"X-Omen-Token": "tok-1"}

    # Precondizione fallita: verify_quick richiede motore attivo -> 409
    r_pre = client.post("/api/run", json={"recipe_id": "verify_quick"}, headers=headers)
    assert r_pre.status_code == 409

    # Stop-on-fail su start_coding: passo 1 (doctor) fallisce -> passo 2 (up) MAI eseguito
    r_start = client.post("/api/run", json={"recipe_id": "start_coding"}, headers=headers)
    assert r_start.status_code == 202

    deadline = time.monotonic() + 3.0
    snap = {}
    while time.monotonic() < deadline:
        snap = client.get("/api/job").json()
        if snap["status"] != "running":
            break
        time.sleep(0.05)

    assert snap["status"] == "failed"
    assert snap["exit_code"] == 2
    assert len(executed_steps) == 1

    # Lock singolo job (409) + Cancel
    entered = threading.Event()

    def slow_step(
        step: control.RecipeStep,
        cmd: list[str],
        log_cb: Any,
        cancel_event: threading.Event,
    ) -> int:
        entered.set()
        cancel_event.wait(timeout=5.0)
        return 130 if cancel_event.is_set() else 0

    slow_runner = control.JobRunner(step_runner=slow_step)
    slow_app = control.create_control_app(
        DEFAULT_PRESET,
        runner=slow_runner,
        state_provider=lambda: _make_state(engine_running=True),
        ui_token="tok-2",
    )
    c2 = TestClient(slow_app, base_url="http://127.0.0.1:4040")
    h2 = {"X-Omen-Token": "tok-2"}

    assert c2.post("/api/run", json={"recipe_id": "soak_full"}, headers=h2).status_code == 202
    assert entered.wait(timeout=2.0)

    # Secondo job contemporaneo bloccato con 409
    assert c2.post("/api/run", json={"recipe_id": "doctor_full"}, headers=h2).status_code == 409

    # Cancel sblocca il runner in status=cancelled
    assert c2.post("/api/cancel", headers=h2).status_code == 200
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        snap2 = c2.get("/api/job").json()
        if snap2["status"] != "running":
            break
        time.sleep(0.05)
    assert snap2["status"] == "cancelled"


def test_cli_wizard_guided_flow_confirm_and_stop_on_fail() -> None:
    prompts = iter(["1", "6", "2", "n", "0"])
    outputs: list[str] = []
    calls: list[list[str]] = []

    def fake_exec(step: control.RecipeStep, cmd: list[str]) -> int:
        calls.append(cmd)
        return 1  # fail su doctor -> stop-on-fail su up

    rc = control.run_cli_wizard(
        DEFAULT_PRESET,
        input_fn=lambda _prompt: next(prompts),
        output_fn=outputs.append,
        step_executor=fake_exec,
        state_provider=lambda: _make_state(engine_running=False),
    )

    assert rc == 0
    assert len(calls) == 1  # Solo step 1 (doctor), step 2 (up) interrotto
    joined = "\n".join(outputs)
    assert "ESITO: FAIL" in joined
    assert "Operazione annullata." in joined


def test_web_server_port_in_use_and_non_loopback_guards() -> None:
    # Rifiuta host non loopback
    assert control.run_web_server(DEFAULT_PRESET, host="0.0.0.0", port=4040, open_browser=False) == 1

    # Rifiuta porta già occupata evitando doppio bind
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = int(sock.getsockname()[1])
        assert control.check_port_bindable("127.0.0.1", busy_port) is False
        assert control.run_web_server(DEFAULT_PRESET, host="127.0.0.1", port=busy_port, open_browser=False) == 1
    finally:
        sock.close()
