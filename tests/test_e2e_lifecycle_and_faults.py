from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil
import pytest
import yaml

from app.system.diagnostics import _RUNTIME_ARTIFACTS, _is_pid_alive, run_audit, run_doctor, run_soak

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FAKE_SERVER_SCRIPT = _REPO_ROOT / "tests" / "fake_llama_server.py"


def _two_free_ports() -> tuple[int, int]:
    s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s1.bind(("127.0.0.1", 0))
        s2.bind(("127.0.0.1", 0))
        return int(s1.getsockname()[1]), int(s2.getsockname()[1])
    finally:
        s1.close()
        s2.close()


def _make_e2e_env(tmp_path: Path, *, store_probe: bool = False) -> dict[str, Any]:
    llama_port, router_port = _two_free_ports()
    runtime_dir = tmp_path / "runtime"
    logs_dir = tmp_path / "logs"
    models_dir = tmp_path / "models"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    gguf_file = models_dir / "fake.gguf"
    gguf_bytes = b"GGUF-FAKE-PAYLOAD-E2E"
    gguf_file.write_bytes(gguf_bytes)
    gguf_sha = hashlib.sha256(gguf_bytes).hexdigest()

    db_path = tmp_path / "telemetry.db"
    router_cfg_path = tmp_path / "router.yaml"
    router_cfg = {
        "host": "127.0.0.1",
        "port": router_port,
        "routing_mode": "unified",
        "virtual_model_name": "sysrouter/auto",
        "shadow_mode": False,
        "sqlite_path": str(db_path),
        "store_probe_for_training": store_probe,
        "tps_alert_threshold": 20.0,
        "system1": {"enabled": False},
        "tool_trimming": {"enabled": False},
        "output_budget": {"enabled": False},
        "optimizer": {
            "enabled": True,
            "auto_optimize_on_start": False,
            "state_file": str(runtime_dir / "ai_focus_state.json"),
            "default_action": "throttle",
            "boost_llm_priority": False,
            "heavy_background_apps": [],
        },
        "residency": {"evict_worker_on_architect": False, "evict_worker_on_consult": False},
        "consult": {"enabled": False},
        "pruning": {"enabled": False},
        "tiers": {
            "worker_fast": {
                "backend": "llama_cpp",
                "base_url": f"http://127.0.0.1:{llama_port}/v1",
                "model": "qwen4-fake",
                "api_key": "${LLAMA_API_KEY:-local}",
                "timeout_s": 30.0,
                "is_local": True,
                "thinking_param_mode": "none",
            }
        },
    }
    router_cfg_path.write_text(yaml.safe_dump(router_cfg, sort_keys=False), encoding="utf-8")

    preset_path = tmp_path / "preset.yaml"
    preset_data = {
        "name": "fake-e2e",
        "default_variant": "fake",
        "models_dir": str(models_dir),
        "min_llama_build": 12969,
        "llama_host": "127.0.0.1",
        "llama_port": llama_port,
        "router_config": str(router_cfg_path),
        "preflight": {"min_free_ram_gib": 0.05, "min_free_vram_gib": 0.0, "min_disk_margin_gb": 0.05},
        "bench_gates": {
            "min_decode_tps": 20.0,
            "max_ttft_cached_s": 5.0,
            "max_ttft_cold_16k_s": 60.0,
            "min_cache_hit_ratio": 0.80,
        },
        "base_args": ["-c", "4096", "-np", "1", "--no-mmproj", "--spec-type", "none"],
        "variants": {
            "fake": {
                "repo_id": "fake/repo",
                "filename": "fake.gguf",
                "expected_size_gb": 0.001,
                "sha256": gguf_sha,
                "extra_args": [],
            }
        },
    }
    preset_path.write_text(yaml.safe_dump(preset_data, sort_keys=False), encoding="utf-8")

    if os.name == "nt":
        fake_bin = tmp_path / "fake_llama.cmd"
        fake_bin.write_text(
            f'@echo off\r\n"{sys.executable}" "{_FAKE_SERVER_SCRIPT}" %*\r\n',
            encoding="utf-8",
        )
    else:
        fake_bin = tmp_path / "fake_llama.sh"
        fake_bin.write_text(
            f'#!/usr/bin/env bash\nexec "{sys.executable}" "{_FAKE_SERVER_SCRIPT}" "$@"\n',
            encoding="utf-8",
        )
        os.chmod(fake_bin, 0o755)

    env = os.environ.copy()
    env.pop("SYSROUTER_ADMIN_TOKEN", None)
    env.pop("SYSROUTER_ADMIN_TOKEN_FILE", None)
    env.pop("LLAMA_API_KEY", None)
    env["SYSROUTER_RUNTIME_DIR"] = str(runtime_dir)
    env["SYSROUTER_LOGS_DIR"] = str(logs_dir)
    env["SYSROUTER_WATCHDOG_INTERVAL_S"] = "0.25"
    env["SYSROUTER_GUARD_INTERVAL_S"] = "0.25"
    env["SYSROUTER_WATCHDOG_BACKOFF_S"] = "0.1"

    return {
        "preset_path": preset_path,
        "router_cfg_path": router_cfg_path,
        "models_dir": models_dir,
        "runtime_dir": runtime_dir,
        "logs_dir": logs_dir,
        "db_path": db_path,
        "fake_bin": fake_bin,
        "llama_port": llama_port,
        "router_port": router_port,
        "llama_url": f"http://127.0.0.1:{llama_port}",
        "router_url": f"http://127.0.0.1:{router_port}",
        "env": env,
    }


def _run_engine(ctx: dict[str, Any], args: list[str], timeout_s: float = 45.0) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable,
        str(_REPO_ROOT / "scripts" / "engine.py"),
        "--preset",
        str(ctx["preset_path"]),
        "--llama-bin",
        str(ctx["fake_bin"]),
        "--models-dir",
        str(ctx["models_dir"]),
        *args,
    ]
    return subprocess.run(cmd, cwd=str(_REPO_ROOT), env=ctx["env"], capture_output=True, text=True, timeout=timeout_s)


def _assert_runtime_clean(runtime_dir: Path) -> None:
    remaining = [name for name in _RUNTIME_ARTIFACTS if (runtime_dir / name).exists()]
    assert remaining == [], f"File residui trovati in runtime_dir: {remaining}"


def test_e2e_three_up_traffic_down_cycles(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path)
    runtime_dir = ctx["runtime_dir"]

    try:
        for cycle in range(3):
            res_up = _run_engine(ctx, ["up", "--skip-preflight"])
            assert res_up.returncode == 0, f"cycle {cycle} up failed:\n{res_up.stdout}\n{res_up.stderr}"

            # Token admin effimero creato in runtime_dir
            admin_token_file = runtime_dir / "admin.token"
            assert admin_token_file.is_file()
            token = admin_token_file.read_text(encoding="utf-8").strip()

            # 1. Richiesta JSON normale
            r_json = httpx.post(
                f"{ctx['router_url']}/v1/chat/completions",
                json={"model": "sysrouter/auto", "messages": [{"role": "user", "content": "ciao"}]},
                timeout=15.0,
            )
            assert r_json.status_code == 200
            assert float(r_json.headers["X-SysRouter-Decode-TPS"]) == pytest.approx(28.5, abs=0.1)

            # 2. Richiesta sidecar -> deve arrivare a llama-server con cache_prompt=False
            r_sc = httpx.post(
                f"{ctx['router_url']}/v1/chat/completions",
                json={"model": "sysrouter/auto", "messages": [{"role": "user", "content": "Generate a concise title for this chat."}]},
                timeout=15.0,
            )
            assert r_sc.status_code == 200

            # 3. Streaming SSE
            chunks: list[bytes] = []
            with httpx.stream(
                "POST",
                f"{ctx['router_url']}/v1/chat/completions",
                json={"model": "sysrouter/auto", "messages": [{"role": "user", "content": "stream test"}], "stream": True},
                timeout=15.0,
            ) as s_resp:
                assert s_resp.status_code == 200
                for c in s_resp.iter_bytes():
                    chunks.append(c)
            assert b"[DONE]" in b"".join(chunks)

            # Verifica su fake server che il sidecar abbia cache_prompt=False
            ctrl_reqs = httpx.get(f"{ctx['llama_url']}/_control/requests", timeout=5.0).json()["requests"]
            sidecar_reqs = [r for r in ctrl_reqs if "concise title" in str(r.get("messages", []))]
            assert sidecar_reqs and sidecar_reqs[-1].get("cache_prompt") is False

            # Verifica /v1/admin/calibration protetto ma accessibile con .runtime/admin.token
            assert httpx.get(f"{ctx['router_url']}/v1/admin/calibration", timeout=5.0).status_code == 401
            cal = httpx.get(
                f"{ctx['router_url']}/v1/admin/calibration",
                headers={"Authorization": f"Bearer {token}"},
                timeout=5.0,
            )
            assert cal.status_code == 200
            assert cal.json()["llama_timings"]["measured_events"] >= 3

            res_down = _run_engine(ctx, ["down"])
            assert res_down.returncode == 0, f"cycle {cycle} down failed:\n{res_down.stdout}\n{res_down.stderr}"
            _assert_runtime_clean(runtime_dir)

            audit = run_audit(runtime_dir, ctx["db_path"])
            assert audit["passed"] is True
    finally:
        _run_engine(ctx, ["down"])


def test_e2e_sse_mid_stream_cancellation(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path)
    try:
        assert _run_engine(ctx, ["up", "--skip-preflight"]).returncode == 0
        httpx.post(f"{ctx['llama_url']}/_control/mode", json={"mode": "slow_stream"}, timeout=5.0).raise_for_status()

        with httpx.stream(
            "POST",
            f"{ctx['router_url']}/v1/chat/completions",
            json={"model": "sysrouter/auto", "messages": [{"role": "user", "content": "lungo"}], "stream": True},
            timeout=15.0,
        ) as s_resp:
            assert s_resp.status_code == 200
            first_chunk = next(s_resp.iter_bytes(), b"")
            assert first_chunk

        httpx.post(f"{ctx['llama_url']}/_control/mode", json={"mode": "ok"}, timeout=5.0).raise_for_status()
        follow = httpx.post(
            f"{ctx['router_url']}/v1/chat/completions",
            json={"model": "sysrouter/auto", "messages": [{"role": "user", "content": "dopo cancel"}]},
            timeout=15.0,
        )
        assert follow.status_code == 200

        # Attende eventuale flush asincrono su SQLite WAL
        deadline = time.monotonic() + 3.0
        outcomes: list[str] = []
        while time.monotonic() < deadline:
            conn = sqlite3.connect(str(ctx["db_path"]))
            outcomes = [r[0] for r in conn.execute("SELECT outcome_status FROM routing_events").fetchall()]
            conn.close()
            if "client_cancelled" in outcomes:
                break
            time.sleep(0.1)
        assert "client_cancelled" in outcomes
    finally:
        _run_engine(ctx, ["down"])


def test_e2e_hang_watchdog_restarts_then_stops(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path)
    runtime_dir = ctx["runtime_dir"]
    pid_file = runtime_dir / "engine.pid"

    try:
        assert _run_engine(ctx, ["up", "--skip-preflight", "--max-restarts", "1"]).returncode == 0
        state1 = json.loads(pid_file.read_text(encoding="utf-8"))
        sup_pid = int(state1["supervisor_pid"])
        llama_pid_1 = int(state1["llama_pid"])

        # Simula hang su /health -> watchdog riavvia llama-server (cambia llama_pid)
        httpx.post(f"{ctx['llama_url']}/_control/mode", json={"mode": "hang"}, timeout=5.0).raise_for_status()

        restarted_llama_pid: int | None = None
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if pid_file.exists():
                try:
                    cur = json.loads(pid_file.read_text(encoding="utf-8"))
                    if int(cur.get("llama_pid", 0)) != llama_pid_1:
                        restarted_llama_pid = int(cur["llama_pid"])
                        break
                except Exception:
                    pass
            time.sleep(0.15)
        assert restarted_llama_pid is not None and restarted_llama_pid != llama_pid_1
        assert httpx.get(f"{ctx['llama_url']}/health", timeout=3.0).status_code == 200

        # Secondo hang oltre --max-restarts 1 -> supervisore si ferma pulito (mai loop infiniti)
        httpx.post(f"{ctx['llama_url']}/_control/mode", json={"mode": "hang"}, timeout=5.0).raise_for_status()
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if not _is_pid_alive(sup_pid, state1.get("supervisor_create_time")) and not pid_file.exists():
                break
            time.sleep(0.15)

        assert not _is_pid_alive(sup_pid, state1.get("supervisor_create_time"))
        _assert_runtime_clean(runtime_dir)
    finally:
        _run_engine(ctx, ["down"])


def test_e2e_crash_and_idle_auto_shutdown(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path)
    runtime_dir = ctx["runtime_dir"]
    pid_file = runtime_dir / "engine.pid"

    try:
        # A. Crash improvviso di llama-server -> supervisore chiude anche uvicorn e pulisce runtime
        assert _run_engine(ctx, ["up", "--skip-preflight"]).returncode == 0
        state_a = json.loads(pid_file.read_text(encoding="utf-8"))
        sup_pid = int(state_a["supervisor_pid"])
        router_pid = int(state_a["router_pid"])

        httpx.post(f"{ctx['llama_url']}/_control/mode", json={"mode": "crash"}, timeout=5.0).raise_for_status()
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if not _is_pid_alive(sup_pid, state_a.get("supervisor_create_time")) and not pid_file.exists():
                break
            time.sleep(0.15)

        assert not _is_pid_alive(sup_pid, state_a.get("supervisor_create_time"))
        assert not _is_pid_alive(router_pid, state_a.get("router_create_time"))
        _assert_runtime_clean(runtime_dir)

        # B. Idle auto-shutdown (--idle-timeout 0.02 min = 1.2s)
        assert _run_engine(ctx, ["up", "--skip-preflight", "--idle-timeout", "0.02"]).returncode == 0
        state_b = json.loads(pid_file.read_text(encoding="utf-8"))
        sup_b = int(state_b["supervisor_pid"])
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if not _is_pid_alive(sup_b, state_b.get("supervisor_create_time")) and not pid_file.exists():
                break
            time.sleep(0.15)

        assert not _is_pid_alive(sup_b, state_b.get("supervisor_create_time"))
        _assert_runtime_clean(runtime_dir)
    finally:
        _run_engine(ctx, ["down"])


def test_e2e_sigkill_crash_recovery(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path)
    runtime_dir = ctx["runtime_dir"]
    pid_file = runtime_dir / "engine.pid"

    try:
        assert _run_engine(ctx, ["up", "--skip-preflight", "--focus"]).returncode == 0
        state = json.loads(pid_file.read_text(encoding="utf-8"))
        sup_pid = int(state["supervisor_pid"])
        llama_pid = int(state["llama_pid"])
        router_pid = int(state["router_pid"])

        # Kill brusco del supervisore (simula chiusura terminale/crash)
        psutil.Process(sup_pid).kill()
        psutil.Process(sup_pid).wait(timeout=5.0)

        # Lascia residui di stato AI Focus / GPU su disco
        (runtime_dir / "ai_focus_state.json").write_text(json.dumps({"version": 1, "processes": []}), encoding="utf-8")
        (runtime_dir / "gpu_state.json").write_text(json.dumps({"version": 1, "prev_power_limit_w": 0.0}), encoding="utf-8")

        res_down = _run_engine(ctx, ["down"])
        assert res_down.returncode == 0
        assert not _is_pid_alive(llama_pid, state.get("llama_create_time"))
        assert not _is_pid_alive(router_pid, state.get("router_create_time"))
        _assert_runtime_clean(runtime_dir)

        # Ripartenza immediata deve funzionare senza lock stantii
        assert _run_engine(ctx, ["up", "--skip-preflight"]).returncode == 0
        assert _run_engine(ctx, ["down"]).returncode == 0
        _assert_runtime_clean(runtime_dir)
    finally:
        _run_engine(ctx, ["down"])


def test_doctor_soak_and_audit_end_to_end(tmp_path: Path) -> None:
    ctx = _make_e2e_env(tmp_path, store_probe=True)
    runtime_dir = ctx["runtime_dir"]

    # 1. Doctor pre-avvio (verifica binary, GGUF + SHA256, porte, runtime pulito)
    doc_ok = run_doctor(
        ctx["preset_path"],
        "fake",
        llama_bin=str(ctx["fake_bin"]),
        models_dir_override=ctx["models_dir"],
        runtime_dir=runtime_dir,
        verify_sha256=True,
    )
    assert doc_ok["has_fail"] is False
    assert doc_ok["exit_code"] == 0

    (ctx["models_dir"] / "fake.gguf").unlink()
    doc_missing = run_doctor(
        ctx["preset_path"],
        "fake",
        llama_bin=str(ctx["fake_bin"]),
        models_dir_override=ctx["models_dir"],
        runtime_dir=runtime_dir,
    )
    assert doc_missing["has_fail"] is True and doc_missing["exit_code"] == 1

    # Ripristina fake.gguf per soak live
    (ctx["models_dir"] / "fake.gguf").write_bytes(b"GGUF-FAKE-PAYLOAD-E2E")

    try:
        assert _run_engine(ctx, ["up", "--skip-preflight"]).returncode == 0
        soak = run_soak(
            ctx["router_url"],
            "sysrouter/auto",
            turns=4,
            gates={"min_decode_tps": 20.0, "min_cache_hit_ratio": 0.80},
            min_free_ram_gib=0.05,
            min_free_vram_gib=0.0,
        )
        assert soak["passed"] is True, f"soak failures: {soak['failures']}"
        assert soak["thinking_probe"]["status_code"] == 200
        assert soak["tool_tasks_passed"] == 5
        assert soak["sidecar_ok"] is True
        assert soak["cancel_ok"] is True
        assert soak["turns_completed"] == 4

        assert _run_engine(ctx, ["down"]).returncode == 0
        audit_ok = run_audit(runtime_dir, ctx["db_path"])
        assert audit_ok["passed"] is True
        assert audit_ok["leaked_secret_rows"] == 0
        assert audit_ok["kpi"]["total_events"] >= 10

        # Verifica che run_audit intercetti un eventuale segreto non redatto in SQLite
        conn = sqlite3.connect(str(ctx["db_path"]))
        conn.execute(
            "INSERT INTO routing_events (request_id, ts, session_key, decided_tier, executed_tier, mode, source, shadow_active, router_latency_ms, consult_latency_ms, prompt_tokens_est, pruned_tokens, vram_switched, had_input_error, reason, probe_snippet) "
            "VALUES ('leak1', 1.0, 's1', 'worker_fast', 'worker_fast', 'direct', 'heuristic_fastpath', 0, 1.0, 0.0, 10, 0, 0, 0, 'test', 'api=sk-proj-1234567890abcdefghijkl')"
        )
        conn.commit()
        conn.close()
        audit_fail = run_audit(runtime_dir, ctx["db_path"])
        assert audit_fail["passed"] is False and audit_fail["exit_code"] == 2
        assert audit_fail["leaked_secret_rows"] == 1
    finally:
        _run_engine(ctx, ["down"])
