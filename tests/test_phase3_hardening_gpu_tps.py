from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.backends.proxy import InferenceProxy
from app.config import BackendKind, RouterConfig, RoutingMode, System1Config, TierConfig
from app.router.consult import ArchitectConsultant
from app.router.pruner import MonotonicContextPruner
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.schemas import ChatCompletionRequest, ComplexityClass, RouteDecision, RoutingSource, TierName, ToolProfile
from app.security import resolve_admin_token, write_secret_file
from app.state.residency import ResidencyManager
from app.storage.telemetry import TelemetryDB, redact_secrets
from app.system.gpu_controller import GpuController, build_cuda_env, detect_vram_hogs, diagnose_gpu_health
from app.system.optimizer import (
    GpuSnapshot,
    ResourceOptimizer,
    SavedProcState,
    decode_throttle_reasons,
    parse_nvidia_smi_gpu_csv,
)
from scripts import engine


def test_gpu_csv_parsing_throttle_decode_and_health() -> None:
    line_19 = (
        "NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12288, 1200, 11088, 78, 87, "
        "P0, 118.4, 140.0, 115.0, 60.0, 140.0, 2415, 14001, 2800, 4, 8, 575.10, 0x0000000000000024"
    )
    snap = parse_nvidia_smi_gpu_csv(line_19)
    assert snap.available is True
    assert snap.pstate == "P0"
    assert snap.power_draw_w == 118.4
    assert snap.power_max_w == 140.0
    assert snap.clock_graphics_mhz == 2415
    assert snap.clock_mem_mhz == 14001
    assert snap.pcie_gen == 4
    assert snap.pcie_width == 8
    assert snap.driver_version == "575.10"
    assert snap.throttle_reasons == ["sw_power_cap", "sw_thermal_slowdown"]

    # Fallback 6 colonne base
    snap_6 = parse_nvidia_smi_gpu_csv("RTX 5070 Ti, 12288, 500, 11788, 30, 55")
    assert snap_6.available is True
    assert snap_6.vram_free_mb == 11788
    assert snap_6.pstate == "N/A"

    # Bitmask idle/app-clock ignorata
    assert decode_throttle_reasons("0x0000000000000003") == []

    # Diagnostica health: thermal + power + pcie degradato + pstate P8
    bad_snap = GpuSnapshot(
        available=True,
        temp_c=86,
        gpu_util_pct=65,
        pstate="P8",
        pcie_gen=1,
        pcie_width=4,
        power_draw_w=70.0,
        power_limit_w=70.0,
        throttle_reasons=["hw_thermal_slowdown", "sw_power_cap"],
    )
    warnings = diagnose_gpu_health(bad_snap)
    assert any(w.startswith("THERMAL_THROTTLING") for w in warnings)
    assert any(w.startswith("POWER_THROTTLING") for w in warnings)
    assert any(w.startswith("PCIE_DEGRADED") for w in warnings)
    assert any(w.startswith("PSTATE_LOCKED_P8") for w in warnings)


def test_gpu_controller_profiles_vram_hogs_cuda_env_and_release(tmp_path: Path) -> None:
    env = build_cuda_env({"PATH": "/usr/bin"})
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"

    snap = GpuSnapshot(
        available=True,
        power_draw_w=45.0,
        power_limit_w=115.0,
        power_default_w=115.0,
        power_min_w=60.0,
        power_max_w=140.0,
        per_pid_vram_mb={111: 900, 222: 120, 333: 450},
    )
    with patch("app.system.gpu_controller.psutil.Process") as mock_proc:
        mock_proc.side_effect = lambda pid: SimpleNamespace(name=lambda: f"proc-{pid}")
        hogs = detect_vram_hogs(snap, threshold_mb=250, exclude_pids={333})
    assert hogs == [{"pid": 111, "name": "proc-111", "vram_mb": 900}]

    state_file = tmp_path / "gpu_state.json"
    ctrl = GpuController(query_fn=lambda: snap)

    # 1. Stock -> sola lettura (nessuna chiamata nvidia-smi)
    assert ctrl.apply_profile("stock", state_path=state_file)["applied"] is False
    assert not state_file.exists()

    # 2. Quiet con permessi OK -> applica 92W e salva stato, poi restore() ripristina 115W
    with (
        patch("app.system.gpu_controller.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("app.system.gpu_controller.subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as m_run,
    ):
        res = ctrl.apply_profile("quiet", state_path=state_file)
        assert res["applied"] is True
        assert res["target_power_limit_w"] == 92.0
        assert state_file.exists()
        assert m_run.call_args[0][0][-2:] == ["-pl", "92"]

        rest = ctrl.restore_profile(state_path=state_file)
        assert rest["restored"] is True
        assert m_run.call_args[0][0][-2:] == ["-pl", "115"]
        assert not state_file.exists()

    # 3. Errore permessi admin -> fallback silenzioso senza eccezioni
    with (
        patch("app.system.gpu_controller.shutil.which", return_value="/usr/bin/nvidia-smi"),
        patch("app.system.gpu_controller.subprocess.run", return_value=SimpleNamespace(returncode=4, stdout="", stderr="Insufficient Permissions")),
    ):
        fail_res = ctrl.apply_profile("performance", state_path=state_file)
        assert fail_res["applied"] is False
        assert not state_file.exists()

    # 4. wait_vram_released: prima occupata poi liberata
    seq = iter(
        [
            GpuSnapshot(available=True, per_pid_vram_mb={777: 8100}),
            GpuSnapshot(available=True, per_pid_vram_mb={}),
        ]
    )
    ctrl_wait = GpuController(query_fn=lambda: next(seq))
    released, rem = ctrl_wait.wait_vram_released({777}, timeout_s=1.0, poll_interval_s=0.01)
    assert released is True and rem == 0


def test_secret_token_file_0600_and_telemetry_redaction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok_path = tmp_path / "admin.token"
    write_secret_file(tok_path, "ephemeral-secret-42")
    if os.name != "nt":
        assert stat.S_IMODE(tok_path.stat().st_mode) == 0o600

    monkeypatch.delenv("SYSROUTER_ADMIN_TOKEN", raising=False)
    assert resolve_admin_token(token_file=tok_path) == "ephemeral-secret-42"

    # Env var ha precedenza sul file
    monkeypatch.setenv("SYSROUTER_ADMIN_TOKEN", "env-override")
    assert resolve_admin_token(token_file=tok_path) == "env-override"

    raw = (
        "Authorization: Bearer abcdef1234567890 "
        "openai=sk-proj-1234567890abcdef123456 "
        "gh=ghp_1234567890abcdefghijklmno "
        "jwt=eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.signature123 "
        "db=https://admin:supersecret@db.local/app"
    )
    clean = redact_secrets(raw)
    assert "abcdef1234567890" not in clean
    assert "sk-proj-1234567890abcdef123456" not in clean
    assert "ghp_1234567890abcdefghijklmno" not in clean
    assert "signature123" not in clean
    assert "supersecret" not in clean

    # Verifica che TelemetryDB rediga prima di salvare su SQLite
    db = TelemetryDB(":memory:")
    dec = RouteDecision(
        decided_tier=TierName.WORKER_FAST,
        executed_tier=TierName.WORKER_FAST,
        source=RoutingSource.HEURISTIC_FASTPATH,
        reason="test",
        router_latency_ms=1.0,
    )
    db._insert_sync("r1", "s1", dec, 100, False, probe_snippet=raw)
    row = db._conn.execute("SELECT probe_snippet FROM routing_events WHERE request_id='r1'").fetchone()
    assert "supersecret" not in row["probe_snippet"]
    assert "[REDACTED_KEY]" in row["probe_snippet"]
    db.close()


def test_optimizer_saves_and_restores_prev_ionice_across_instances(tmp_path: Path) -> None:
    state_file = tmp_path / "ai_focus_ionice.json"
    opt1 = ResourceOptimizer(state_path=state_file)
    opt1._saved_states[5555] = SavedProcState(
        pid=5555,
        name="chrome",
        prev_nice=0,
        was_suspended=False,
        create_time=1234.0,
        prev_ionice=[2, 4],
    )
    opt1._save_state_to_disk()

    opt2 = ResourceOptimizer(state_path=state_file)
    fake_proc = MagicMock()
    fake_proc.create_time.return_value = 1234.1

    with patch("app.system.optimizer.psutil.Process", return_value=fake_proc):
        res = opt2.restore()

    assert res["restored_count"] == 1
    fake_proc.nice.assert_called_once_with(0)
    fake_proc.ionice.assert_called_once_with(2, 4)


def test_watchdog_sleep_jump_battery_and_recursive_tree() -> None:
    assert engine._detect_sleep_jump(100.0, 10.0, 105.0, 15.0) is None
    assert engine._detect_sleep_jump(100.0, 10.0, 190.0, 15.0) == 85.0

    with patch("scripts.engine.psutil.sensors_battery", return_value=SimpleNamespace(power_plugged=False, percent=64.2)):
        on_batt, pct = engine._check_battery_guard()
        assert on_batt is True and pct == 64

    child = MagicMock()
    parent = MagicMock()
    parent.children.return_value = [child]
    with patch("scripts.engine.psutil.wait_procs", return_value=([], [])):
        engine._terminate_process_tree(parent, timeout_s=1.0)
    child.terminate.assert_called_once()
    parent.terminate.assert_called_once()


@pytest.mark.asyncio
async def test_proxy_tps_guard_diagnoses_low_tps_after_two_turns() -> None:
    cfg = RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        tps_alert_threshold=20.0,
        system1=System1Config(enabled=False),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:8081/v1",
                model="qwen4-35b-a3b",
                is_local=True,
            )
        },
    )

    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "timings": {"prompt_n": 900, "cache_n": 100, "predicted_per_second": 14.2},
            },
        )

    probe_snap = GpuSnapshot(available=True, temp_c=88, throttle_reasons=["sw_thermal_slowdown"])
    db = TelemetryDB(":memory:")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=db,
            tool_trimmer=CacheSafeToolTrimmer(),
            resource_probe=lambda: (probe_snap, 2.1, True),
        )
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "ciao"}], stream=False)
        dec = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.HEURISTIC_FASTPATH,
            reason="unified",
            router_latency_ms=1.0,
            complexity=ComplexityClass.STANDARD,
            tool_profile=ToolProfile.CORE,
        )

        resp1 = await proxy.execute("t1", "s1", req, dec, cfg, 1000, False)
        assert resp1.headers["X-SysRouter-Decode-TPS"] == "14.20"
        assert resp1.headers["X-SysRouter-Cache-Hit"] == "0.1000"
        assert proxy._low_tps_streak == 1
        assert proxy._last_tps_diagnosis == []

        await proxy.execute("t2", "s1", req, dec, cfg, 1000, False)
        assert proxy._low_tps_streak == 2
        assert "THERMAL_THROTTLING" in proxy._last_tps_diagnosis
        assert "RAM_PAGING" in proxy._last_tps_diagnosis
        assert "POWER_CAP_OR_BATTERY" in proxy._last_tps_diagnosis
        assert "PREFIX_CACHE_MISS" in proxy._last_tps_diagnosis
    db.close()


def test_tune_candidate_guardrail_and_ranking(tmp_path: Path) -> None:
    preset = engine.load_preset(engine.DEFAULT_PRESET)

    # Guardrail #33673: vieta --spec-draft-n-max >= 2
    with pytest.raises(ValueError, match="Guardrail #33673"):
        engine._build_tune_candidate_cmd(
            preset,
            "iq4_xs",
            ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"],
            llama_bin="llama-server",
            models_dir_override=tmp_path,
        )

    # Rimozione duplicati: -t e --spec-type non devono duplicarsi nel comando finale
    cmd, _, _ = engine._build_tune_candidate_cmd(
        preset,
        "iq4_xs",
        ["-t", "10", "--fit", "on", "--spec-type", "draft-mtp", "--spec-draft-n-max", "1"],
        llama_bin="llama-server",
        models_dir_override=tmp_path,
    )
    assert cmd.count("--spec-type") == 1
    assert cmd.count("--fit") == 1

    # Ranking: scarta RAM < 3.2 GiB, VRAM < 1.0 GiB e ok=False; ordina per decode_tps desc
    ranked = engine._rank_tune_results(
        [
            {"name": "too_little_ram", "ok": True, "decode_tps": 35.0, "ttft_cached_s": 1.0, "min_ram_free_gib": 2.5, "min_vram_free_gib": 1.5},
            {"name": "too_little_vram", "ok": True, "decode_tps": 32.0, "ttft_cached_s": 1.0, "min_ram_free_gib": 5.0, "min_vram_free_gib": 0.4},
            {"name": "crashed", "ok": False, "decode_tps": 40.0, "ttft_cached_s": 1.0, "min_ram_free_gib": 6.0, "min_vram_free_gib": 2.0},
            {"name": "valid_slower", "ok": True, "decode_tps": 23.0, "ttft_cached_s": 1.1, "min_ram_free_gib": 5.2, "min_vram_free_gib": 1.3},
            {"name": "valid_winner", "ok": True, "decode_tps": 27.5, "ttft_cached_s": 1.2, "min_ram_free_gib": 4.8, "min_vram_free_gib": 1.2},
        ],
        min_free_ram_gib=3.2,
        min_free_vram_gib=1.0,
    )
    assert [r["name"] for r in ranked] == ["valid_winner", "valid_slower"]
