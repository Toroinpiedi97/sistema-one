from __future__ import annotations

import ctypes
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.backends.proxy import InferenceProxy, UpstreamStatusError
from app.config import BackendKind, RouterConfig, RoutingMode, TierConfig
from app.router.consult import ArchitectConsultant
from app.router.pruner import MonotonicContextPruner
from app.schemas import ChatCompletionRequest, RouteDecision, RoutingSource, TierName
from app.state.residency import ResidencyManager
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB
from app.system.control_recipes import DEFAULT_PRESET, get_system_state
from app.system.diagnostics import run_doctor
from app.system.model_fit import estimate_kv_cache_gib, estimate_model_fit, extract_ctx_and_kv_from_args
from app.system.optimizer import GpuSnapshot, ResourceOptimizer
from app.system.win_runtime import (
    CREATE_SUSPENDED,
    ES_CONTINUOUS,
    ES_SYSTEM_REQUIRED,
    KeepAwake,
    WindowsJobController,
    disable_power_throttling,
    get_windows_commit_status,
)
from scripts import control


def test_keep_awake_refcount_hold_and_close() -> None:
    calls: list[int] = []
    ev_held = threading.Event()
    ev_released = threading.Event()

    def fake_call(flags: int) -> int:
        calls.append(flags)
        if flags == (ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            ev_held.set()
        elif flags == ES_CONTINUOUS and ev_held.is_set():
            ev_released.set()
        return flags

    ka = KeepAwake(call=fake_call)
    ka.acquire()
    assert ev_held.wait(timeout=2.0)
    ka.acquire()
    assert ka.active_count == 2
    ka.release()
    assert ka.active_count == 1
    time.sleep(0.05)
    assert not ev_released.is_set()

    ka.release()
    assert ev_released.wait(timeout=2.0)
    assert ka.active_count == 0

    with ka.hold():
        assert ka.active_count == 1
    assert ka.active_count == 0

    ka.close()
    assert calls[0] == (ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    assert calls[-1] == ES_CONTINUOUS


def test_windows_job_controller_and_power_throttling_fallback() -> None:
    # Su POSIX (o senza kernel32): no-op sicuro
    if control.os.name != "nt" if hasattr(control, "os") else True:
        noop_job = WindowsJobController(kernel32=None, force_windows=False)
        if noop_job._is_win is False:
            assert noop_job.active is False
            assert noop_job.terminate() is False

    # Fake Win32 kernel32 per verificare Win11 -> Win10 fallback, CREATE_SUSPENDED, assign e resume
    seen_masks: list[int] = []
    assigned: list[tuple[int, int]] = []
    resumed_pids: list[int] = []
    terminated: list[int] = []
    closed: list[int] = []

    class _FakeKernel32:
        def CreateJobObjectW(self, _sa: Any, _name: Any) -> int:
            return 0x1_0000_0042  # Handle > 32-bit per verificare assenza troncamento

        def SetInformationJobObject(self, job: int, info_class: int, _info: Any, _size: int) -> int:
            assert job == 0x1_0000_0042
            assert info_class == 9
            return 1

        def GetCurrentProcess(self) -> int:
            return 0xCAFE

        def SetProcessInformation(self, _handle: int, info_class: int, ptr: Any, _size: int) -> int:
            assert info_class == 4
            # Legge ControlMask dal puntatore ctypes.byref(_PowerThrottlingState)
            st = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * 3)).contents
            mask = int(st[1])
            seen_masks.append(mask)
            # Simula Windows 10 che rifiuta 0x5 (EXECUTION_SPEED | IGNORE_TIMER_RESOLUTION) e accetta 0x1
            return 1 if mask == 0x1 else 0

        def AssignProcessToJobObject(self, job: int, proc_handle: int) -> int:
            assigned.append((job, proc_handle))
            return 1

        def TerminateJobObject(self, job: int, _code: int) -> int:
            terminated.append(job)
            return 1

        def CloseHandle(self, handle: int) -> int:
            closed.append(handle)
            return 1

        def resume_pid(self, pid: int) -> bool:
            resumed_pids.append(pid)
            return True

    fk = _FakeKernel32()
    assert disable_power_throttling(kernel32=fk) is True
    assert seen_masks == [0x5, 0x1]

    job = WindowsJobController(kernel32=fk, force_windows=True)
    assert job.active is True

    captured_kwargs: dict[str, Any] = {}

    class _FakeProc:
        def __init__(self, args: list[str], **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)
            self.pid = 4321
            self._handle = 0x2_0000_0099

    proc = job.start_contained(["llama-server.exe"], popen_cls=_FakeProc)
    assert proc.pid == 4321
    assert captured_kwargs["creationflags"] & CREATE_SUSPENDED
    assert assigned == [(0x1_0000_0042, 0x2_0000_0099)]
    if hasattr(fk, "resume_pid") and job._is_win and __import__("os").name != "nt":
        assert resumed_pids == [4321]
    assert job.terminate() is True
    assert terminated == [0x1_0000_0042]
    job.close()
    assert 0x1_0000_0042 in closed


def test_windows_commit_limit_and_doctor_checks(tmp_path: Path) -> None:
    gib = 1024**3
    commit_low = get_windows_commit_status(
        raw_reader=lambda: {
            "ullTotalPageFile": 40 * gib,
            "ullAvailPageFile": 3 * gib,
            "ullTotalPhys": 32 * gib,
            "ullAvailPhys": 18 * gib,
        }
    )
    assert commit_low == {
        "commit_limit_gib": 40.0,
        "commit_avail_gib": 3.0,
        "commit_used_gib": 37.0,
        "ram_total_gib": 32.0,
        "ram_avail_gib": 18.0,
    }

    # Verifica integrazione in run_doctor (win_commit_limit WARN + model_fit)
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / "fake.gguf").write_bytes(b"GGUF-DATA")
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    router_cfg = tmp_path / "router.yaml"
    router_cfg.write_text(
        yaml.safe_dump(
            {
                "host": "127.0.0.1",
                "port": 49111,
                "routing_mode": "unified",
                "tiers": {
                    "worker_fast": {
                        "backend": "llama_cpp",
                        "base_url": "http://127.0.0.1:49112/v1",
                        "model": "qwen4-fake",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    preset = tmp_path / "preset.yaml"
    preset.write_text(
        yaml.safe_dump(
            {
                "name": "fake",
                "default_variant": "iq4_xs",
                "models_dir": str(models_dir),
                "min_llama_build": 0,
                "llama_host": "127.0.0.1",
                "llama_port": 49112,
                "router_config": str(router_cfg),
                "preflight": {"min_free_ram_gib": 0.1, "min_free_vram_gib": 0.0},
                "base_args": ["-c", "32768", "-np", "1", "-ctk", "q8_0", "--load-mode", "mmap", "-ot", "per_layer_token_embd=CPU"],
                "variants": {"iq4_xs": {"filename": "fake.gguf", "expected_size_gb": 32.3, "extra_args": []}},
            }
        ),
        encoding="utf-8",
    )

    rep_low = run_doctor(
        preset,
        "iq4_xs",
        models_dir_override=models_dir,
        runtime_dir=rt_dir,
        commit_reader=lambda: {
            "ullTotalPageFile": 40 * gib,
            "ullAvailPageFile": 3 * gib,
            "ullTotalPhys": 32 * gib,
            "ullAvailPhys": 18 * gib,
        },
    )
    by_name = {c["name"]: c for c in rep_low["checks"]}
    assert by_name["win_commit_limit"]["status"] == "WARN"
    assert "0xC0000409" in by_name["win_commit_limit"]["detail"]
    assert "model_fit" in by_name
    assert rep_low["model_fit"]["kv_cache_gib"] == pytest.approx(0.322, abs=0.01)

    rep_ok = run_doctor(
        preset,
        "iq4_xs",
        models_dir_override=models_dir,
        runtime_dir=rt_dir,
        commit_reader=lambda: {
            "ullTotalPageFile": 64 * gib,
            "ullAvailPageFile": 42 * gib,
            "ullTotalPhys": 32 * gib,
            "ullAvailPhys": 24 * gib,
        },
    )
    by_name_ok = {c["name"]: c for c in rep_ok["checks"]}
    assert by_name_ok["win_commit_limit"]["status"] == "PASS"


def test_qwen4_model_fit_kv_geometry_and_labels() -> None:
    kv_q8, gdn = estimate_kv_cache_gib(32768, "q8_0", 1)
    kv_fp16, _ = estimate_kv_cache_gib(32768, "fp16", 1)
    assert kv_q8 == pytest.approx(0.322, abs=0.005)
    assert kv_fp16 == pytest.approx(0.625, abs=0.005)
    assert gdn == pytest.approx(63.0 / 1024.0, abs=0.001)

    preset = yaml.safe_load(DEFAULT_PRESET.read_text(encoding="utf-8"))
    ctx, kv_t, slots, ple_mmap = extract_ctx_and_kv_from_args(preset["base_args"])
    assert (ctx, kv_t, slots, ple_mmap) == (32768, "q8_0", 1, True)

    # Su RTX 5070 Ti (11 GiB VRAM libera) + 22 GiB RAM libera -> iq4_xs entra bene
    fit_good = estimate_model_fit(preset, "iq4_xs", vram_free_gib=11.0, ram_free_gib=22.0, commit_avail_gib=38.0)
    assert fit_good["fit_label"] == "fits"
    assert fit_good["ple_mmap_gib"] > 0

    # Con RAM libera moderata (13.5 GiB) -> stretto
    fit_tight = estimate_model_fit(preset, "iq4_xs", vram_free_gib=11.0, ram_free_gib=13.5, commit_avail_gib=30.0)
    assert fit_tight["fit_label"] == "tight"

    # q5_k_m (43.2 GB) su 11 GiB VRAM + 16 GiB RAM -> no_fit (rischio OOM)
    fit_oom = estimate_model_fit(preset, "q5_k_m", vram_free_gib=11.0, ram_free_gib=16.0, commit_avail_gib=20.0)
    assert fit_oom["fit_label"] == "no_fit"


def test_control_recipes_gpu_snapshot_bugfix_and_model_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rt_dir = tmp_path / "rt"
    rt_dir.mkdir()
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    fake_gpu = GpuSnapshot(
        available=True,
        name="NVIDIA GeForce RTX 5070 Ti Laptop GPU",
        vram_total_mb=12288,
        vram_used_mb=1500,
        vram_free_mb=10788,
        temp_c=55,
        pstate="P2",
        power_draw_w=42.5,
        power_limit_w=140.0,
    )
    monkeypatch.setattr(ResourceOptimizer, "_query_nvidia_smi", lambda _self: fake_gpu)
    st = get_system_state(DEFAULT_PRESET, runtime_dir=rt_dir, models_dir_override=models_dir)
    assert st["gpu"] is not None
    assert st["gpu"]["vram_used_mib"] == 1500
    assert st["gpu"]["vram_free_mib"] == 10788
    assert st["gpu"]["vram_total_mib"] == 12288
    assert st["gpu"]["temp_c"] == 55
    assert st["model_fit"]["variant"] == "iq4_xs"
    assert all("fit" in v for v in st["variants"])

    # Quando available=False, state["gpu"] deve essere None (non valori 0 fittizi)
    monkeypatch.setattr(ResourceOptimizer, "_query_nvidia_smi", lambda _self: GpuSnapshot(available=False))
    st_nogpu = get_system_state(DEFAULT_PRESET, runtime_dir=rt_dir, models_dir_override=models_dir)
    assert st_nogpu["gpu"] is None


@pytest.mark.asyncio
async def test_live_telemetry_ring_proxy_endpoint_and_no_admin_token_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ring = LiveTelemetryRing(maxlen=32)
    ka_calls: list[int] = []
    ka = KeepAwake(call=lambda flags: ka_calls.append(flags))

    def _handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content.decode("utf-8"))
        if "fail_now" in str(body):
            return httpx.Response(500, text="boom")
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "timings": {"prompt_n": 100, "cache_n": 900, "predicted_per_second": 32.0},
            },
        )

    cfg = RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        sqlite_path=str(tmp_path / "tel.db"),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:9999/v1",
                model="qwen4",
            )
        },
    )
    tel = TelemetryDB(cfg.sqlite_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=tel,
            live_ring=ring,
            keep_awake=ka,
        )
        # 1. Richiesta normale
        dec = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.HEURISTIC_FASTPATH,
            reason="ok",
            router_latency_ms=1.0,
        )
        req = ChatCompletionRequest(messages=[{"role": "user", "content": "ciao"}], stream=False)
        await proxy.execute("req-normal-1", "s1", req, dec, cfg, 10, False)

        # 2. Richiesta sidecar (non deve inquinare avg_decode_tps)
        dec_sc = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.SIDECAR_BYPASS,
            reason="sidecar",
            router_latency_ms=1.0,
        )
        await proxy.execute("req-sidecar-1", "sidecar", req, dec_sc, cfg, 10, False)

        # 3. Errore upstream (active_requests e keep_awake devono tornare comunque a 0)
        req_err = ChatCompletionRequest(messages=[{"role": "user", "content": "fail_now"}], stream=False)
        with pytest.raises(UpstreamStatusError):
            await proxy.execute("req-err-1", "s1", req_err, dec, cfg, 10, False)

    tel.close()
    ka.close()

    snap = ring.snapshot()
    assert snap["active_requests"] == 0
    assert snap["total_completed"] == 3
    assert snap["avg_decode_tps"] == 32.0
    assert snap["avg_cache_hit_ratio"] == pytest.approx(0.9, abs=0.001)
    assert ka.active_count == 0
    assert all("ciao" not in str(r) for r in snap["recent"])

    # Endpoint /v1/admin/live-telemetry protetto da admin token
    from app import main as app_main

    monkeypatch.setenv("SYSROUTER_ADMIN_TOKEN", "top-secret-admin-xyz")
    monkeypatch.setattr(app_main, "live_ring", ring)
    api_client = TestClient(app_main.app)
    assert api_client.get("/v1/admin/live-telemetry").status_code == 401
    ok_resp = api_client.get(
        "/v1/admin/live-telemetry",
        headers={"Authorization": "Bearer top-secret-admin-xyz"},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["total_completed"] == 3

    # Verifica che il Control Center WebUI non esponga MAI il token admin nell'HTML o in /api/state
    ui_app = control.create_control_app(
        DEFAULT_PRESET,
        state_provider=lambda: {
            **get_system_state(DEFAULT_PRESET, runtime_dir=tmp_path / "rt2", models_dir_override=tmp_path / "m2"),
            "engine_running": True,
            "live_telemetry": snap,
        },
        ui_token="ui-csrf-token",
    )
    ui_client = TestClient(ui_app, base_url="http://127.0.0.1:4040")
    html = ui_client.get("/").text
    state_json = ui_client.get("/api/state").text
    assert "top-secret-admin-xyz" not in html
    assert "top-secret-admin-xyz" not in state_json
    assert '"avg_decode_tps":32.0' in state_json or '"avg_decode_tps": 32.0' in state_json


def test_audit_bugfixes_replace_safety_utf8_security_bench_down_and_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from app.security import require_admin_auth, write_secret_file
    from scripts import engine, setup_model

    # 1. setup_model --replace NON deve cancellare il modello funzionante se manca hf CLI o spazio disco
    preset_path = tmp_path / "preset.yaml"
    preset_path.write_text(
        yaml.safe_dump(
            {
                "name": "p",
                "default_variant": "v1",
                "models_dir": str(tmp_path),
                "preflight": {"min_disk_margin_gb": 5.0},
                "variants": {
                    "v1": {"repo_id": "o/r", "filename": "v1.gguf", "expected_size_gb": 10.0},
                    "v2": {"repo_id": "o/r", "filename": "v2.gguf", "expected_size_gb": 15.0},
                },
            }
        ),
        encoding="utf-8",
    )
    existing_model = tmp_path / "v1.gguf"
    existing_model.write_bytes(b"KEEP-SAFE")

    with (
        patch("scripts.setup_model.check_disk_space", return_value=(False, 2.0)),
    ):
        with pytest.raises(RuntimeError, match="Spazio disco insufficiente"):
            setup_model.download_and_verify(preset_path, "v2", models_dir_override=tmp_path, replace_others=True)
    assert existing_model.exists()

    with (
        patch("scripts.setup_model.check_disk_space", return_value=(True, 100.0)),
        patch("scripts.setup_model.find_hf_cli", side_effect=RuntimeError("hf mancante")),
    ):
        with pytest.raises(RuntimeError, match="hf mancante"):
            setup_model.download_and_verify(preset_path, "v2", models_dir_override=tmp_path, replace_others=True)
    assert existing_model.exists()

    # 2. control._utf8_subprocess_env imposta PYTHONUTF8=1 e PYTHONIOENCODING=utf-8
    utf8_env = control._utf8_subprocess_env()
    assert utf8_env["PYTHONUTF8"] == "1"
    assert utf8_env["PYTHONIOENCODING"] == "utf-8"

    # 3. engine.cmd_down pulisce lock stantio e admin.token anche senza engine.pid
    rt = tmp_path / "rt_down"
    rt.mkdir()
    pid_f = rt / "engine.pid"
    lock_f = rt / "engine.lock"
    stop_f = rt / "engine.stop"
    tok_f = rt / "admin.token"
    gpu_f = rt / "gpu_state.json"
    lock_f.write_text(json.dumps({"pid": 999999, "create_time": 1.0}), encoding="utf-8")
    tok_f.write_text("stale-tok\n", encoding="utf-8")

    monkeypatch.setattr(engine, "RUNTIME_DIR", rt)
    monkeypatch.setattr(engine, "PID_FILE", pid_f)
    monkeypatch.setattr(engine, "LOCK_FILE", lock_f)
    monkeypatch.setattr(engine, "STOP_FILE", stop_f)
    monkeypatch.setattr(engine, "ADMIN_TOKEN_FILE", tok_f)
    monkeypatch.setattr(engine, "GPU_STATE_FILE", gpu_f)
    assert engine.cmd_down(SimpleNamespace()) == 0
    assert not lock_f.exists()
    assert not tok_f.exists()

    # 4. security.py: write_secret_file 0600 su POSIX + require_admin_auth rifiuta Host vuoto (403)
    sec_file = tmp_path / "s.token"
    write_secret_file(sec_file, "abc123")
    if os.name != "nt":
        assert (sec_file.stat().st_mode & 0o777) == 0o600
    monkeypatch.setenv("SYSROUTER_ADMIN_TOKEN", "abc123")
    from fastapi import HTTPException

    fake_req = SimpleNamespace(headers={})
    with pytest.raises(HTTPException) as exc_info:
        require_admin_auth(fake_req, authorization="Bearer abc123", origin=None)  # type: ignore[arg-type]
    assert exc_info.value.status_code == 403

    # 5. bench default punta al router :4000 e inoltra Authorization Bearer se LLAMA_API_KEY è impostata
    bench_ns = engine.build_parser().parse_args(["bench"])
    assert bench_ns.url == "http://127.0.0.1:4000"
    assert bench_ns.model == "sysrouter/auto"

    seen_headers: list[dict[str, str]] = []

    def _capture_post(url: str, json: dict[str, Any], timeout: float, headers: dict[str, str] | None = None) -> Any:
        seen_headers.append(headers or {})
        r = SimpleNamespace(status_code=200)
        r.raise_for_status = lambda: None
        r.json = lambda: {"timings": {"prompt_n": 100, "cache_n": 900, "prompt_ms": 100.0, "predicted_per_second": 30.0}}
        return r

    monkeypatch.setenv("LLAMA_API_KEY", "ephemeral-k")
    with (
        patch("scripts.engine.httpx.post", side_effect=_capture_post),
        patch("scripts.engine._sample_resources", return_value=(8000, 10.0)),
    ):
        rc_b = engine.cmd_bench(
            SimpleNamespace(preset=preset_path, url="http://127.0.0.1:4000", model="sysrouter/auto", runs=2, no_gate=True)
        )
    assert rc_b == 0
    assert seen_headers and seen_headers[0].get("Authorization") == "Bearer ephemeral-k"

    # 6. model_fit: no_fit causato solo da Commit Limit basso NON emette warning contraddittorio su RAM < 2 GiB
    real_preset = yaml.safe_load(DEFAULT_PRESET.read_text(encoding="utf-8"))
    fit_commit = estimate_model_fit(real_preset, "iq4_xs", vram_free_gib=11.0, ram_free_gib=22.0, commit_avail_gib=4.0)
    assert fit_commit["fit_label"] == "no_fit"
    assert all("< 2.0 GiB" not in w for w in fit_commit["warnings"])
    assert any("Commit Windows" in w for w in fit_commit["warnings"])

