from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from scripts import engine, setup_model


def test_qwen4_preset_is_valid_and_safe() -> None:
    preset = setup_model.load_preset(setup_model.DEFAULT_PRESET)
    assert preset["default_variant"] == "q5_k_m"
    assert "q5_k_m" in preset["variants"]
    assert "iq4_xs" in preset["variants"]
    assert "q4_k_m" in preset["variants"]
    assert "base_iq4_xs" in preset["variants"]

    args = [str(a) for a in preset["base_args"]]
    assert "--no-mmproj" in args
    assert "per_layer_token_embd=CPU" in args
    # Guardrail #33673: mai --spec-draft-n-max >= 2
    if "--spec-draft-n-max" in args:
        idx = args.index("--spec-draft-n-max")
        assert int(args[idx + 1]) <= 1


def test_setup_model_sha256_verification_ok_and_mismatch(tmp_path: Path) -> None:
    gguf_file = tmp_path / "dummy.gguf"
    gguf_file.write_bytes(b"fake-gguf-payload-12345")
    good_sha = hashlib.sha256(b"fake-gguf-payload-12345").hexdigest()

    preset_path = tmp_path / "preset.yaml"
    preset_data = {
        "name": "dummy",
        "default_variant": "v1",
        "models_dir": str(tmp_path),
        "variants": {
            "v1": {
                "repo_id": "owner/repo",
                "revision": "abc123",
                "filename": "dummy.gguf",
                "expected_size_gb": 0.001,
                "sha256": good_sha,
            }
        },
    }
    preset_path.write_text(yaml.safe_dump(preset_data), encoding="utf-8")

    # Verifica OK
    out = setup_model.download_and_verify(
        preset_path, "v1", models_dir_override=tmp_path, verify_only=True
    )
    assert out == gguf_file

    # Verifica MISMATCH -> RuntimeError
    preset_data["variants"]["v1"]["sha256"] = "0" * 64
    preset_path.write_text(yaml.safe_dump(preset_data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA256 MISMATCH"):
        setup_model.download_and_verify(
            preset_path, "v1", models_dir_override=tmp_path, verify_only=True
        )


def test_setup_model_blocks_on_insufficient_disk(tmp_path: Path) -> None:
    preset_path = tmp_path / "preset.yaml"
    preset_data = {
        "name": "huge",
        "default_variant": "v1",
        "models_dir": str(tmp_path),
        "preflight": {"min_disk_margin_gb": 5.0},
        "variants": {
            "v1": {
                "repo_id": "owner/repo",
                "revision": "main",
                "filename": "missing.gguf",
                "expected_size_gb": 999999.0,
            }
        },
    }
    preset_path.write_text(yaml.safe_dump(preset_data), encoding="utf-8")

    with pytest.raises(RuntimeError, match="Spazio disco insufficiente"):
        setup_model.download_and_verify(preset_path, "v1", models_dir_override=tmp_path)


def test_engine_build_llama_command_and_preflight(tmp_path: Path) -> None:
    preset = setup_model.load_preset(setup_model.DEFAULT_PRESET)
    cmd, model_path, chosen = engine.build_llama_command(
        preset,
        "iq4_xs",
        llama_bin="/usr/local/bin/llama-server",
        models_dir_override=tmp_path,
    )
    assert chosen == "iq4_xs"
    assert cmd[0] == "/usr/local/bin/llama-server"
    assert str(model_path) in cmd
    assert "--no-mmproj" in cmd

    # Preflight fallisce se il file GGUF non esiste
    with pytest.raises(RuntimeError, match="Modello GGUF non trovato"):
        engine._run_preflight(preset, model_path, direct=True, router_port=4000)


def test_engine_down_restores_ai_focus_from_disk_even_without_pid_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pid_file = tmp_path / "engine.pid"
    fake_lock_file = tmp_path / "engine.lock"
    fake_focus_file = tmp_path / "ai_focus_state.json"

    fake_focus_file.write_text(
        json.dumps({"version": 1, "processes": []}),
        encoding="utf-8",
    )
    fake_pid_file.write_text(
        json.dumps(
            {
                "supervisor_pid": 999999,
                "supervisor_create_time": 123.0,
                "ai_focus_state_file": str(fake_focus_file),
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(engine, "PID_FILE", fake_pid_file)
    monkeypatch.setattr(engine, "LOCK_FILE", fake_lock_file)

    with patch("scripts.engine._proc_matches", return_value=None):
        rc = engine.cmd_down(None)  # type: ignore[arg-type]

    assert rc == 0
    assert not fake_pid_file.exists()
    assert not fake_focus_file.exists()


def test_atomic_lock_blocks_live_owner_and_recovers_stale(tmp_path: Path) -> None:
    lock_file = tmp_path / "engine.lock"

    # Acquisizione pulita
    engine._acquire_lock(lock_file)
    assert lock_file.exists()

    # Con proprietario vivo -> blocca secondo acquisitore
    with patch("scripts.engine._proc_matches", return_value=object()):
        with pytest.raises(RuntimeError, match="Motore già attivo o avvio in corso"):
            engine._acquire_lock(lock_file)

    # Con proprietario morto (lock stantio) -> rimuove e riacquisisce
    lock_file.write_text(json.dumps({"pid": 999999, "create_time": 1.0}), encoding="utf-8")
    with patch("scripts.engine._proc_matches", return_value=None):
        acquired = engine._acquire_lock(lock_file)
    assert acquired == lock_file
    owner = json.loads(lock_file.read_text(encoding="utf-8"))
    assert owner["pid"] > 0


def test_cmd_down_uses_stop_sentinel_and_cleans_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pid = tmp_path / "engine.pid"
    fake_lock = tmp_path / "engine.lock"
    fake_stop = tmp_path / "engine.stop"

    fake_pid.write_text(
        json.dumps({"supervisor_pid": 4242, "supervisor_create_time": 100.0}),
        encoding="utf-8",
    )
    fake_lock.write_text("4242", encoding="utf-8")

    monkeypatch.setattr(engine, "PID_FILE", fake_pid)
    monkeypatch.setattr(engine, "LOCK_FILE", fake_lock)
    monkeypatch.setattr(engine, "STOP_FILE", fake_stop)

    observed_stop_exists = False

    class FakeSup:
        pid = 4242

        def wait(self, timeout: float = 12.0) -> int:
            nonlocal observed_stop_exists
            observed_stop_exists = fake_stop.exists()
            return 0

        def terminate(self) -> None:
            raise AssertionError("Non doveva chiamare terminate() se stop sentinel riesce")

    with patch("scripts.engine._proc_matches", side_effect=[FakeSup(), None, None]):
        rc = engine.cmd_down(None)  # type: ignore[arg-type]

    assert rc == 0
    assert observed_stop_exists is True
    assert not fake_stop.exists()
    assert not fake_pid.exists()
    assert not fake_lock.exists()


def test_preflight_checks_llama_build_and_vram_strict(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from app.system.optimizer import GpuSnapshot

    assert engine._parse_llama_build("version: 12969 (abc1234)") == 12969
    assert engine._parse_llama_build("llama.cpp b13001") == 13001
    assert engine._parse_llama_build("unknown output") is None

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"ok")
    fake_bin = tmp_path / "llama-server"
    fake_bin.write_text("", encoding="utf-8")

    preset = {
        "llama_host": "127.0.0.1",
        "llama_port": 59991,
        "min_llama_build": 12969,
        "preflight": {"min_free_vram_gib": 9.5, "min_free_ram_gib": 1.0},
    }
    low_vram_gpu = GpuSnapshot(available=True, name="RTX 5070 Ti", vram_free_mb=6000)

    with (
        patch("scripts.engine._is_port_free", return_value=True),
        patch("scripts.engine.ResourceOptimizer._query_nvidia_smi", return_value=low_vram_gpu),
        patch(
            "scripts.engine.subprocess.run",
            return_value=SimpleNamespace(stdout="version: 12000 (old)", stderr=""),
        ),
    ):
        # Modalità non strict -> emette warning senza bloccare
        engine._run_preflight(
            preset,
            gguf,
            direct=True,
            router_port=59992,
            llama_bin=str(fake_bin),
            strict_preflight=False,
        )
        # Modalità strict -> blocca con RuntimeError
        with pytest.raises(RuntimeError, match="Preflight fallito"):
            engine._run_preflight(
                preset,
                gguf,
                direct=True,
                router_port=59992,
                llama_bin=str(fake_bin),
                strict_preflight=True,
            )


def test_bench_separates_cold_cached_and_evaluates_q4_gates(tmp_path: Path) -> None:
    from types import SimpleNamespace

    preset_path = tmp_path / "preset.yaml"
    preset_path.write_text(
        yaml.safe_dump(
            {
                "name": "test",
                "default_variant": "v1",
                "bench_gates": {
                    "min_decode_tps": 20.0,
                    "max_ttft_cached_s": 5.0,
                    "max_ttft_cold_16k_s": 60.0,
                    "min_cache_hit_ratio": 0.80,
                },
                "variants": {
                    "v1": {
                        "repo_id": "o/r",
                        "filename": "m.gguf",
                        "expected_size_gb": 1.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    scenario = {"mode": "pass"}

    def fake_post(url: str, json: dict, timeout: float):
        content = json["messages"][0]["content"]
        is_warmup = "Rispondi solo OK." in content
        is_run1 = "Turno 1:" in content
        is_16k = "(16kt)" in content

        if is_warmup:
            timings = {"prompt_n": 10, "cache_n": 0, "prompt_ms": 50.0, "predicted_per_second": 30.0}
        elif scenario["mode"] == "pass":
            if is_run1:
                timings = {
                    "prompt_n": 16000 if is_16k else 1000,
                    "cache_n": 0,
                    "prompt_ms": 20000.0 if is_16k else 1500.0,
                    "predicted_per_second": 26.0,
                }
            else:
                timings = {
                    "prompt_n": 50,
                    "cache_n": 15950 if is_16k else 950,
                    "prompt_ms": 400.0,
                    "predicted_per_second": 28.0,
                }
        else:
            timings = {
                "prompt_n": 16000 if is_16k else 1000,
                "cache_n": 0,
                "prompt_ms": 70000.0 if (is_16k and is_run1) else 8000.0,
                "predicted_per_second": 12.0,
            }

        resp = SimpleNamespace(status_code=200)
        resp.raise_for_status = lambda: None
        resp.json = lambda: {"timings": timings}
        return resp

    bench_args = SimpleNamespace(
        preset=preset_path,
        url="http://127.0.0.1:8081",
        model="qwen4-35b-a3b",
        runs=3,
        no_gate=False,
    )

    with (
        patch("scripts.engine.httpx.post", side_effect=fake_post),
        patch("scripts.engine._sample_resources", return_value=(9100, 7.5)),
    ):
        assert engine.cmd_bench(bench_args) == 0

        scenario["mode"] = "fail"
        assert engine.cmd_bench(bench_args) == 2

        bench_args.no_gate = True
        assert engine.cmd_bench(bench_args) == 0


def test_setup_model_list_and_replace_only_preset_files(tmp_path: Path) -> None:
    preset_path = tmp_path / "preset.yaml"
    preset_path.write_text(
        yaml.safe_dump(
            {
                "name": "p",
                "default_variant": "v1",
                "models_dir": str(tmp_path),
                "variants": {
                    "v1": {"repo_id": "o/r", "filename": "model-v1.gguf", "expected_size_gb": 10.0},
                    "v2": {"repo_id": "o/r", "filename": "model-v2.gguf", "expected_size_gb": 15.0},
                },
            }
        ),
        encoding="utf-8",
    )

    f_v1 = tmp_path / "model-v1.gguf"
    f_v2 = tmp_path / "model-v2.gguf"
    f_unrelated = tmp_path / "custom-other-model.gguf"
    f_v1.write_bytes(b"1111")
    f_v2.write_bytes(b"22222222")
    f_unrelated.write_bytes(b"keep-me")

    _, rows = setup_model.list_variants(preset_path, models_dir_override=tmp_path)
    assert len(rows) == 2
    assert rows[0]["default"] is True and rows[0]["present"] is True

    # Sostituisci mantenendo v2 -> elimina v1, preserva v2 e custom-other-model.gguf
    preset = setup_model.load_preset(preset_path)
    removed, _freed = setup_model.replace_other_preset_variants(preset, "v2", tmp_path)
    assert removed == [f_v1]
    assert not f_v1.exists()
    assert f_v2.exists()
    assert f_unrelated.exists()

