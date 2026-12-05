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
    assert preset["default_variant"] == "iq4_xs"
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
