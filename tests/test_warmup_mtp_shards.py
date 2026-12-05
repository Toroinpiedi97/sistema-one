from __future__ import annotations

import hashlib
import os
import stat
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from app.system.control_recipes import detect_installed_variants
from app.system.diagnostics import find_unsafe_mtp_depth, probe_llama_capabilities, run_doctor
from app.system.model_shards import resolve_variant_files, variant_files_status
from scripts import engine, setup_model


def _make_fake_llama_bin(tmp_path: Path, *, supports_mtp: bool) -> Path:
    mtp_flag = "--spec-type TYPE none draft-mtp --spec-draft-n-max N" if supports_mtp else "--ctx-size N"
    if os.name == "nt":
        p = tmp_path / "fake_llama.cmd"
        p.write_text(
            "@echo off\r\n"
            'if "%1"=="--version" goto ver\r\n'
            f"echo usage: llama-server --jinja {mtp_flag}\r\n"
            "exit /b 0\r\n"
            ":ver\r\n"
            "echo version: 13100 abcdef\r\n"
            "exit /b 0\r\n",
            encoding="utf-8",
        )
        return p

    p = tmp_path / "fake_llama.sh"
    p.write_text(
        "#!/usr/bin/env bash\n"
        'if [[ "${1:-}" == "--version" ]]; then\n'
        '  echo "version: 13100 (abcdef)"\n'
        "  exit 0\n"
        "fi\n"
        f'echo "usage: llama-server --jinja {mtp_flag}"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return p


def test_warmup_policy_respects_battery_ram_and_flag() -> None:
    preset = {"preflight": {"min_free_ram_gib": 16.0}}

    ok_ac, _ = engine.should_run_warmup(preset, enabled=True, ram_free_gib=22.0, on_battery=False)
    assert ok_ac is True

    ok_batt, reason_batt = engine.should_run_warmup(preset, enabled=True, ram_free_gib=22.0, on_battery=True)
    assert ok_batt is False
    assert "batteria" in reason_batt

    ok_ram, reason_ram = engine.should_run_warmup(preset, enabled=True, ram_free_gib=15.0, on_battery=False)
    assert ok_ram is False
    assert "RAM" in reason_ram

    ok_off, reason_off = engine.should_run_warmup(preset, enabled=False, ram_free_gib=24.0, on_battery=False)
    assert ok_off is False
    assert "--no-warmup" in reason_off


def test_background_warmup_tiny_call_and_busy_skip() -> None:
    called: list[dict[str, Any]] = []
    logs: list[str] = []

    class _FakeResp:
        status_code = 200

    def fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> _FakeResp:
        called.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _FakeResp()

    # Skip immediato se l'IDE ha già una richiesta attiva
    stop_ev = threading.Event()
    t_busy = engine.start_background_warmup(
        "http://127.0.0.1:8081",
        "secret",
        stop_ev,
        is_busy_fn=lambda: True,
        http_post=fake_post,
        log_fn=logs.append,
    )
    t_busy.join(timeout=3.0)
    assert called == []
    assert any("già attiva" in line for line in logs)

    # Chiamata tiny max_tokens=1, enable_thinking=False quando idle
    t_ok = engine.start_background_warmup(
        "http://127.0.0.1:8081",
        "secret",
        stop_ev,
        is_busy_fn=lambda: False,
        http_post=fake_post,
        log_fn=logs.append,
    )
    t_ok.join(timeout=3.0)
    assert len(called) == 1
    assert called[0]["json"]["max_tokens"] == 1
    assert called[0]["json"]["cache_prompt"] is False
    assert called[0]["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert any("0 MB disco" in line for line in logs)


def test_mtp_guardrail_runtime_and_doctor_capability_probe(tmp_path: Path) -> None:
    assert find_unsafe_mtp_depth(["--spec-type", "draft-mtp", "--spec-draft-n-max", "1"]) is None
    assert find_unsafe_mtp_depth(["--spec-draft-n-max=2"]) == 2
    assert find_unsafe_mtp_depth(["--spec-draft-n-max", "3"]) == 3

    with pytest.raises(ValueError, match="#33673"):
        engine._enforce_mtp_guardrail(["llama-server", "--spec-draft-n-max", "2"])

    bin_mtp = _make_fake_llama_bin(tmp_path, supports_mtp=True)
    caps_yes = probe_llama_capabilities(str(bin_mtp))
    assert caps_yes["supports_mtp"] is True
    assert caps_yes["supports_jinja"] is True

    sub_dir = tmp_path / "no_mtp"
    sub_dir.mkdir()
    bin_no = _make_fake_llama_bin(sub_dir, supports_mtp=False)
    caps_no = probe_llama_capabilities(str(bin_no))
    assert caps_no["supports_mtp"] is False


def test_multishard_gguf_resolution_doctor_recipes_and_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    s1 = models_dir / "qwen4-UD-Q4_K_XL-00001-of-00002.gguf"
    s2 = models_dir / "qwen4-UD-Q4_K_XL-00002-of-00002.gguf"
    old_single = models_dir / "old-single.gguf"
    s1.write_bytes(b"shard-one-payload")
    old_single.write_bytes(b"old-model-bytes")

    sha1 = hashlib.sha256(b"shard-one-payload").hexdigest()
    sha2 = hashlib.sha256(b"shard-two-payload").hexdigest()

    preset_data = {
        "name": "qwen4-test",
        "default_variant": "ud_q4_xl",
        "models_dir": str(models_dir),
        "min_llama_build": 12969,
        "llama_host": "127.0.0.1",
        "llama_port": 18081,
        "router_config": "profiles/config.omen_qwen4.yaml",
        "preflight": {"min_free_vram_gib": 0.0, "min_free_ram_gib": 0.0, "min_disk_margin_gb": 0.0},
        "base_args": ["-c", "32768", "--no-mmproj", "--spec-type", "none"],
        "variants": {
            "ud_q4_xl": {
                "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
                "revision": "main",
                "filename": s1.name,
                "files": [
                    {"filename": s1.name, "sha256": sha1},
                    {"filename": s2.name, "sha256": sha2},
                ],
                "expected_size_gb": 0.001,
                "extra_args": [],
            },
            "single_old": {
                "repo_id": "bartowski/old",
                "revision": "main",
                "filename": old_single.name,
                "expected_size_gb": 0.001,
                "extra_args": [],
            },
        },
    }
    preset_path = tmp_path / "preset_multi.yaml"
    preset_path.write_text(yaml.safe_dump(preset_data), encoding="utf-8")

    # 1. Solo shard 1/2 presente -> incompleto ovunque (anche in engine._run_preflight!)
    entries = resolve_variant_files(preset_data["variants"]["ud_q4_xl"])
    assert len(entries) == 2
    ok_all, present, missing, _ = variant_files_status(models_dir, preset_data["variants"]["ud_q4_xl"])
    assert ok_all is False
    assert len(present) == 1
    assert missing == [s2.name]

    with pytest.raises(RuntimeError, match="Shard GGUF mancanti"):
        engine._run_preflight(
            preset_data,
            s1,
            direct=True,
            router_port=59995,
            skip_preflight=True,
            variant_cfg=preset_data["variants"]["ud_q4_xl"],
        )

    det_inc = detect_installed_variants(preset_path, models_dir_override=models_dir)
    ud_row = next(v for v in det_inc["variants"] if v["name"] == "ud_q4_xl")
    assert ud_row["installed"] is False
    assert ud_row["missing_shards"] == [s2.name]

    fake_bin = _make_fake_llama_bin(tmp_path, supports_mtp=True)
    doc_inc = run_doctor(preset_path, "ud_q4_xl", llama_bin=str(fake_bin), models_dir_override=models_dir)
    model_chk = next(c for c in doc_inc["checks"] if c["name"] == "model_file")
    mtp_chk = next(c for c in doc_inc["checks"] if c["name"] == "mtp_readiness")
    assert model_chk["status"] == "FAIL"
    assert s2.name in model_chk["detail"]
    assert mtp_chk["status"] == "PASS"

    # 2. Download del solo shard mancante + --replace rimuove la vecchia variante + SHA256 su entrambi
    downloaded: list[str] = []

    def fake_run(cmd: list[str], check: bool = False):
        fname = cmd[3]
        downloaded.append(fname)
        (models_dir / fname).write_bytes(b"shard-two-payload")

        class _Done:
            returncode = 0

        return _Done()

    monkeypatch.setattr(setup_model, "find_hf_cli", lambda: ["hf", "download"])
    monkeypatch.setattr(setup_model.subprocess, "run", fake_run)

    primary_path = setup_model.download_and_verify(
        preset_path,
        "ud_q4_xl",
        models_dir_override=models_dir,
        replace_others=True,
    )
    assert primary_path == s1
    assert downloaded == [s2.name]
    assert not old_single.exists()

    # 3. Ora entrambi gli shard sono presenti e verificati (preflight, recipes, doctor)
    engine._run_preflight(
        preset_data,
        s1,
        direct=True,
        router_port=59995,
        skip_preflight=True,
        variant_cfg=preset_data["variants"]["ud_q4_xl"],
    )

    det_ok = detect_installed_variants(preset_path, models_dir_override=models_dir)
    ud_row_ok = next(v for v in det_ok["variants"] if v["name"] == "ud_q4_xl")
    assert ud_row_ok["installed"] is True
    assert ud_row_ok["shard_count"] == 2

    doc_ok = run_doctor(
        preset_path,
        "ud_q4_xl",
        llama_bin=str(fake_bin),
        models_dir_override=models_dir,
        verify_sha256=True,
    )
    model_chk_ok = next(c for c in doc_ok["checks"] if c["name"] == "model_file")
    assert model_chk_ok["status"] == "PASS"
    assert "2 shard" in model_chk_ok["detail"]
