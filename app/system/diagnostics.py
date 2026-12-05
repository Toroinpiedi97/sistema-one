from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

from app.config import ConfigManager
from app.storage.telemetry import redact_secrets
from app.system.gpu_controller import detect_vram_hogs, diagnose_gpu_health
from app.system.model_fit import estimate_model_fit
from app.system.optimizer import ResourceOptimizer
from app.system.win_runtime import get_windows_commit_status

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_RUNTIME_ARTIFACTS = (
    "engine.pid",
    "engine.lock",
    "engine.stop",
    "admin.token",
    "gpu_state.json",
    "ai_focus_state.json",
)


def _load_preset(preset_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(preset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "variants" not in raw:
        raise ValueError(f"Preset non valido: {preset_path}")
    return raw


def _resolve_variant(preset: dict[str, Any], variant_name: str | None) -> tuple[str, dict[str, Any]]:
    chosen = variant_name or str(preset.get("default_variant") or "")
    variants = preset["variants"]
    if chosen not in variants:
        raise ValueError(f"Variante '{chosen}' non trovata. Disponibili: {', '.join(variants.keys())}")
    return chosen, dict(variants[chosen])


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def _parse_llama_build(version_output: str) -> int | None:
    if not version_output:
        return None
    m = re.search(r"(?:version|build)\s*[:=]\s*b?(\d+)", version_output, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_b = re.search(r"\bb(\d{4,6})\b", version_output, re.IGNORECASE)
    if m_b:
        return int(m_b.group(1))
    return None


def _compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def run_doctor(
    preset_path: Path,
    variant_name: str | None = None,
    *,
    llama_bin: str | None = None,
    models_dir_override: Path | None = None,
    runtime_dir: Path = Path(".runtime"),
    verify_sha256: bool = False,
    strict: bool = False,
    commit_reader: Any | None = None,
) -> dict[str, Any]:
    """Diagnostica pre-avvio completa: binario, GGUF/SHA256, porte, residui runtime, RAM, GPU e batteria."""
    preset = _load_preset(preset_path)
    chosen, var = _resolve_variant(preset, variant_name)

    raw_rc = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    router_cfg_path = raw_rc if raw_rc.is_absolute() else (_REPO_ROOT / raw_rc)
    router_cfg = ConfigManager(router_cfg_path).current

    models_dir = models_dir_override or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
    model_path = models_dir / str(var["filename"])

    checks: list[dict[str, str]] = []

    # 1. Build llama-server
    min_build = int(preset.get("min_llama_build", 0) or 0)
    raw_bin = llama_bin or os.getenv("LLAMA_SERVER_BIN") or "llama-server"
    resolved_bin = raw_bin if Path(raw_bin).is_file() else shutil.which(raw_bin)
    if not resolved_bin:
        checks.append(
            {
                "name": "llama_server_build",
                "status": "WARN",
                "detail": f"Binario '{raw_bin}' non trovato in PATH/LLAMA_SERVER_BIN (richiesta >= b{min_build})",
            }
        )
    else:
        try:
            ver_cmd = (
                ["cmd.exe", "/d", "/c", resolved_bin, "--version"]
                if os.name == "nt" and resolved_bin.lower().endswith((".cmd", ".bat"))
                else [resolved_bin, "--version"]
            )
            proc = subprocess.run(ver_cmd, capture_output=True, text=True, timeout=5.0, check=False)
            combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
            build = _parse_llama_build(combined)
            if build is None:
                checks.append(
                    {
                        "name": "llama_server_build",
                        "status": "WARN",
                        "detail": f"Build non rilevabile da '{resolved_bin} --version'",
                    }
                )
            elif min_build > 0 and build < min_build:
                checks.append(
                    {
                        "name": "llama_server_build",
                        "status": "WARN",
                        "detail": f"Build b{build} < minima consigliata b{min_build}",
                    }
                )
            else:
                checks.append(
                    {
                        "name": "llama_server_build",
                        "status": "PASS",
                        "detail": f"b{build} (>= b{min_build}) su {resolved_bin}",
                    }
                )
        except Exception as exc:
            checks.append({"name": "llama_server_build", "status": "WARN", "detail": f"Errore check --version: {exc}"})

    # 2. Modello GGUF + SHA256 opzionale
    if not model_path.is_file():
        checks.append({"name": "model_file", "status": "FAIL", "detail": f"GGUF mancante: {model_path}"})
    elif verify_sha256:
        actual_sha = _compute_sha256(model_path)
        expected_sha = (var.get("sha256") or "").strip().lower()
        if not expected_sha:
            checks.append(
                {
                    "name": "model_file",
                    "status": "WARN",
                    "detail": f"Presente ({chosen}) ma sha256 non pinnato nel preset ({actual_sha[:16]}...)",
                }
            )
        elif actual_sha != expected_sha:
            checks.append(
                {
                    "name": "model_file",
                    "status": "FAIL",
                    "detail": f"SHA256 mismatch su {model_path.name}: atteso {expected_sha[:12]}, ottenuto {actual_sha[:12]}",
                }
            )
        else:
            checks.append({"name": "model_file", "status": "PASS", "detail": f"{model_path.name} (SHA256 OK)"})
    else:
        size_gb = round(model_path.stat().st_size / (1000 ** 3), 2)
        checks.append({"name": "model_file", "status": "PASS", "detail": f"{model_path.name} ({size_gb:.2f} GB)"})

    # 3. Porte TCP libere
    llama_host = str(preset.get("llama_host", "127.0.0.1"))
    llama_port = int(preset.get("llama_port", 8081))
    busy_ports: list[str] = []
    if not _is_port_free(llama_host, llama_port):
        busy_ports.append(f"{llama_host}:{llama_port}")
    if not _is_port_free(router_cfg.host, router_cfg.port):
        busy_ports.append(f"{router_cfg.host}:{router_cfg.port}")
    if busy_ports:
        checks.append({"name": "ports", "status": "FAIL", "detail": f"Porte occupate: {', '.join(busy_ports)}"})
    else:
        checks.append(
            {
                "name": "ports",
                "status": "PASS",
                "detail": f"Libere {llama_host}:{llama_port} e {router_cfg.host}:{router_cfg.port}",
            }
        )

    # 4. Residui in .runtime/
    leftovers = [name for name in _RUNTIME_ARTIFACTS if (runtime_dir / name).exists()]
    if leftovers:
        checks.append(
            {
                "name": "runtime_clean",
                "status": "WARN",
                "detail": f"Residui in {runtime_dir}: {', '.join(leftovers)} (esegui `down` o rimuovi)",
            }
        )
    else:
        checks.append({"name": "runtime_clean", "status": "PASS", "detail": f"{runtime_dir} pulita"})

    # 5. RAM libera
    preflight = preset.get("preflight", {})
    min_ram_gib = float(preflight.get("min_free_ram_gib", 0.0))
    free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
    if min_ram_gib > 0 and free_ram_gib < min_ram_gib:
        checks.append(
            {
                "name": "ram",
                "status": "WARN",
                "detail": f"RAM libera {free_ram_gib:.2f} GiB < soglia {min_ram_gib:.2f} GiB",
            }
        )
    else:
        checks.append({"name": "ram", "status": "PASS", "detail": f"RAM libera {free_ram_gib:.2f} GiB"})

    # 6. GPU VRAM + health
    opt = ResourceOptimizer()
    gpu = opt._query_nvidia_smi()
    min_vram_gib = float(preflight.get("min_free_vram_gib", 0.0))
    if not gpu.available:
        checks.append({"name": "gpu_vram_health", "status": "WARN", "detail": "nvidia-smi non rilevato in questo host"})
    else:
        gpu_notes: list[str] = []
        free_vram_gib = gpu.vram_free_mb / 1024.0
        if min_vram_gib > 0 and free_vram_gib < min_vram_gib:
            gpu_notes.append(f"VRAM libera {free_vram_gib:.2f} GiB < {min_vram_gib:.2f} GiB")
        hogs = detect_vram_hogs(gpu, threshold_mb=250)
        if hogs:
            gpu_notes.append("VRAM hogs: " + ", ".join(f"{h['name']}({h['vram_mb']}MB)" for h in hogs[:3]))
        health_warns = diagnose_gpu_health(gpu)
        gpu_notes.extend(health_warns)
        if gpu_notes:
            checks.append({"name": "gpu_vram_health", "status": "WARN", "detail": " | ".join(gpu_notes)})
        else:
            checks.append(
                {
                    "name": "gpu_vram_health",
                    "status": "PASS",
                    "detail": f"{gpu.name} | VRAM libera {free_vram_gib:.2f} GiB | {gpu.temp_c}°C | {gpu.pstate}",
                }
            )

    # 7. Alimentazione AC / Batteria
    try:
        batt = psutil.sensors_battery()
    except Exception:
        batt = None
    if batt is not None and batt.power_plugged is False:
        checks.append({"name": "power_ac", "status": "WARN", "detail": f"Portatile su batteria ({batt.percent:.0f}%)"})
    else:
        checks.append({"name": "power_ac", "status": "PASS", "detail": "Alimentazione AC / desktop"})

    # 8. Windows Commit Limit (RAM + pagefile -> previene crash silenziosi 0xC0000409)
    commit_info = get_windows_commit_status(raw_reader=commit_reader)
    commit_avail_gib: float | None = None
    if commit_info is not None:
        commit_avail_gib = commit_info["commit_avail_gib"]
        min_commit_gib = max(min_ram_gib, 8.0)
        if commit_avail_gib < min_commit_gib:
            checks.append(
                {
                    "name": "win_commit_limit",
                    "status": "WARN",
                    "detail": (
                        f"Commit Windows residuo {commit_avail_gib:.2f}/{commit_info['commit_limit_gib']:.2f} GiB "
                        f"< {min_commit_gib:.1f} GiB (aumenta pagefile o chiudi app per evitare 0xC0000409)"
                    ),
                }
            )
        else:
            checks.append(
                {
                    "name": "win_commit_limit",
                    "status": "PASS",
                    "detail": f"Commit Windows residuo {commit_avail_gib:.2f}/{commit_info['commit_limit_gib']:.2f} GiB",
                }
            )

    # 9. Stima reale Fit Memoria & KV (Qwen4 10 full-attn + 30 GDN + Engram mmap)
    vram_free_gib = (gpu.vram_free_mb / 1024.0) if gpu.available else None
    fit = estimate_model_fit(
        preset,
        chosen,
        vram_free_gib=vram_free_gib,
        ram_free_gib=free_ram_gib,
        commit_avail_gib=commit_avail_gib,
    )
    fit_status = "PASS" if fit["fit_label"] == "fits" else "WARN"
    fit_detail = (
        f"{fit['fit_text']} | ctx={fit['context_tokens']} ({fit['kv_type']}) "
        f"KV={fit['kv_cache_gib']:.2f} GiB + GDN={fit['gdn_state_gib']:.2f} GiB | "
        f"margine RAM={fit['ram_headroom_gib']:.1f} GiB"
    )
    if fit["warnings"]:
        fit_detail += " | " + "; ".join(fit["warnings"])
    checks.append({"name": "model_fit", "status": fit_status, "detail": fit_detail})

    has_fail = any(c["status"] == "FAIL" for c in checks)
    has_warn = any(c["status"] == "WARN" for c in checks)
    exit_code = 1 if (has_fail or (strict and has_warn)) else 0
    return {
        "variant": chosen,
        "checks": checks,
        "model_fit": fit,
        "commit": commit_info,
        "has_fail": has_fail,
        "has_warn": has_warn,
        "exit_code": exit_code,
    }


def print_doctor_report(report: dict[str, Any]) -> None:
    print(f"=== Sistema One Doctor (variante: {report['variant']}) ===")
    for chk in report["checks"]:
        print(f"  [{chk['status']:4s}] {chk['name']:18s}: {chk['detail']}")
    verdict = "FAIL" if report["exit_code"] != 0 else ("PASS (con WARN)" if report["has_warn"] else "PASS")
    print(f"Esito doctor: {verdict}")


def _extract_choice_text(data: dict[str, Any]) -> tuple[str, list[Any]]:
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return "", []
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") or []
    return content, list(tool_calls) if isinstance(tool_calls, list) else []


def _is_valid_json_or_tool(content: str, tool_calls: list[Any]) -> bool:
    if tool_calls:
        return True
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return isinstance(parsed, dict) and ("tool" in parsed or "args" in parsed or "name" in parsed)
    except Exception:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return False
        try:
            parsed = json.loads(m.group(0))
            return isinstance(parsed, dict) and ("tool" in parsed or "args" in parsed or "name" in parsed)
        except Exception:
            return False


def _is_valid_search_replace_diff(content: str) -> bool:
    return "<<<<<<< SEARCH" in content and "=======" in content and ">>>>>>> REPLACE" in content


def run_soak(
    base_url: str,
    model: str,
    *,
    turns: int = 60,
    gates: dict[str, Any] | None = None,
    skip_tool_tests: bool = False,
    min_free_ram_gib: float = 3.2,
    min_free_vram_gib: float = 1.0,
    max_gpu_temp_c: int = 85,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Suite soak automatica live: thinking probe #33743, 5 task tool/diff, sidecar isolation, SSE cancel e N turni."""
    gates_cfg = gates or {}
    min_decode_tps = float(gates_cfg.get("min_decode_tps", 20.0))
    min_cache_hit = float(gates_cfg.get("min_cache_hit_ratio", 0.80))

    chat_url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    opt = ResourceOptimizer()
    failures: list[str] = []

    with httpx.Client(timeout=180.0) as client:
        # 1. Thinking probe #33743 (informativo)
        thinking_probe: dict[str, Any]
        try:
            r_think = client.post(
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Rispondi solo OK"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            thinking_probe = {
                "status_code": r_think.status_code,
                "note": "ok" if r_think.status_code == 200 else "HTTP != 200 (possibile bug #33743: usa thinking_param_mode=none)",
            }
        except Exception as exc:
            thinking_probe = {"status_code": None, "note": f"errore probe: {exc}"}

        # 2. 5 task qualità coding / JSON tool / diff SEARCH/REPLACE
        tool_passed = 5
        if not skip_tool_tests:
            tool_passed = 0
            tool_prompts = [
                ("json", "Rispondi SOLO JSON valido: {\"tool\": \"read_file\", \"args\": {\"path\": \"app/main.py\"}}"),
                ("json", "Rispondi SOLO JSON tool valido per cercare errori con grep: {\"tool\": \"grep\", \"args\": {\"query\": \"ERROR\"}}"),
                ("json", "Rispondi SOLO JSON tool valido per eseguire pytest: {\"tool\": \"run_command\", \"args\": {\"cmd\": \"pytest\"}}"),
                ("diff", "Restituisci SOLO un blocco diff SEARCH/REPLACE (<<<<<<< SEARCH / ======= / >>>>>>> REPLACE) per rinominare foo in bar."),
                ("diff", "Restituisci SOLO un blocco diff SEARCH/REPLACE (<<<<<<< SEARCH / ======= / >>>>>>> REPLACE) per cambiare x = 1 in x = 2."),
            ]
            for idx, (kind, prompt) in enumerate(tool_prompts, start=1):
                try:
                    resp = client.post(
                        chat_url,
                        headers=headers,
                        json={
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 128,
                            "temperature": 0.0,
                        },
                    )
                    if resp.status_code != 200:
                        failures.append(f"tool_task_{idx}: HTTP {resp.status_code}")
                        continue
                    text, tool_calls = _extract_choice_text(resp.json())
                    ok = _is_valid_json_or_tool(text, tool_calls) if kind == "json" else _is_valid_search_replace_diff(text)
                    if ok:
                        tool_passed += 1
                    else:
                        failures.append(f"tool_task_{idx}: output {kind} non valido")
                except Exception as exc:
                    failures.append(f"tool_task_{idx}: {exc}")

        # 3. Sidecar isolation check
        shared_prefix = "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n" * 40
        sidecar_ok = True
        try:
            r1 = client.post(
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"Context:\n{shared_prefix}\nAnalizza turno 1"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            )
            r_sc = client.post(
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Generate a concise title for this conversation."}],
                    "max_tokens": 16,
                    "temperature": 0.0,
                },
            )
            r2 = client.post(
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": f"Context:\n{shared_prefix}\nAnalizza turno 2"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                },
            )
            if r1.status_code != 200 or r_sc.status_code != 200 or r2.status_code != 200:
                sidecar_ok = False
                failures.append(f"sidecar_isolation: HTTP {r1.status_code}/{r_sc.status_code}/{r2.status_code}")
            else:
                t2 = r2.json().get("timings") or {}
                p_n = float(t2.get("prompt_n", 0) or 0)
                c_n = float(t2.get("cache_n", 0) or 0)
                if p_n + c_n > 0:
                    hit = c_n / (p_n + c_n)
                    if hit < min_cache_hit:
                        sidecar_ok = False
                        failures.append(f"sidecar_isolation: cache_hit={hit * 100:.1f}% < {min_cache_hit * 100:.0f}%")
        except Exception as exc:
            sidecar_ok = False
            failures.append(f"sidecar_isolation: {exc}")

        # 4. Mid-stream SSE cancellation check
        cancel_ok = True
        try:
            with client.stream(
                "POST",
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Scrivi una guida lunga passo passo."}],
                    "stream": True,
                    "max_tokens": 64,
                },
            ) as s_resp:
                if s_resp.status_code != 200:
                    cancel_ok = False
                    failures.append(f"sse_cancel: HTTP {s_resp.status_code}")
                else:
                    it = s_resp.iter_bytes()
                    next(it, b"")
            r_after = client.post(
                chat_url,
                headers=headers,
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Rispondi OK dopo cancel"}],
                    "max_tokens": 8,
                },
            )
            if r_after.status_code != 200:
                cancel_ok = False
                failures.append(f"sse_cancel_followup: HTTP {r_after.status_code}")
        except Exception as exc:
            cancel_ok = False
            failures.append(f"sse_cancel: {exc}")

        # 5. Soak loop N turni
        turns_completed = 0
        min_tps_seen: float | None = None
        for idx in range(1, max(1, turns) + 1):
            try:
                resp = client.post(
                    chat_url,
                    headers=headers,
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": f"Context:\n{shared_prefix}\nTurno soak {idx}: OK?"}],
                        "max_tokens": 32,
                        "temperature": 0.0,
                    },
                )
                if resp.status_code != 200:
                    failures.append(f"soak_turn_{idx}: HTTP {resp.status_code}")
                    break
                timings = resp.json().get("timings") or {}
                tps = timings.get("predicted_per_second")
                if isinstance(tps, (int, float)) and tps > 0:
                    min_tps_seen = float(tps) if min_tps_seen is None else min(min_tps_seen, float(tps))
                    if float(tps) < min_decode_tps:
                        failures.append(f"soak_turn_{idx}: decode_tps={tps:.1f} < {min_decode_tps:.1f}")
                        break
                p_n = float(timings.get("prompt_n", 0) or 0)
                c_n = float(timings.get("cache_n", 0) or 0)
                if idx >= 2 and p_n + c_n > 0:
                    hit = c_n / (p_n + c_n)
                    if hit < min_cache_hit:
                        failures.append(f"soak_turn_{idx}: cache_hit={hit * 100:.1f}% < {min_cache_hit * 100:.0f}%")
                        break

                free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
                if free_ram_gib < min_free_ram_gib:
                    failures.append(f"soak_turn_{idx}: RAM libera {free_ram_gib:.2f} GiB < {min_free_ram_gib:.2f} GiB")
                    break
                gpu = opt._query_nvidia_smi()
                if gpu.available:
                    free_vram_gib = gpu.vram_free_mb / 1024.0
                    if free_vram_gib < min_free_vram_gib:
                        failures.append(f"soak_turn_{idx}: VRAM libera {free_vram_gib:.2f} GiB < {min_free_vram_gib:.2f} GiB")
                        break
                    if gpu.temp_c >= max_gpu_temp_c:
                        failures.append(f"soak_turn_{idx}: GPU temp {gpu.temp_c}C >= {max_gpu_temp_c}C")
                        break
                turns_completed = idx
            except Exception as exc:
                failures.append(f"soak_turn_{idx}: {exc}")
                break

    passed = len(failures) == 0
    return {
        "passed": passed,
        "exit_code": 0 if passed else 2,
        "thinking_probe": thinking_probe,
        "tool_tasks_passed": tool_passed,
        "tool_tasks_skipped": skip_tool_tests,
        "sidecar_ok": sidecar_ok,
        "cancel_ok": cancel_ok,
        "turns_completed": turns_completed,
        "turns_target": max(1, turns),
        "min_tps_seen": round(min_tps_seen, 2) if min_tps_seen is not None else None,
        "failures": failures,
    }


def print_soak_report(report: dict[str, Any]) -> None:
    print("=== Sistema One Soak Report ===")
    tp = report["thinking_probe"]
    print(f"  Thinking #33743 : status={tp['status_code']} ({tp['note']})")
    if not report["tool_tasks_skipped"]:
        print(f"  Tool/Diff tasks : {report['tool_tasks_passed']}/5")
    print(f"  Sidecar isolate : {'OK' if report['sidecar_ok'] else 'FAIL'}")
    print(f"  SSE mid-cancel  : {'OK' if report['cancel_ok'] else 'FAIL'}")
    print(f"  Turni completati: {report['turns_completed']}/{report['turns_target']} (min TPS={report['min_tps_seen']})")
    if report["failures"]:
        for err in report["failures"]:
            print(f"  [FAIL] {err}")
    print(f"Esito soak: {'PASS' if report['passed'] else 'FAIL'}")


def _is_pid_alive(pid: int | None, expected_ctime: float | None) -> bool:
    if not pid:
        return False
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if expected_ctime is not None and abs(proc.create_time() - float(expected_ctime)) > 1.5:
            return False
        return True
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def run_audit(runtime_dir: Path, db_path: Path) -> dict[str, Any]:
    """Audit post-sessione: 0 residui/processi in .runtime, 0 segreti in SQLite e KPI telemetria."""
    leftover_files = [name for name in _RUNTIME_ARTIFACTS if (runtime_dir / name).exists()]
    alive_pids: list[dict[str, Any]] = []

    pid_file = runtime_dir / "engine.pid"
    if pid_file.is_file():
        try:
            state = json.loads(pid_file.read_text(encoding="utf-8"))
            for k_pid, k_ct in (
                ("supervisor_pid", "supervisor_create_time"),
                ("llama_pid", "llama_create_time"),
                ("router_pid", "router_create_time"),
            ):
                p_val = state.get(k_pid)
                if _is_pid_alive(p_val, state.get(k_ct)):
                    alive_pids.append({"role": k_pid, "pid": int(p_val)})
        except Exception:
            pass

    leaked_secret_rows = 0
    kpi: dict[str, Any] = {
        "total_events": 0,
        "avg_decode_tps": None,
        "avg_cache_hit_ratio": None,
        "upstream_errors": 0,
        "stream_aborted": 0,
        "client_cancelled": 0,
        "repeat_error_rate": None,
    }

    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        try:
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(routing_events);").fetchall()}
            if cols:
                for row in conn.execute(
                    "SELECT probe_snippet FROM routing_events WHERE probe_snippet IS NOT NULL"
                ).fetchall():
                    snippet = str(row["probe_snippet"])
                    if redact_secrets(snippet) != snippet:
                        leaked_secret_rows += 1

                stats = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_events,
                        SUM(CASE WHEN outcome_status = 'upstream_error' THEN 1 ELSE 0 END) AS upstream_errors,
                        SUM(CASE WHEN outcome_status = 'stream_aborted' THEN 1 ELSE 0 END) AS stream_aborted,
                        SUM(CASE WHEN outcome_status = 'client_cancelled' THEN 1 ELSE 0 END) AS client_cancelled,
                        ROUND(AVG(next_turn_repeated_error), 4) AS repeat_error_rate
                    FROM routing_events
                    """
                ).fetchone()
                if stats:
                    kpi["total_events"] = int(stats["total_events"] or 0)
                    kpi["upstream_errors"] = int(stats["upstream_errors"] or 0)
                    kpi["stream_aborted"] = int(stats["stream_aborted"] or 0)
                    kpi["client_cancelled"] = int(stats["client_cancelled"] or 0)
                    kpi["repeat_error_rate"] = stats["repeat_error_rate"]

                if {"decode_tps", "cache_tokens", "prompt_tokens_real"} <= cols:
                    t_row = conn.execute(
                        """
                        SELECT
                            ROUND(AVG(decode_tps), 2) AS avg_decode_tps,
                            ROUND(
                                AVG(
                                    CASE
                                        WHEN cache_tokens IS NOT NULL AND prompt_tokens_real IS NOT NULL
                                             AND (prompt_tokens_real + cache_tokens) > 0
                                        THEN CAST(cache_tokens AS REAL) / (prompt_tokens_real + cache_tokens)
                                        ELSE NULL
                                    END
                                ),
                                4
                            ) AS avg_cache_hit_ratio
                        FROM routing_events
                        """
                    ).fetchone()
                    if t_row:
                        kpi["avg_decode_tps"] = t_row["avg_decode_tps"]
                        kpi["avg_cache_hit_ratio"] = t_row["avg_cache_hit_ratio"]
        finally:
            conn.close()

    passed = (not leftover_files) and (not alive_pids) and (leaked_secret_rows == 0)
    return {
        "passed": passed,
        "exit_code": 0 if passed else 2,
        "leftover_files": leftover_files,
        "alive_pids": alive_pids,
        "leaked_secret_rows": leaked_secret_rows,
        "kpi": kpi,
    }


def print_audit_report(report: dict[str, Any]) -> None:
    print("=== Sistema One Audit Post-Sessione ===")
    print(f"  File residui .runtime : {report['leftover_files'] or 'nessuno'}")
    print(f"  Processi attivi       : {report['alive_pids'] or 'nessuno'}")
    print(f"  Segreti in SQLite     : {report['leaked_secret_rows']}")
    kpi = report["kpi"]
    print(
        f"  KPI Telemetria        : events={kpi['total_events']} | avg_TPS={kpi['avg_decode_tps']} | "
        f"cache_hit={kpi['avg_cache_hit_ratio']} | cancelled={kpi['client_cancelled']} | errors={kpi['upstream_errors']}"
    )
    print(f"Esito audit: {'PASS' if report['passed'] else 'FAIL'}")
