#!/usr/bin/env python3
"""
Sistema One Engine — Motore "Accendi / Usa / Spegni" per llama.cpp su HP Omen Max AI.

Comandi:
  python3 scripts/engine.py run    [--preset ...] [--variant iq4_xs] [--focus] [--direct]
  python3 scripts/engine.py up     [--preset ...] [--variant iq4_xs] [--focus] [--direct]
  python3 scripts/engine.py down
  python3 scripts/engine.py status [--print-cmd]
  python3 scripts/engine.py bench  [--url http://127.0.0.1:8081]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import ConfigManager, OptimizerAction
from app.security import resolve_admin_token, write_secret_file
from app.system.diagnostics import (
    find_unsafe_mtp_depth,
    print_audit_report,
    print_doctor_report,
    print_soak_report,
    run_audit,
    run_doctor,
    run_soak,
)
from app.system.gpu_controller import (
    GpuController,
    build_cuda_env,
    detect_vram_hogs,
    diagnose_gpu_health,
)
from app.system.model_shards import variant_files_status
from app.system.optimizer import ResourceOptimizer
from app.system.win_runtime import (
    KeepAwake,
    WindowsJobController,
    disable_power_throttling,
    get_windows_commit_status,
)
from scripts.setup_model import DEFAULT_PRESET, load_preset, resolve_variant

RUNTIME_DIR = Path(os.getenv("SYSROUTER_RUNTIME_DIR") or str(_REPO_ROOT / ".runtime"))
LOGS_DIR = Path(os.getenv("SYSROUTER_LOGS_DIR") or str(_REPO_ROOT / "logs"))
PID_FILE = RUNTIME_DIR / "engine.pid"
LOCK_FILE = RUNTIME_DIR / "engine.lock"
STOP_FILE = RUNTIME_DIR / "engine.stop"
ADMIN_TOKEN_FILE = RUNTIME_DIR / "admin.token"
GPU_STATE_FILE = RUNTIME_DIR / "gpu_state.json"


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) != 0


def _proc_matches(pid: int | None, expected_ctime: float | None) -> psutil.Process | None:
    if not pid:
        return None
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return None
        if expected_ctime is not None and abs(proc.create_time() - expected_ctime) > 1.5:
            return None
        return proc
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None


def _safe_create_time(pid: int) -> float | None:
    try:
        return float(psutil.Process(pid).create_time())
    except Exception:
        return None


def _write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_pid_state(pid_file: Path | None = None) -> dict[str, Any] | None:
    target = pid_file or PID_FILE
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None


def _parse_lock_owner(lock_path: Path) -> tuple[int | None, float | None]:
    try:
        raw = lock_path.read_text(encoding="utf-8").strip()
        if not raw:
            return None, None
        if raw.startswith("{"):
            data = json.loads(raw)
            pid = data.get("pid")
            ctime = data.get("create_time")
            return (int(pid) if pid is not None else None), (float(ctime) if ctime is not None else None)
        return int(raw), None
    except Exception:
        return None, None


def _acquire_lock(lock_file: Path | None = None) -> Path:
    """Acquisisce il file di lock in modo atomico (O_CREAT | O_EXCL) con recovery per lock stantii."""
    target = lock_file or LOCK_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "create_time": _safe_create_time(os.getpid())})

    for attempt in range(2):
        try:
            fd = os.open(str(target), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, payload.encode("utf-8"))
            finally:
                os.close(fd)
            return target
        except FileExistsError:
            owner_pid, owner_ctime = _parse_lock_owner(target)
            if owner_pid is not None and _proc_matches(owner_pid, owner_ctime) is not None:
                raise RuntimeError(
                    f"Motore già attivo o avvio in corso (lock detenuto da PID {owner_pid}). "
                    "Usa `scripts/engine.py down` prima di riavviare."
                )
            if attempt == 0:
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
                continue
            raise RuntimeError(f"Impossibile acquisire lock atomico su {target}: avvio concorrente rilevato.")

    raise RuntimeError(f"Impossibile acquisire lock atomico su {target}.")


def _parse_llama_build(version_output: str) -> int | None:
    """Estrae il numero di build dall'output di `llama-server --version`."""
    if not version_output:
        return None
    m = re.search(r"(?:version|build)\s*[:=]\s*b?(\d+)", version_output, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m_b = re.search(r"\bb(\d{4,6})\b", version_output, re.IGNORECASE)
    if m_b:
        return int(m_b.group(1))
    return None


def _exec_cmd(cmd: list[str]) -> list[str]:
    if platform.system().lower() == "windows" and cmd and cmd[0].lower().endswith((".cmd", ".bat")):
        return ["cmd.exe", "/d", "/c", *cmd]
    return cmd


def _check_llama_build(binary: str, min_build: int) -> tuple[bool, int | None, str]:
    """Verifica che la build di llama-server rispetti min_build."""
    try:
        proc = subprocess.run(
            _exec_cmd([binary, "--version"]),
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        combined = "\n".join(p for p in (proc.stdout, proc.stderr) if p).strip()
        first_line = combined.splitlines()[0].strip() if combined else ""
        build = _parse_llama_build(combined)
        if build is None:
            return True, None, first_line or "non rilevabile"
        return build >= min_build, build, first_line
    except Exception as exc:
        return True, None, f"non rilevabile ({exc})"


def _enforce_mtp_guardrail(cmd_args: list[str]) -> None:
    """Impedisce a runtime l'avvio di llama-server con --spec-draft-n-max >= 2 (guardrail #33673)."""
    unsafe = find_unsafe_mtp_depth(cmd_args)
    if unsafe is not None:
        raise ValueError(
            f"Guardrail #33673 violato: --spec-draft-n-max={unsafe} (> 1 non consentito su Qwen4 GDN/MTP)."
        )


def _extract_ctx_size(cmd_args: list[str], default: int = 32768) -> int:
    for idx, tok in enumerate(cmd_args):
        if tok in ("-c", "--ctx-size") and idx + 1 < len(cmd_args):
            try:
                val = int(cmd_args[idx + 1])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif tok.startswith("--ctx-size="):
            try:
                val = int(tok.split("=", 1)[1])
                if val > 0:
                    return val
            except ValueError:
                pass
    return default


def should_run_warmup(
    preset: dict[str, Any],
    *,
    enabled: bool = True,
    ram_free_gib: float | None = None,
    on_battery: bool | None = None,
) -> tuple[bool, str]:
    """Decide se eseguire il micro-warmup da 1 token (0 MB disco, skip a batteria o RAM bassa)."""
    if not enabled:
        return False, "disabilitato (--no-warmup)"

    if on_battery is None:
        try:
            batt = psutil.sensors_battery()
            on_battery = bool(batt is not None and batt.power_plugged is False)
        except Exception:
            on_battery = False
    if on_battery:
        return False, "portatile a batteria"

    preflight = preset.get("preflight", {})
    min_ram_preflight = float(preflight.get("min_free_ram_gib", 16.0) or 16.0)
    warmup_ram_threshold = max(18.0, min_ram_preflight + 2.0)
    if ram_free_gib is None:
        ram_free_gib = psutil.virtual_memory().available / (1024 ** 3)
    if ram_free_gib < warmup_ram_threshold:
        return False, f"RAM libera {ram_free_gib:.1f} GiB < {warmup_ram_threshold:.1f} GiB"

    return True, f"AC + RAM {ram_free_gib:.1f} GiB"


def start_background_warmup(
    llama_url: str,
    llama_api_key: str,
    stop_event: threading.Event,
    *,
    is_busy_fn: Callable[[], bool] | None = None,
    timeout_s: float = 15.0,
    http_post: Callable[..., Any] | None = None,
    log_fn: Callable[[str], None] = print,
) -> threading.Thread:
    """Lancia in background un micro-ping da 1 token (0 MB disco) per scaldare kernel CUDA e mmap."""

    def _worker() -> None:
        if stop_event.is_set():
            return
        if is_busy_fn is not None:
            try:
                if is_busy_fn():
                    log_fn("[Warmup] Saltato: richiesta IDE già attiva.")
                    return
            except Exception:
                pass
        t0 = time.perf_counter()
        post_fn = http_post or httpx.post
        try:
            resp = post_fn(
                f"{llama_url.rstrip('/')}/v1/chat/completions",
                json={
                    "model": "warmup",
                    "messages": [{"role": "user", "content": "ping"}],
                    "max_tokens": 1,
                    "temperature": 0.0,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                headers={"Authorization": f"Bearer {llama_api_key}"},
                timeout=timeout_s,
            )
            if stop_event.is_set():
                return
            dt = time.perf_counter() - t0
            status_code = getattr(resp, "status_code", 200)
            if status_code == 200:
                log_fn(f"[Warmup] Completato in {dt:.1f}s (kernel CUDA pronti, 0 MB disco).")
            else:
                log_fn(f"[Warmup] Ignorato (HTTP {status_code}).")
        except Exception as exc:
            if not stop_event.is_set():
                log_fn(f"[Warmup] Saltato ({type(exc).__name__}).")

    thread = threading.Thread(target=_worker, name="sysrouter-warmup", daemon=True)
    thread.start()
    return thread


def build_llama_command(
    preset: dict[str, Any],
    variant_name: str | None = None,
    *,
    llama_bin: str | None = None,
    models_dir_override: Path | None = None,
    slot_save_dir: Path | None = None,
) -> tuple[list[str], Path, str]:
    chosen, var = resolve_variant(preset, variant_name)
    models_dir = models_dir_override or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
    model_path = models_dir / str(var["filename"])

    binary = llama_bin or os.getenv("LLAMA_SERVER_BIN") or shutil.which("llama-server") or "llama-server"
    host = str(preset.get("llama_host", "127.0.0.1"))
    port = int(preset.get("llama_port", 8081))

    cmd = [
        binary,
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        str(port),
        *[str(a) for a in preset.get("base_args", [])],
        *[str(a) for a in var.get("extra_args", [])],
    ]
    if slot_save_dir is not None:
        slot_path = Path(slot_save_dir)
        slot_path.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--slot-save-path", str(slot_path)])
    _enforce_mtp_guardrail(cmd)
    return cmd, model_path, chosen


def _wait_health(
    url: str,
    timeout_s: float = 180.0,
    proc: subprocess.Popen[Any] | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            resp = httpx.get(url, timeout=2.0)
            if resp.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def _stop_subprocess(proc: subprocess.Popen[Any] | None, timeout_s: float = 10.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        _terminate_process_tree(psutil.Process(proc.pid), timeout_s=timeout_s)
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        proc.terminate()
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)
    except Exception:
        pass


def _open_rotated_log(log_path: Path, max_bytes: int = 10 * 1024 * 1024, backup_count: int = 3) -> Any:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Rotazione semplice prima dell'apertura se il log ha superato max_bytes
    if log_path.exists() and log_path.stat().st_size >= max_bytes:
        handler = RotatingFileHandler(log_path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
        handler.doRollover()
        handler.close()
    return log_path.open("a", encoding="utf-8")


def _run_preflight(
    preset: dict[str, Any],
    model_path: Path,
    *,
    direct: bool,
    router_port: int,
    llama_bin: str | None = None,
    skip_preflight: bool = False,
    strict_preflight: bool = False,
    variant_cfg: dict[str, Any] | None = None,
) -> None:
    if variant_cfg is not None and variant_cfg.get("files"):
        all_present, _present, missing_shards, _bytes = variant_files_status(model_path.parent, variant_cfg)
        if not all_present:
            raise RuntimeError(
                f"Shard GGUF mancanti in {model_path.parent}: {', '.join(missing_shards)}\n"
                "Scaricali prima con: python3 scripts/setup_model.py"
            )
    elif not model_path.exists():
        raise RuntimeError(
            f"Modello GGUF non trovato: {model_path}\n"
            "Scaricalo prima con: python3 scripts/setup_model.py"
        )

    llama_host = str(preset.get("llama_host", "127.0.0.1"))
    llama_port = int(preset.get("llama_port", 8081))
    if not _is_port_free(llama_host, llama_port):
        raise RuntimeError(f"Porta llama-server occupata: {llama_host}:{llama_port}")
    if not direct and not _is_port_free("127.0.0.1", router_port):
        raise RuntimeError(f"Porta router Sistema One occupata: 127.0.0.1:{router_port}")

    if skip_preflight:
        return

    warnings: list[str] = []
    preflight = preset.get("preflight", {})
    min_ram_gib = float(preflight.get("min_free_ram_gib", 0.0))
    free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
    if min_ram_gib > 0 and free_ram_gib < min_ram_gib:
        warnings.append(
            f"RAM libera attuale {free_ram_gib:.2f} GiB < soglia consigliata {min_ram_gib:.2f} GiB. "
            "Usa --focus o chiudi app pesanti."
        )

    commit_info = get_windows_commit_status()
    if commit_info is not None:
        min_commit_gib = max(min_ram_gib, 8.0)
        if commit_info["commit_avail_gib"] < min_commit_gib:
            warnings.append(
                f"Windows Commit Limit residuo {commit_info['commit_avail_gib']:.2f}/{commit_info['commit_limit_gib']:.2f} GiB "
                f"< {min_commit_gib:.1f} GiB (rischio crash silenzioso 0xC0000409: aumenta il pagefile o chiudi app)."
            )

    min_vram_gib = float(preflight.get("min_free_vram_gib", 0.0))
    if min_vram_gib > 0:
        gpu = ResourceOptimizer()._query_nvidia_smi()
        if gpu.available:
            free_vram_gib = gpu.vram_free_mb / 1024.0
            if free_vram_gib < min_vram_gib:
                warnings.append(
                    f"VRAM libera attuale {free_vram_gib:.2f} GiB < soglia consigliata {min_vram_gib:.2f} GiB "
                    f"({gpu.name})."
                )

    min_build = int(preset.get("min_llama_build", 0) or 0)
    if min_build > 0 and llama_bin:
        resolved_bin = llama_bin if Path(llama_bin).exists() else shutil.which(llama_bin)
        if resolved_bin:
            ok_build, found_build, desc = _check_llama_build(resolved_bin, min_build)
            if found_build is None:
                warnings.append(f"Build llama-server non rilevabile ({desc}); consigliata >= b{min_build}.")
            elif not ok_build:
                warnings.append(
                    f"Build llama-server rilevata b{found_build} < minima consigliata b{min_build}."
                )

    for w in warnings:
        print(f"[AVVISO] {w}", file=sys.stderr)

    if strict_preflight and warnings:
        raise RuntimeError("Preflight fallito (--strict-preflight): " + " | ".join(warnings))


def _detect_sleep_jump(
    prev_wall: float,
    prev_mono: float,
    now_wall: float,
    now_mono: float,
    threshold_s: float = 15.0,
) -> float | None:
    """Rileva sospensione/ibernazione confrontando il delta wall-clock contro il clock monotonico."""
    drift = (now_wall - prev_wall) - (now_mono - prev_mono)
    return round(drift, 1) if drift >= threshold_s else None


def _check_battery_guard() -> tuple[bool, int | None]:
    """Restituisce (on_battery, percent) in modo sicuro."""
    try:
        batt = psutil.sensors_battery()
    except Exception:
        return False, None
    if batt is None:
        return False, None
    on_battery = batt.power_plugged is False
    pct = int(round(batt.percent)) if getattr(batt, "percent", None) is not None else None
    return on_battery, pct


def _query_idle_seconds(router_url: str | None, llama_url: str, direct: bool) -> tuple[float | None, int]:
    """Interroga /health del router (o /slots di llama-server in --direct) per leggere inattività e stream attivi."""
    try:
        if not direct and router_url:
            resp = httpx.get(f"{router_url.rstrip('/')}/health", timeout=2.0)
            if resp.status_code == 200:
                data = resp.json()
                idle_s = data.get("idle_seconds")
                active = int(data.get("active_local_streams", 0) or 0)
                return (float(idle_s) if idle_s is not None else None), active
        else:
            resp = httpx.get(f"{llama_url.rstrip('/')}/slots", timeout=2.0)
            if resp.status_code == 200:
                slots = resp.json()
                if isinstance(slots, list):
                    busy = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
                    return None, busy
    except Exception:
        pass
    return None, 0


def _terminate_process_tree(proc: psutil.Process, timeout_s: float = 8.0) -> None:
    """Termina ricorsivamente tutti i figli prima del padre con fallback kill sui sopravvissuti."""
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        children = []

    targets = [*children, proc]
    for p in targets:
        try:
            p.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    _, alive = psutil.wait_procs(targets, timeout=timeout_s)
    for p in alive:
        try:
            p.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    if alive:
        psutil.wait_procs(alive, timeout=3.0)


def _strip_overridden_args(raw_args: list[str], candidate_args: list[str]) -> list[str]:
    override_keys = {str(tok).split("=", 1)[0] for tok in candidate_args if str(tok).startswith("-")}
    out: list[str] = []
    i = 0
    while i < len(raw_args):
        tok = str(raw_args[i])
        key = tok.split("=", 1)[0]
        if tok.startswith("-") and key in override_keys:
            if "=" not in tok and i + 1 < len(raw_args) and not str(raw_args[i + 1]).startswith("-"):
                i += 2
            else:
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


def _build_tune_candidate_cmd(
    preset: dict[str, Any],
    variant_name: str | None,
    candidate_args: list[str],
    *,
    llama_bin: str | None = None,
    models_dir_override: Path | None = None,
) -> tuple[list[str], Path, str]:
    cand_strs = [str(a) for a in candidate_args]
    # Guardrail #33673: vieta rigorosamente --spec-draft-n-max >= 2
    for idx, tok in enumerate(cand_strs):
        if tok.startswith("--spec-draft-n-max="):
            if int(tok.split("=", 1)[1]) >= 2:
                raise ValueError("Guardrail #33673: --spec-draft-n-max >= 2 vietato su qwen4exp!")
        elif tok == "--spec-draft-n-max" and idx + 1 < len(cand_strs):
            if int(cand_strs[idx + 1]) >= 2:
                raise ValueError("Guardrail #33673: --spec-draft-n-max >= 2 vietato su qwen4exp!")

    chosen, var = resolve_variant(preset, variant_name)
    models_dir = models_dir_override or (_REPO_ROOT / str(preset.get("models_dir", "models/gguf")))
    model_path = models_dir / str(var["filename"])

    binary = llama_bin or os.getenv("LLAMA_SERVER_BIN") or shutil.which("llama-server") or "llama-server"
    host = str(preset.get("llama_host", "127.0.0.1"))
    port = int(preset.get("llama_port", 8081))

    base_merged = [str(a) for a in preset.get("base_args", [])] + [str(a) for a in var.get("extra_args", [])]
    filtered_base = _strip_overridden_args(base_merged, cand_strs)

    cmd = [binary, "-m", str(model_path), "--host", host, "--port", str(port), *filtered_base, *cand_strs]
    return cmd, model_path, chosen


def _rank_tune_results(
    results: list[dict[str, Any]],
    min_free_ram_gib: float = 3.2,
    min_free_vram_gib: float = 1.0,
) -> list[dict[str, Any]]:
    """Scarta candidati falliti o sotto soglia RAM/VRAM e ordina per decode tok/s decrescente."""
    valid: list[dict[str, Any]] = []
    for item in results:
        if not item.get("ok"):
            continue
        tps = item.get("decode_tps")
        if not tps or tps <= 0:
            continue
        if float(item.get("min_ram_free_gib", 0.0)) < min_free_ram_gib:
            continue
        vram_free = item.get("min_vram_free_gib")
        if vram_free is not None and float(vram_free) < min_free_vram_gib:
            continue
        valid.append(item)

    valid.sort(key=lambda r: (-float(r["decode_tps"]), float(r.get("ttft_cached_s") or 9999.0)))
    return valid


def cmd_run(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    slot_save_dir = getattr(args, "slot_save_dir", None)
    llama_cmd, model_path, chosen_variant = build_llama_command(
        preset,
        args.variant,
        llama_bin=args.llama_bin,
        models_dir_override=args.models_dir,
        slot_save_dir=slot_save_dir,
    )
    ctx_size = _extract_ctx_size(llama_cmd, default=32768)
    raw_rc = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    router_cfg_path = raw_rc if raw_rc.is_absolute() else (_REPO_ROOT / raw_rc)
    router_cfg = ConfigManager(router_cfg_path).current

    existing = _read_pid_state()
    if existing and _proc_matches(existing.get("supervisor_pid"), existing.get("supervisor_create_time")):
        print(
            f"Motore già attivo (PID {existing['supervisor_pid']}). Usa `scripts/engine.py down` prima di riavviare.",
            file=sys.stderr,
        )
        return 1

    _acquire_lock()

    optimizer = ResourceOptimizer(state_path=router_cfg.optimizer.state_file)
    gpu_ctrl = GpuController()
    focus_active = False
    gpu_profile_applied = False
    admin_token_created = False
    disable_power_throttling()
    job = WindowsJobController()
    llama_proc: subprocess.Popen[Any] | None = None
    router_proc: subprocess.Popen[Any] | None = None
    llama_log_f = None
    router_log_f = None
    stopping = False
    warmup_stop_event = threading.Event()

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True
        warmup_stop_event.set()

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    try:
        if STOP_FILE.exists():
            STOP_FILE.unlink()

        # Segreti effimeri di sessione (mai esposti nella command line)
        llama_api_key = os.getenv("LLAMA_API_KEY", "").strip() or secrets.token_urlsafe(24)
        if not os.getenv("SYSROUTER_ADMIN_TOKEN", "").strip():
            write_secret_file(ADMIN_TOKEN_FILE, secrets.token_urlsafe(32))
            admin_token_created = True

        if args.focus and router_cfg.optimizer.enabled:
            focus_action = OptimizerAction(args.focus_mode) if args.focus_mode else None
            res = optimizer.optimize(router_cfg.optimizer, action=focus_action, dry_run=False)
            focus_active = True
            print(
                f"[AI Focus] Attivato ({res['requested_action']}): "
                f"{res['affected_count']} app gestite, {res['boosted_count']} LLM potenziati"
            )

        _run_preflight(
            preset,
            model_path,
            direct=args.direct,
            router_port=router_cfg.port,
            llama_bin=llama_cmd[0],
            skip_preflight=args.skip_preflight,
            strict_preflight=getattr(args, "strict_preflight", False),
            variant_cfg=preset["variants"][chosen_variant],
        )

        # Ispezione VRAM esterna + applicazione profilo GPU opt-in (mai overclock)
        pre_snap = gpu_ctrl.snapshot()
        vram_hogs = detect_vram_hogs(pre_snap, exclude_pids={os.getpid()})
        if vram_hogs:
            hog_str = ", ".join(f"{h['name']}({h['vram_mb']}MB)" for h in vram_hogs[:3])
            print(f"[GPU] Processi con VRAM allocata prima dell'avvio: {hog_str}")

        gpu_profile = str(getattr(args, "gpu_profile", "stock") or "stock")
        gpu_res = gpu_ctrl.apply_profile(gpu_profile, state_path=GPU_STATE_FILE)
        if gpu_res.get("applied"):
            gpu_profile_applied = True
            print(f"[GPU] Profilo '{gpu_profile}' applicato (power limit={gpu_res['target_power_limit_w']:.0f}W)")

        llama_host = str(preset.get("llama_host", "127.0.0.1"))
        llama_port = int(preset.get("llama_port", 8081))
        llama_health_url = f"http://{llama_host}:{llama_port}/health"
        llama_url = f"http://{llama_host}:{llama_port}"

        llama_log_f = _open_rotated_log(LOGS_DIR / "llama-server.log")
        llama_env = build_cuda_env(os.environ)
        llama_env["LLAMA_API_KEY"] = llama_api_key
        popen_kwargs: dict[str, Any] = {
            "stdout": llama_log_f,
            "stderr": subprocess.STDOUT,
            "cwd": str(_REPO_ROOT),
            "env": llama_env,
        }
        if platform.system().lower() != "windows":
            popen_kwargs["start_new_session"] = True

        print(f"[Engine] Avvio llama-server ({chosen_variant}) su {llama_url} ...")
        llama_proc = job.start_contained(_exec_cmd(llama_cmd), **popen_kwargs)

        if not _wait_health(llama_health_url, timeout_s=args.startup_timeout, proc=llama_proc):
            raise RuntimeError(
                f"llama-server non è diventato pronto su {llama_health_url} "
                f"(controlla {LOGS_DIR / 'llama-server.log'})"
            )
        print(f"[Engine] llama-server PRONTO (PID {llama_proc.pid}).")

        if not args.direct:
            router_log_f = _open_rotated_log(LOGS_DIR / "router.log")
            router_env = os.environ.copy()
            router_env["SYSROUTER_CONFIG"] = str(router_cfg_path)
            router_env["LLAMA_SERVER_URL"] = f"{llama_url}/v1"
            router_env["LLAMA_API_KEY"] = llama_api_key
            router_env["LLAMA_CTX_SIZE"] = str(ctx_size)
            router_env["SYSROUTER_ADMIN_TOKEN_FILE"] = str(ADMIN_TOKEN_FILE)
            router_cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--host",
                router_cfg.host,
                "--port",
                str(router_cfg.port),
            ]
            router_kwargs: dict[str, Any] = {
                "stdout": router_log_f,
                "stderr": subprocess.STDOUT,
                "cwd": str(_REPO_ROOT),
                "env": router_env,
            }
            if platform.system().lower() != "windows":
                router_kwargs["start_new_session"] = True

            print(f"[Engine] Avvio router Sistema One su http://{router_cfg.host}:{router_cfg.port} ...")
            router_proc = job.start_contained(router_cmd, **router_kwargs)
            router_health_url = f"http://{router_cfg.host}:{router_cfg.port}/health"
            if not _wait_health(router_health_url, timeout_s=30.0, proc=router_proc):
                raise RuntimeError(
                    f"Router Sistema One non è diventato pronto su {router_health_url} "
                    f"(controlla {LOGS_DIR / 'router.log'})"
                )
            print(f"[Engine] Router Sistema One PRONTO (PID {router_proc.pid}).")

        router_url = f"http://{router_cfg.host}:{router_cfg.port}" if not args.direct else None
        state = {
            "supervisor_pid": os.getpid(),
            "supervisor_create_time": _safe_create_time(os.getpid()),
            "llama_pid": llama_proc.pid,
            "llama_create_time": _safe_create_time(llama_proc.pid),
            "router_pid": router_proc.pid if router_proc else None,
            "router_create_time": _safe_create_time(router_proc.pid) if router_proc else None,
            "direct": bool(args.direct),
            "focus": bool(focus_active),
            "preset": str(args.preset),
            "variant": chosen_variant,
            "llama_url": llama_url,
            "router_url": router_url,
            "ai_focus_state_file": router_cfg.optimizer.state_file,
            "gpu_state_file": str(GPU_STATE_FILE),
            "admin_token_file": str(ADMIN_TOKEN_FILE) if admin_token_created else None,
        }
        _write_json_atomic(PID_FILE, state)

        endpoint = router_url or llama_url
        print(f"[Engine] OPERATIVO -> {endpoint}/v1  (Ctrl+C o `engine.py down` per spegnere)")

        # Micro-warmup asincrono da 1 token (0 MB su disco, skip automatico a batteria/RAM bassa)
        warmup_enabled = not bool(getattr(args, "no_warmup", False))
        do_warmup, warmup_reason = should_run_warmup(preset, enabled=warmup_enabled)
        if do_warmup:
            def _is_engine_busy() -> bool:
                if router_url:
                    tok = resolve_admin_token(token_file=ADMIN_TOKEN_FILE)
                    if tok:
                        try:
                            r = httpx.get(
                                f"{router_url}/v1/admin/live-telemetry",
                                params={"limit": 1},
                                headers={"Authorization": f"Bearer {tok}"},
                                timeout=0.5,
                            )
                            if r.status_code == 200:
                                return int(r.json().get("active_requests", 0)) > 0
                        except Exception:
                            return False
                return False

            start_background_warmup(
                llama_url,
                llama_api_key,
                warmup_stop_event,
                is_busy_fn=_is_engine_busy,
            )
        else:
            print(f"[Warmup] Saltato: {warmup_reason}.")

        max_restarts = max(0, int(getattr(args, "max_restarts", 2)))
        idle_timeout_min = float(getattr(args, "idle_timeout", 0.0) or 0.0)
        stop_on_battery = bool(getattr(args, "stop_on_battery", False))
        watchdog_interval = float(os.getenv("SYSROUTER_WATCHDOG_INTERVAL_S", "20.0"))
        guard_interval = float(os.getenv("SYSROUTER_GUARD_INTERVAL_S", "15.0"))
        watchdog_backoff = float(os.getenv("SYSROUTER_WATCHDOG_BACKOFF_S", "3.0"))
        loop_sleep = max(0.05, min(0.5, watchdog_interval / 4.0, guard_interval / 4.0))

        last_wall = time.time()
        last_mono = time.monotonic()
        last_health_check = time.monotonic()
        last_guard_check = time.monotonic()
        direct_last_busy = time.monotonic()
        health_fail_streak = 0
        restarts_used = 0
        battery_warned = False

        while not stopping:
            if STOP_FILE.exists():
                stopping = True
                break
            if llama_proc.poll() is not None:
                print(
                    f"[Engine] llama-server terminato inattesamente (exit={llama_proc.returncode}). Arresto pulito.",
                    file=sys.stderr,
                )
                return 1
            if router_proc is not None and router_proc.poll() is not None:
                print(
                    f"[Engine] Router terminato inattesamente (exit={router_proc.returncode}). Arresto pulito.",
                    file=sys.stderr,
                )
                return 1

            now_wall = time.time()
            now_mono = time.monotonic()
            sleep_jump = _detect_sleep_jump(last_wall, last_mono, now_wall, now_mono)
            last_wall, last_mono = now_wall, now_mono
            if sleep_jump is not None:
                print(f"[Watchdog] Rilevato risveglio da sleep (+{sleep_jump}s): controllo /health...", file=sys.stderr)
                last_health_check = 0.0

            # Watchdog anti-hang su /health
            if now_mono - last_health_check >= watchdog_interval:
                last_health_check = now_mono
                ok_health = False
                try:
                    ok_health = httpx.get(llama_health_url, timeout=2.5).status_code == 200
                except Exception:
                    ok_health = False
                if ok_health:
                    health_fail_streak = 0
                else:
                    health_fail_streak += 1
                    print(f"[Watchdog] /health fallito ({health_fail_streak}/3)", file=sys.stderr)
                    if health_fail_streak >= 3:
                        if restarts_used >= max_restarts:
                            print("[Watchdog] Raggiunto max-restarts per hang llama-server: arresto.", file=sys.stderr)
                            return 1
                        restarts_used += 1
                        print(f"[Watchdog] Riavvio llama-server ({restarts_used}/{max_restarts})...", file=sys.stderr)
                        _stop_subprocess(llama_proc)
                        time.sleep(watchdog_backoff)
                        llama_proc = job.start_contained(_exec_cmd(llama_cmd), **popen_kwargs)
                        if not _wait_health(llama_health_url, timeout_s=args.startup_timeout, proc=llama_proc):
                            print("[Watchdog] Riavvio llama-server fallito.", file=sys.stderr)
                            return 1
                        health_fail_streak = 0
                        state["llama_pid"] = llama_proc.pid
                        state["llama_create_time"] = _safe_create_time(llama_proc.pid)
                        _write_json_atomic(PID_FILE, state)

            # Guardia GPU / RAM / Batteria / Idle auto-shutdown
            if now_mono - last_guard_check >= guard_interval:
                last_guard_check = now_mono
                gpu_snap = gpu_ctrl.snapshot()
                for warn in diagnose_gpu_health(gpu_snap):
                    print(f"[GPU GUARD] {warn}", file=sys.stderr)

                free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
                if free_ram_gib < 2.0:
                    print(f"[RAM GUARD] RAM libera critica ({free_ram_gib:.2f} GiB)!", file=sys.stderr)

                on_batt, batt_pct = _check_battery_guard()
                if on_batt:
                    if not battery_warned:
                        pct_txt = f" ({batt_pct}%)" if batt_pct is not None else ""
                        print(f"[BATTERY GUARD] Portatile su batteria{pct_txt}: prestazioni possibili ridotte.", file=sys.stderr)
                        battery_warned = True
                    if stop_on_battery:
                        print("[Engine] --stop-on-battery attivo: spegnimento ordinato.")
                        stopping = True
                        break
                else:
                    battery_warned = False

                if idle_timeout_min > 0:
                    idle_s, active_streams = _query_idle_seconds(router_url, llama_url, args.direct)
                    if idle_s is None:
                        if active_streams > 0:
                            direct_last_busy = time.monotonic()
                        idle_s = time.monotonic() - direct_last_busy
                    if active_streams == 0 and idle_s >= idle_timeout_min * 60.0:
                        print(f"[Engine] Inattività >= {idle_timeout_min:.0f} min: auto-shutdown ordinato.")
                        stopping = True
                        break

            time.sleep(loop_sleep)

        return 0
    finally:
        warmup_stop_event.set()
        print("[Engine] Spegnimento ordinato...")
        watched_vram_pids = {llama_proc.pid} if llama_proc is not None else set()
        _stop_subprocess(router_proc)
        _stop_subprocess(llama_proc)
        if gpu_profile_applied or GPU_STATE_FILE.exists():
            gpu_ctrl.restore_profile(GPU_STATE_FILE)
        if watched_vram_pids:
            released, rem_mb = gpu_ctrl.wait_vram_released(watched_vram_pids, timeout_s=5.0)
            if not released:
                print(f"[GPU] Avviso: {rem_mb} MB VRAM risultano ancora allocati.", file=sys.stderr)
        if focus_active:
            rest = optimizer.restore()
            print(f"[AI Focus] Ripristinati {rest['restored_count']} processi.")
        job.close()
        for f in (router_log_f, llama_log_f):
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass
        to_clean = [PID_FILE, LOCK_FILE, STOP_FILE]
        if admin_token_created:
            to_clean.append(ADMIN_TOKEN_FILE)
        for p in to_clean:
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        print("[Engine] Spento correttamente.")


def cmd_up(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    raw_rc = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    router_cfg_path = raw_rc if raw_rc.is_absolute() else (_REPO_ROOT / raw_rc)
    router_cfg = ConfigManager(router_cfg_path).current

    existing = _read_pid_state()
    if existing and _proc_matches(existing.get("supervisor_pid"), existing.get("supervisor_create_time")):
        print(f"Motore già attivo (PID {existing['supervisor_pid']}).")
        return 0

    run_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--preset",
        str(args.preset),
    ]
    if args.variant:
        run_cmd.extend(["--variant", args.variant])
    if args.llama_bin:
        run_cmd.extend(["--llama-bin", args.llama_bin])
    if args.models_dir:
        run_cmd.extend(["--models-dir", str(args.models_dir)])

    run_cmd.extend([
        "run",
        "--startup-timeout",
        str(args.startup_timeout),
        "--gpu-profile",
        str(getattr(args, "gpu_profile", "stock") or "stock"),
        "--idle-timeout",
        str(getattr(args, "idle_timeout", 0.0) or 0.0),
        "--max-restarts",
        str(getattr(args, "max_restarts", 2)),
    ])
    if args.focus:
        run_cmd.append("--focus")
    if getattr(args, "focus_mode", None):
        run_cmd.extend(["--focus-mode", args.focus_mode])
    if args.direct:
        run_cmd.append("--direct")
    if args.skip_preflight:
        run_cmd.append("--skip-preflight")
    if getattr(args, "strict_preflight", False):
        run_cmd.append("--strict-preflight")
    if getattr(args, "stop_on_battery", False):
        run_cmd.append("--stop-on-battery")
    if getattr(args, "no_warmup", False):
        run_cmd.append("--no-warmup")
    if getattr(args, "slot_save_dir", None):
        run_cmd.extend(["--slot-save-dir", str(args.slot_save_dir)])

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sup_log = _open_rotated_log(LOGS_DIR / "supervisor.log")
    sup_env = os.environ.copy()
    sup_env["PYTHONUTF8"] = "1"
    sup_env["PYTHONIOENCODING"] = "utf-8"
    kwargs: dict[str, Any] = {
        "stdout": sup_log,
        "stderr": subprocess.STDOUT,
        "cwd": str(_REPO_ROOT),
        "env": sup_env,
    }
    if platform.system().lower() == "windows":
        kwargs["creationflags"] = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
            | getattr(subprocess, "DETACHED_PROCESS", 0x8)
        )
    else:
        kwargs["start_new_session"] = True

    sup_proc = subprocess.Popen(run_cmd, **kwargs)
    sup_log.close()

    llama_host = str(preset.get("llama_host", "127.0.0.1"))
    llama_port = int(preset.get("llama_port", 8081))
    target_health = (
        f"http://{llama_host}:{llama_port}/health"
        if args.direct
        else f"http://{router_cfg.host}:{router_cfg.port}/health"
    )

    print(f"[Engine] Avvio in background (supervisore PID {sup_proc.pid})... attendo {target_health}")
    ok = _wait_health(target_health, timeout_s=args.startup_timeout + 30.0, proc=sup_proc)
    if not ok:
        print(
            f"ERRORE: avvio fallito. Controlla {LOGS_DIR / 'supervisor.log'} e {LOGS_DIR / 'llama-server.log'}.",
            file=sys.stderr,
        )
        return 1

    pid_deadline = time.monotonic() + 5.0
    while not PID_FILE.exists() and sup_proc.poll() is None and time.monotonic() < pid_deadline:
        time.sleep(0.05)

    endpoint = f"http://{llama_host}:{llama_port}/v1" if args.direct else f"http://{router_cfg.host}:{router_cfg.port}/v1"
    print(f"[Engine] PRONTO -> {endpoint}")
    return 0


def cmd_down(_args: argparse.Namespace) -> int:
    state = _read_pid_state()
    state_file = str(RUNTIME_DIR / "ai_focus_state.json")
    gpu_state_file = GPU_STATE_FILE
    watched_pids: set[int] = set()
    admin_tok_path: Path | None = None

    if state:
        state_file = str(state.get("ai_focus_state_file") or state_file)
        if state.get("gpu_state_file"):
            gpu_state_file = Path(str(state["gpu_state_file"]))
        if state.get("admin_token_file"):
            admin_tok_path = Path(str(state["admin_token_file"]))
        if state.get("llama_pid"):
            watched_pids.add(int(state["llama_pid"]))

        sup = _proc_matches(state.get("supervisor_pid"), state.get("supervisor_create_time"))
        if sup is not None:
            print(f"[Engine] Arresto ordinato supervisore PID {sup.pid}...")
            try:
                STOP_FILE.parent.mkdir(parents=True, exist_ok=True)
                STOP_FILE.write_text("stop\n", encoding="utf-8")
                sup.wait(timeout=12.0)
            except psutil.TimeoutExpired:
                print("[Engine] Timeout stop ordinato, fallback terminazione albero processi...", file=sys.stderr)
                _terminate_process_tree(sup, timeout_s=8.0)
            except Exception:
                pass

        # Fallback: pulizia ricorsiva di eventuali figli sopravvissuti (con create_time guard)
        for key_pid, key_ct in (("router_pid", "router_create_time"), ("llama_pid", "llama_create_time")):
            child = _proc_matches(state.get(key_pid), state.get(key_ct))
            if child is not None:
                _terminate_process_tree(child, timeout_s=8.0)

        for p in (PID_FILE, LOCK_FILE, STOP_FILE):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    else:
        print("[Engine] Nessun engine.pid attivo trovato.")
        lock_owner_alive = False
        if LOCK_FILE.exists():
            owner_pid, owner_ctime = _parse_lock_owner(LOCK_FILE)
            if owner_pid is not None and _proc_matches(owner_pid, owner_ctime) is not None:
                lock_owner_alive = True
            else:
                try:
                    LOCK_FILE.unlink()
                except Exception:
                    pass
        if STOP_FILE.exists():
            try:
                STOP_FILE.unlink()
            except Exception:
                pass
        if not lock_owner_alive and ADMIN_TOKEN_FILE.exists():
            admin_tok_path = ADMIN_TOKEN_FILE

    if admin_tok_path and admin_tok_path.exists():
        try:
            admin_tok_path.unlink()
        except Exception:
            pass

    gpu_ctrl = GpuController()
    if gpu_state_file.exists():
        gpu_ctrl.restore_profile(gpu_state_file)
    if watched_pids:
        released, rem_mb = gpu_ctrl.wait_vram_released(watched_pids, timeout_s=5.0)
        if not released:
            print(f"[GPU] Avviso: {rem_mb} MB VRAM risultano ancora allocati dai PID precedenti.", file=sys.stderr)

    # Ripristina sempre eventuali processi salvati su disco da AI Focus Mode (cross-processo / post-crash)
    opt = ResourceOptimizer(state_path=state_file)
    if Path(state_file).exists():
        rest = opt.restore()
        print(f"[AI Focus] Ripristino da disco: {rest['restored_count']} processi ripristinati.")

    print("[Engine] Down completato.")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    llama_cmd, model_path, chosen = build_llama_command(
        preset,
        args.variant,
        llama_bin=args.llama_bin,
        models_dir_override=args.models_dir,
    )
    if args.print_cmd:
        print(shlex.join(llama_cmd))
        return 0

    state = _read_pid_state()
    running = bool(state and _proc_matches(state.get("supervisor_pid"), state.get("supervisor_create_time")))
    print("=== Sistema One Engine Status ===")
    print(f"Stato      : {'ATTIVO' if running else 'SPENTO'}")
    print(f"Preset     : {args.preset.name} (variante: {chosen})")
    print(f"Modello    : {model_path} ({'presente' if model_path.exists() else 'MANCANTE'})")
    if running and state:
        print(f"Supervisore: PID {state['supervisor_pid']} | direct={state['direct']} | focus={state['focus']}")
        print(f"llama-srv  : PID {state['llama_pid']} -> {state['llama_url']}")
        if state.get("router_url"):
            print(f"Router     : PID {state['router_pid']} -> {state['router_url']}")

    opt = ResourceOptimizer()
    gpu_snap = opt._query_nvidia_smi()
    vm = psutil.virtual_memory()
    if gpu_snap.available:
        print(
            f"GPU        : {gpu_snap.name} | VRAM libera {gpu_snap.vram_free_mb}/{gpu_snap.vram_total_mb} MB | "
            f"{gpu_snap.pstate} | {gpu_snap.temp_c}°C | {gpu_snap.power_draw_w:.1f}/{gpu_snap.power_limit_w:.0f}W | "
            f"Clk {gpu_snap.clock_graphics_mhz}/{gpu_snap.clock_mem_mhz} MHz | "
            f"PCIe Gen{gpu_snap.pcie_gen} x{gpu_snap.pcie_width}"
        )
        for warn in diagnose_gpu_health(gpu_snap):
            print(f"GPU Guard  : [AVVISO] {warn}")
    print(f"RAM        : libera {vm.available / (1024 ** 2):.0f}/{vm.total / (1024 ** 2):.0f} MB")
    return 0


def _sample_resources(opt: ResourceOptimizer) -> tuple[int | None, float]:
    gpu = opt._query_nvidia_smi()
    vram_used_mb = gpu.vram_used_mb if gpu.available else None
    ram_free_gib = psutil.virtual_memory().available / (1024 ** 3)
    return vram_used_mb, ram_free_gib


def _evaluate_bench_gates(
    metrics: dict[str, Any],
    gates: dict[str, Any],
) -> list[tuple[str, bool, str]]:
    min_decode = float(gates.get("min_decode_tps", 20.0))
    max_ttft_cached = float(gates.get("max_ttft_cached_s", 5.0))
    max_ttft_cold_16k = float(gates.get("max_ttft_cold_16k_s", 60.0))
    min_cache_hit = float(gates.get("min_cache_hit_ratio", 0.80))

    avg_decode = metrics.get("avg_decode_tps")
    avg_cached = metrics.get("avg_ttft_cached_s")
    cold_16k = metrics.get("ttft_cold_16k_s")
    cache_hit = metrics.get("avg_cache_hit_long")

    return [
        (
            "decode_tps",
            avg_decode is not None and avg_decode >= min_decode,
            f"{avg_decode:.1f} tok/s (soglia >= {min_decode:.1f})" if avg_decode is not None else "dato mancante",
        ),
        (
            "ttft_cached",
            avg_cached is not None and avg_cached <= max_ttft_cached,
            f"{avg_cached:.2f} s (soglia <= {max_ttft_cached:.1f} s)" if avg_cached is not None else "dato mancante",
        ),
        (
            "ttft_cold_16k",
            cold_16k is not None and cold_16k <= max_ttft_cold_16k,
            f"{cold_16k:.2f} s (soglia <= {max_ttft_cold_16k:.1f} s)" if cold_16k is not None else "dato mancante",
        ),
        (
            "cache_hit_ratio",
            cache_hit is not None and cache_hit >= min_cache_hit,
            f"{cache_hit * 100.0:.1f}% (soglia >= {min_cache_hit * 100.0:.0f}%)"
            if cache_hit is not None
            else "dato mancante",
        ),
    ]


def cmd_bench(args: argparse.Namespace) -> int:
    ka = KeepAwake.create(enabled=True)
    try:
        with ka.hold():
            return _cmd_bench_impl(args)
    finally:
        ka.close()


def _cmd_bench_impl(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    gates = preset.get("bench_gates", {})
    base_url = args.url.rstrip("/")
    chat_url = f"{base_url}/v1/chat/completions"
    bench_model = "sysrouter/fast" if str(args.model).strip().lower() == "sysrouter/auto" else args.model
    runs = max(2, int(args.runs))
    api_key = os.getenv("LLAMA_API_KEY", "").strip() or None
    req_extra: dict[str, Any] = {"headers": {"Authorization": f"Bearer {api_key}"}} if api_key else {}

    print(f"=== Sistema One Benchmark ({chat_url}, {runs} run per profilo: 1 cold + {runs - 1} cached) ===")
    # 1. Warmup
    print("Warmup...")
    httpx.post(
        chat_url,
        json={
            "model": bench_model,
            "messages": [{"role": "user", "content": "Rispondi solo OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=120.0,
        **req_extra,
    ).raise_for_status()

    # Prompt di lunghezza approssimativa 200, 4k, 16k token (~4 char/token)
    base_block = "def compute_sum(items: list[int]) -> int:\n    return sum(x for x in items if x > 0)\n"
    profiles = [
        ("200t", base_block * 8),
        ("4kt", base_block * 160),
        ("16kt", base_block * 640),
    ]

    opt = ResourceOptimizer()
    all_decode_tps: list[float] = []
    all_cached_ttfts: list[float] = []
    long_cache_ratios: list[float] = []
    ttft_cold_16k_s: float | None = None
    peak_vram_used_mb: int | None = None
    min_ram_free_gib: float | None = None

    for label, ctx_text in profiles:
        cold_ttft_s: float | None = None
        cached_ttfts: list[float] = []
        decode_tps_list: list[float] = []
        cache_ratios: list[float] = []

        for run_idx in range(1, runs + 1):
            t0 = time.perf_counter()
            prompt = f"Analizza brevemente questo codice ({label}):\n```python\n{ctx_text}\n```\nTurno {run_idx}: indica la complessità."
            resp = httpx.post(
                chat_url,
                json={
                    "model": bench_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=300.0,
                **req_extra,
            )
            resp.raise_for_status()
            elapsed = time.perf_counter() - t0
            data = resp.json()
            timings = data.get("timings") or {}
            prompt_n = float(timings.get("prompt_n", 0) or 0)
            cache_n = float(timings.get("cache_n", 0) or 0)
            prompt_ms = float(timings.get("prompt_ms", 0) or 0)
            pred_tps = float(timings.get("predicted_per_second", 0) or 0)
            ttft_s = (prompt_ms / 1000.0) if prompt_ms > 0 else elapsed

            if run_idx == 1:
                cold_ttft_s = ttft_s
                if label == "16kt":
                    ttft_cold_16k_s = ttft_s
            else:
                cached_ttfts.append(ttft_s)
                all_cached_ttfts.append(ttft_s)
                total_in = prompt_n + cache_n
                if total_in > 0:
                    ratio = cache_n / total_in
                    cache_ratios.append(ratio)
                    if label in ("4kt", "16kt"):
                        long_cache_ratios.append(ratio)

            if pred_tps > 0:
                decode_tps_list.append(pred_tps)
                all_decode_tps.append(pred_tps)

            vram_used_mb, ram_free_gib = _sample_resources(opt)
            if vram_used_mb is not None:
                peak_vram_used_mb = vram_used_mb if peak_vram_used_mb is None else max(peak_vram_used_mb, vram_used_mb)
            min_ram_free_gib = ram_free_gib if min_ram_free_gib is None else min(min_ram_free_gib, ram_free_gib)

        avg_cached = (sum(cached_ttfts) / len(cached_ttfts)) if cached_ttfts else 0.0
        avg_tps = (sum(decode_tps_list) / len(decode_tps_list)) if decode_tps_list else 0.0
        avg_cache = (sum(cache_ratios) / len(cache_ratios) * 100.0) if cache_ratios else 0.0
        print(
            f"[{label:4s}] Cold TTFT={cold_ttft_s or 0.0:5.2f}s | Cached TTFT={avg_cached:5.2f}s | "
            f"Decode={avg_tps:5.1f} tok/s | Cache hit (t+1)={avg_cache:5.1f}%"
        )

    metrics = {
        "avg_decode_tps": (sum(all_decode_tps) / len(all_decode_tps)) if all_decode_tps else None,
        "avg_ttft_cached_s": (sum(all_cached_ttfts) / len(all_cached_ttfts)) if all_cached_ttfts else None,
        "ttft_cold_16k_s": ttft_cold_16k_s,
        "avg_cache_hit_long": (sum(long_cache_ratios) / len(long_cache_ratios)) if long_cache_ratios else None,
    }
    results = _evaluate_bench_gates(metrics, gates)

    vram_str = f"{peak_vram_used_mb} MB" if peak_vram_used_mb is not None else "N/D"
    ram_str = f"{min_ram_free_gib:.2f} GiB" if min_ram_free_gib is not None else "N/D"
    print(f"Risorse durante bench -> Picco VRAM usata: {vram_str} | RAM libera minima: {ram_str}")
    print("--- Verdetto Gate Q4 ---")
    all_passed = True
    for name, passed, detail in results:
        tag = "PASS" if passed else "FAIL"
        if not passed:
            all_passed = False
        print(f"  [{tag}] {name:16s}: {detail}")
    print(f"Esito complessivo: {'PASS' if all_passed else 'FAIL'}")

    if all_passed or getattr(args, "no_gate", False):
        return 0
    return 2


def cmd_tune(args: argparse.Namespace) -> int:
    """Mini auto-tuner offline su tune_grid: misura tok/s e RAM/VRAM senza riscrivere il preset."""
    disable_power_throttling()
    ka = KeepAwake.create(enabled=True)
    tune_job = WindowsJobController()
    try:
        with ka.hold():
            return _cmd_tune_impl(args, tune_job)
    finally:
        tune_job.close()
        ka.close()


def _cmd_tune_impl(args: argparse.Namespace, tune_job: WindowsJobController) -> int:
    preset = load_preset(args.preset)
    tune_grid = preset.get("tune_grid") or {}
    if not tune_grid:
        raise RuntimeError(f"Nessuna sezione `tune_grid` trovata in {args.preset}")

    llama_host = str(preset.get("llama_host", "127.0.0.1"))
    llama_port = int(preset.get("llama_port", 8081))
    if not _is_port_free(llama_host, llama_port):
        raise RuntimeError(f"Porta {llama_host}:{llama_port} occupata: esegui `down` prima di `tune`.")

    llama_health_url = f"http://{llama_host}:{llama_port}/health"
    chat_url = f"http://{llama_host}:{llama_port}/v1/chat/completions"
    base_block = "def compute_sum(items: list[int]) -> int:\n    return sum(x for x in items if x > 0)\n" * 160
    runs = max(2, int(args.runs))

    opt = ResourceOptimizer()
    all_results: list[dict[str, Any]] = []

    print(f"=== Sistema One Auto-Tuner ({len(tune_grid)} configurazioni, {runs} run su 4kt ciascuna) ===")
    for name, raw_cand in tune_grid.items():
        cand_args = [str(a) for a in (raw_cand or [])]
        cmd, model_path, chosen_var_name = _build_tune_candidate_cmd(
            preset,
            args.variant,
            cand_args,
            llama_bin=args.llama_bin,
            models_dir_override=args.models_dir,
        )
        all_ok, _present, missing_shards, _bytes = variant_files_status(
            model_path.parent,
            preset["variants"][chosen_var_name],
        )
        if not all_ok:
            raise RuntimeError(
                f"Shard GGUF mancanti in {model_path.parent}: {', '.join(missing_shards)}"
            )

        print(f"\n[Tune:{name}] Avvio: {' '.join(cand_args)}")
        llama_env = build_cuda_env(os.environ)
        proc: subprocess.Popen[Any] | None = None
        min_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
        min_vram_gib: float | None = None
        tps_list: list[float] = []
        cached_ttfts: list[float] = []
        cache_ratios: list[float] = []
        ok_cand = True
        err_msg = ""

        try:
            proc = tune_job.start_contained(
                _exec_cmd(cmd),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(_REPO_ROOT),
                env=llama_env,
            )
            if not _wait_health(llama_health_url, timeout_s=args.startup_timeout, proc=proc):
                ok_cand = False
                err_msg = "startup_timeout_or_exit"
            else:
                httpx.post(
                    chat_url,
                    json={
                        "model": "qwen4-35b-a3b",
                        "messages": [{"role": "user", "content": "OK"}],
                        "max_tokens": 8,
                        "temperature": 0.0,
                    },
                    timeout=120.0,
                ).raise_for_status()

                for r_idx in range(1, runs + 1):
                    t0 = time.perf_counter()
                    resp = httpx.post(
                        chat_url,
                        json={
                            "model": "qwen4-35b-a3b",
                            "messages": [{"role": "user", "content": f"Analizza:\n{base_block}\nTurno {r_idx}"}],
                            "max_tokens": 64,
                            "temperature": 0.0,
                        },
                        timeout=300.0,
                    )
                    resp.raise_for_status()
                    elapsed = time.perf_counter() - t0
                    timings = resp.json().get("timings") or {}
                    pred_tps = float(timings.get("predicted_per_second", 0) or 0)
                    prompt_ms = float(timings.get("prompt_ms", 0) or 0)
                    prompt_n = float(timings.get("prompt_n", 0) or 0)
                    cache_n = float(timings.get("cache_n", 0) or 0)
                    if pred_tps > 0:
                        tps_list.append(pred_tps)
                    if r_idx > 1:
                        cached_ttfts.append((prompt_ms / 1000.0) if prompt_ms > 0 else elapsed)
                        if prompt_n + cache_n > 0:
                            cache_ratios.append(cache_n / (prompt_n + cache_n))

                    gpu = opt._query_nvidia_smi()
                    if gpu.available:
                        vf = gpu.vram_free_mb / 1024.0
                        min_vram_gib = vf if min_vram_gib is None else min(min_vram_gib, vf)
                    rf = psutil.virtual_memory().available / (1024 ** 3)
                    min_ram_gib = min(min_ram_gib, rf)
        except Exception as exc:
            ok_cand = False
            err_msg = str(exc)
        finally:
            _stop_subprocess(proc)

        avg_tps = round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0
        avg_ttft = round(sum(cached_ttfts) / len(cached_ttfts), 2) if cached_ttfts else 0.0
        avg_cache = round(sum(cache_ratios) / len(cache_ratios) * 100.0, 1) if cache_ratios else 0.0
        entry = {
            "name": name,
            "args": cand_args,
            "ok": ok_cand,
            "error": err_msg,
            "decode_tps": avg_tps,
            "ttft_cached_s": avg_ttft,
            "cache_hit_pct": avg_cache,
            "min_ram_free_gib": round(min_ram_gib, 2),
            "min_vram_free_gib": round(min_vram_gib, 2) if min_vram_gib is not None else None,
        }
        all_results.append(entry)
        print(
            f"[Tune:{name}] ok={ok_cand} | TPS={avg_tps:.1f} | TTFT_cache={avg_ttft:.2f}s | "
            f"RAM_min={entry['min_ram_free_gib']:.2f}GiB | VRAM_min={entry['min_vram_free_gib']}GiB"
        )

    ranked = _rank_tune_results(
        all_results,
        min_free_ram_gib=args.min_ram_gib,
        min_free_vram_gib=args.min_vram_gib,
    )
    print("\n=== Classifica Finale `omen tune` ===")
    if not ranked:
        print("Nessun candidato ha superato i vincoli di RAM/VRAM libera!", file=sys.stderr)
        return 2

    for idx, r in enumerate(ranked, start=1):
        print(
            f"  #{idx} {r['name']:20s} | {r['decode_tps']:5.1f} tok/s | TTFT={r['ttft_cached_s']:4.2f}s | "
            f"cache={r['cache_hit_pct']:4.1f}% | RAM_min={r['min_ram_free_gib']:.2f}GiB"
        )
    winner = ranked[0]
    print("\nSnippet suggerito per `variants.<variante>.extra_args` nel preset:")
    print(yaml.safe_dump({"extra_args": winner["args"]}, sort_keys=False).strip())
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    report = run_doctor(
        args.preset,
        args.variant,
        llama_bin=args.llama_bin,
        models_dir_override=args.models_dir,
        runtime_dir=RUNTIME_DIR,
        verify_sha256=args.verify_sha256,
        strict=args.strict,
    )
    print_doctor_report(report)
    return int(report["exit_code"])


def cmd_soak(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    ka = KeepAwake.create(enabled=True)
    try:
        with ka.hold():
            report = run_soak(
                args.url,
                args.model,
                turns=args.turns,
                gates=preset.get("bench_gates", {}),
                skip_tool_tests=args.skip_tool_tests,
                min_free_ram_gib=args.min_ram_gib,
                min_free_vram_gib=args.min_vram_gib,
                api_key=os.getenv("LLAMA_API_KEY") or None,
            )
    finally:
        ka.close()
    print_soak_report(report)
    return int(report["exit_code"])


def cmd_audit(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    raw_rc = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    router_cfg_path = raw_rc if raw_rc.is_absolute() else (_REPO_ROOT / raw_rc)
    router_cfg = ConfigManager(router_cfg_path).current
    db_path = args.db or Path(router_cfg.sqlite_path)
    runtime_dir = args.runtime_dir or RUNTIME_DIR
    report = run_audit(runtime_dir=runtime_dir, db_path=db_path)
    print_audit_report(report)
    return int(report["exit_code"])


def cmd_thinking(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    raw_rc = Path(str(preset.get("router_config", "profiles/config.omen_qwen4.yaml")))
    router_cfg_path = raw_rc if raw_rc.is_absolute() else (_REPO_ROOT / raw_rc)
    router_cfg = ConfigManager(router_cfg_path).current
    router_url = (args.url or f"http://{router_cfg.host}:{router_cfg.port}").rstrip("/")
    token = resolve_admin_token(token_file=ADMIN_TOKEN_FILE)
    if not token:
        print(
            "ERRORE: token admin non trovato (.runtime/admin.token). Avvia prima il motore con `omen up`.",
            file=sys.stderr,
        )
        return 1
    headers = {"Authorization": f"Bearer {token}"}
    if args.mode is None:
        resp = httpx.get(f"{router_url}/v1/admin/thinking", headers=headers, timeout=2.0)
        if resp.status_code != 200:
            print(f"ERRORE router HTTP {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
            return 1
        data = resp.json()
        print(f"Thinking mode attivo: {data.get('mode', 'auto').upper()}")
        return 0

    resp = httpx.post(
        f"{router_url}/v1/admin/thinking",
        json={"mode": args.mode},
        headers=headers,
        timeout=2.0,
    )
    if resp.status_code != 200:
        print(f"ERRORE router HTTP {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
        return 1
    data = resp.json()
    print(f"Thinking mode aggiornato a caldo -> {data.get('mode', args.mode).upper()} (senza riavvio)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sistema One Engine — Launcher llama.cpp + Router")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--llama-bin", type=str, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--preset", type=Path, default=argparse.SUPPRESS)
    common.add_argument("--variant", type=str, default=argparse.SUPPRESS)
    common.add_argument("--llama-bin", type=str, default=argparse.SUPPRESS)
    common.add_argument("--models-dir", type=Path, default=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, help_text in (("run", "Avvia in foreground (supervisore)"), ("up", "Avvia in background e attende /health")):
        p = sub.add_parser(name, parents=[common], help=help_text)
        p.add_argument("--focus", action="store_true", help="Attiva AI Focus Mode (ripristinato automaticamente su down)")
        p.add_argument(
            "--focus-mode",
            choices=["throttle", "suspend", "terminate"],
            default=None,
            help="Modalità AI Focus da applicare quando --focus è attivo",
        )
        p.add_argument(
            "--gpu-profile",
            choices=["stock", "quiet", "performance"],
            default="stock",
            help="Profilo GPU sicuro (zero overclock): stock (default), quiet o performance",
        )
        p.add_argument("--idle-timeout", type=float, default=0.0, help="Minuti di inattività prima dell'auto-shutdown (0=off)")
        p.add_argument("--stop-on-battery", action="store_true", help="Spegne automaticamente se il portatile passa a batteria")
        p.add_argument("--max-restarts", type=int, default=2, help="Max riavvii watchdog anti-hang")
        p.add_argument("--direct", action="store_true", help="Solo llama-server senza proxy FastAPI")
        p.add_argument("--startup-timeout", type=float, default=180.0)
        p.add_argument("--skip-preflight", action="store_true")
        p.add_argument(
            "--strict-preflight",
            action="store_true",
            help="Blocca l'avvio se uno qualsiasi dei check RAM/VRAM/build emette avvisi",
        )
        p.add_argument(
            "--no-warmup",
            action="store_true",
            help="Disabilita il micro-warmup da 1 token al boot (comunque saltato a batteria o con RAM < 18 GiB)",
        )
        p.add_argument(
            "--slot-save-dir",
            type=Path,
            default=None,
            help="Avanzato (opt-in): cartella per --slot-save-path su SSD (spento di default per risparmiare disco)",
        )

    sub.add_parser("down", parents=[common], help="Spegne ordinatamente motore, llama-server e ripristina AI Focus + GPU")

    p_st = sub.add_parser("status", parents=[common], help="Stato processi, GPU, VRAM/RAM o comando manuale")
    p_st.add_argument("--print-cmd", action="store_true", help="Stampa il comando manuale llama-server")

    p_th = sub.add_parser(
        "thinking",
        parents=[common],
        help="Mostra o cambia a caldo la modalità thinking (auto | on | off) senza riavviare",
    )
    p_th.add_argument("mode", nargs="?", choices=["auto", "on", "off"], default=None)
    p_th.add_argument("--url", type=str, default=None, help="URL base router (default da config)")

    p_b = sub.add_parser("bench", parents=[common], help="Benchmark ripetibile (200 / 4k / 16k tok) con TTFT, tok/s e cache_n")
    p_b.add_argument("--url", type=str, default="http://127.0.0.1:4000")
    p_b.add_argument("--model", type=str, default="sysrouter/auto")
    p_b.add_argument("--runs", type=int, default=3)
    p_b.add_argument("--no-gate", action="store_true", help="Restituisce exit code 0 anche se un gate Q4 fallisce")

    p_t = sub.add_parser("tune", parents=[common], help="Confronta profili thread/MoE/MTP1 in locale e stampa la configurazione migliore")
    p_t.add_argument("--runs", type=int, default=2)
    p_t.add_argument("--startup-timeout", type=float, default=180.0)
    p_t.add_argument("--min-ram-gib", type=float, default=3.2)
    p_t.add_argument("--min-vram-gib", type=float, default=1.0)

    p_doc = sub.add_parser("doctor", parents=[common], help="Controllo pre-avvio (build, GGUF, porte, .runtime, RAM, GPU, batteria)")
    p_doc.add_argument("--verify-sha256", action="store_true", help="Verifica anche SHA256 del file GGUF")
    p_doc.add_argument("--strict", action="store_true", help="Fallisce (exit 1) anche in presenza di WARN")

    p_sk = sub.add_parser("soak", parents=[common], help="Soak test live: #33743 thinking, tool/diff, sidecar, cancel e N turni")
    p_sk.add_argument("--url", type=str, default="http://127.0.0.1:4000")
    p_sk.add_argument("--model", type=str, default="sysrouter/auto")
    p_sk.add_argument("--turns", type=int, default=60)
    p_sk.add_argument("--skip-tool-tests", action="store_true")
    p_sk.add_argument("--min-ram-gib", type=float, default=3.2)
    p_sk.add_argument("--min-vram-gib", type=float, default=1.0)

    p_au = sub.add_parser("audit", parents=[common], help="Audit post-sessione: 0 residui .runtime, 0 segreti in SQLite e KPI")
    p_au.add_argument("--db", type=Path, default=None)
    p_au.add_argument("--runtime-dir", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.cmd == "run":
            sys.exit(cmd_run(args))
        elif args.cmd == "up":
            sys.exit(cmd_up(args))
        elif args.cmd == "down":
            sys.exit(cmd_down(args))
        elif args.cmd == "status":
            sys.exit(cmd_status(args))
        elif args.cmd == "thinking":
            sys.exit(cmd_thinking(args))
        elif args.cmd == "bench":
            sys.exit(cmd_bench(args))
        elif args.cmd == "tune":
            sys.exit(cmd_tune(args))
        elif args.cmd == "doctor":
            sys.exit(cmd_doctor(args))
        elif args.cmd == "soak":
            sys.exit(cmd_soak(args))
        elif args.cmd == "audit":
            sys.exit(cmd_audit(args))
    except Exception as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
