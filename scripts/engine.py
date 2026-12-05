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
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import httpx
import psutil
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import ConfigManager
from app.system.optimizer import ResourceOptimizer
from scripts.setup_model import DEFAULT_PRESET, load_preset, resolve_variant

RUNTIME_DIR = _REPO_ROOT / ".runtime"
LOGS_DIR = _REPO_ROOT / "logs"
PID_FILE = RUNTIME_DIR / "engine.pid"
LOCK_FILE = RUNTIME_DIR / "engine.lock"


class _WindowsJobObject:
    """Wrapper minimale per Windows Job Object con KILL_ON_JOB_CLOSE (zero processi orfani)."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if platform.system().lower() != "windows":
            return
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class IO_COUNTERS(ctypes.Structure):
                _fields_ = [(name, ctypes.c_uint64) for name in (
                    "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
                )]

            class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(
                job, 9, ctypes.byref(info), ctypes.sizeof(info)
            )
            if ok:
                self._handle = int(job)
            else:
                kernel32.CloseHandle(job)
        except Exception:
            self._handle = None

    def assign(self, pid: int) -> None:
        if not self._handle or platform.system().lower() != "windows":
            return
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            proc_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
            if proc_handle:
                try:
                    kernel32.AssignProcessToJobObject(self._handle, proc_handle)
                finally:
                    kernel32.CloseHandle(proc_handle)
        except Exception:
            pass

    def close(self) -> None:
        if self._handle and platform.system().lower() == "windows":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._handle = None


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


def build_llama_command(
    preset: dict[str, Any],
    variant_name: str | None = None,
    *,
    llama_bin: str | None = None,
    models_dir_override: Path | None = None,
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
        time.sleep(0.5)
    return False


def _stop_subprocess(proc: subprocess.Popen[Any] | None, timeout_s: float = 10.0) -> None:
    if proc is None or proc.poll() is not None:
        return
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
    skip_preflight: bool = False,
) -> None:
    if not model_path.exists():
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

    preflight = preset.get("preflight", {})
    min_ram_gib = float(preflight.get("min_free_ram_gib", 0.0))
    free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
    if min_ram_gib > 0 and free_ram_gib < min_ram_gib:
        print(
            f"[AVVISO] RAM libera attuale {free_ram_gib:.2f} GiB < soglia consigliata {min_ram_gib:.2f} GiB. "
            "Usa --focus o chiudi app pesanti.",
            file=sys.stderr,
        )


def cmd_run(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    llama_cmd, model_path, chosen_variant = build_llama_command(
        preset,
        args.variant,
        llama_bin=args.llama_bin,
        models_dir_override=args.models_dir,
    )
    router_cfg_path = _REPO_ROOT / str(preset.get("router_config", "profiles/config.omen_qwen4.yaml"))
    router_cfg = ConfigManager(router_cfg_path).current

    existing = _read_pid_state()
    if existing and _proc_matches(existing.get("supervisor_pid"), existing.get("supervisor_create_time")):
        print(
            f"Motore già attivo (PID {existing['supervisor_pid']}). Usa `scripts/engine.py down` prima di riavviare.",
            file=sys.stderr,
        )
        return 1

    _run_preflight(
        preset,
        model_path,
        direct=args.direct,
        router_port=router_cfg.port,
        skip_preflight=args.skip_preflight,
    )

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")

    optimizer = ResourceOptimizer(state_path=router_cfg.optimizer.state_file)
    focus_active = False
    job = _WindowsJobObject()
    llama_proc: subprocess.Popen[Any] | None = None
    router_proc: subprocess.Popen[Any] | None = None
    llama_log_f = None
    router_log_f = None
    stopping = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, _handle_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_stop)

    try:
        if args.focus and router_cfg.optimizer.enabled:
            res = optimizer.optimize(router_cfg.optimizer, dry_run=False)
            focus_active = True
            print(
                f"[AI Focus] Attivato ({res['requested_action']}): "
                f"{res['affected_count']} app gestite, {res['boosted_count']} LLM potenziati"
            )

        llama_host = str(preset.get("llama_host", "127.0.0.1"))
        llama_port = int(preset.get("llama_port", 8081))
        llama_health_url = f"http://{llama_host}:{llama_port}/health"

        llama_log_f = _open_rotated_log(LOGS_DIR / "llama-server.log")
        popen_kwargs: dict[str, Any] = {
            "stdout": llama_log_f,
            "stderr": subprocess.STDOUT,
            "cwd": str(_REPO_ROOT),
        }
        if platform.system().lower() != "windows":
            popen_kwargs["start_new_session"] = True

        print(f"[Engine] Avvio llama-server ({chosen_variant}) su http://{llama_host}:{llama_port} ...")
        llama_proc = subprocess.Popen(llama_cmd, **popen_kwargs)
        job.assign(llama_proc.pid)

        if not _wait_health(llama_health_url, timeout_s=args.startup_timeout, proc=llama_proc):
            raise RuntimeError(
                f"llama-server non è diventato pronto su {llama_health_url} "
                f"(controlla {LOGS_DIR / 'llama-server.log'})"
            )
        print(f"[Engine] llama-server PRONTO (PID {llama_proc.pid}).")

        router_health_url: str | None = None
        if not args.direct:
            router_log_f = _open_rotated_log(LOGS_DIR / "router.log")
            router_env = os.environ.copy()
            router_env["SYSROUTER_CONFIG"] = str(router_cfg_path)
            router_env["LLAMA_SERVER_URL"] = f"http://{llama_host}:{llama_port}/v1"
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
            router_proc = subprocess.Popen(router_cmd, **router_kwargs)
            job.assign(router_proc.pid)
            router_health_url = f"http://{router_cfg.host}:{router_cfg.port}/health"
            if not _wait_health(router_health_url, timeout_s=30.0, proc=router_proc):
                raise RuntimeError(
                    f"Router Sistema One non è diventato pronto su {router_health_url} "
                    f"(controlla {LOGS_DIR / 'router.log'})"
                )
            print(f"[Engine] Router Sistema One PRONTO (PID {router_proc.pid}).")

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
            "llama_url": f"http://{llama_host}:{llama_port}",
            "router_url": f"http://{router_cfg.host}:{router_cfg.port}" if not args.direct else None,
            "ai_focus_state_file": router_cfg.optimizer.state_file,
        }
        _write_json_atomic(PID_FILE, state)

        endpoint = state["router_url"] or state["llama_url"]
        print(f"[Engine] OPERATIVO -> {endpoint}/v1  (Ctrl+C o `engine.py down` per spegnere)")

        while not stopping:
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
            time.sleep(0.5)

        return 0
    finally:
        print("[Engine] Spegnimento ordinato...")
        _stop_subprocess(router_proc)
        _stop_subprocess(llama_proc)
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
        for p in (PID_FILE, LOCK_FILE):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
        print("[Engine] Spento correttamente.")


def cmd_up(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    router_cfg_path = _REPO_ROOT / str(preset.get("router_config", "profiles/config.omen_qwen4.yaml"))
    router_cfg = ConfigManager(router_cfg_path).current

    existing = _read_pid_state()
    if existing and _proc_matches(existing.get("supervisor_pid"), existing.get("supervisor_create_time")):
        print(f"Motore già attivo (PID {existing['supervisor_pid']}).")
        return 0

    run_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "run",
        "--preset",
        str(args.preset),
        "--startup-timeout",
        str(args.startup_timeout),
    ]
    if args.variant:
        run_cmd.extend(["--variant", args.variant])
    if args.focus:
        run_cmd.append("--focus")
    if args.direct:
        run_cmd.append("--direct")
    if args.llama_bin:
        run_cmd.extend(["--llama-bin", args.llama_bin])
    if args.models_dir:
        run_cmd.extend(["--models-dir", str(args.models_dir)])
    if args.skip_preflight:
        run_cmd.append("--skip-preflight")

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    sup_log = _open_rotated_log(LOGS_DIR / "supervisor.log")
    kwargs: dict[str, Any] = {
        "stdout": sup_log,
        "stderr": subprocess.STDOUT,
        "cwd": str(_REPO_ROOT),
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

    endpoint = f"http://{llama_host}:{llama_port}/v1" if args.direct else f"http://{router_cfg.host}:{router_cfg.port}/v1"
    print(f"[Engine] PRONTO -> {endpoint}")
    return 0


def cmd_down(_args: argparse.Namespace) -> int:
    state = _read_pid_state()
    state_file = ".runtime/ai_focus_state.json"

    if state:
        state_file = str(state.get("ai_focus_state_file") or state_file)
        sup = _proc_matches(state.get("supervisor_pid"), state.get("supervisor_create_time"))
        if sup is not None:
            print(f"[Engine] Arresto supervisore PID {sup.pid}...")
            try:
                sup.terminate()
                sup.wait(timeout=15.0)
            except psutil.TimeoutExpired:
                sup.kill()
                sup.wait(timeout=5.0)
            except Exception:
                pass

        # Fallback: verifica che nessun figlio sia rimasto vivo (usando create_time guard)
        for key_pid, key_ct in (("router_pid", "router_create_time"), ("llama_pid", "llama_create_time")):
            child = _proc_matches(state.get(key_pid), state.get(key_ct))
            if child is not None:
                try:
                    child.terminate()
                    child.wait(timeout=8.0)
                except psutil.TimeoutExpired:
                    child.kill()
                except Exception:
                    pass

        for p in (PID_FILE, LOCK_FILE):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass
    else:
        print("[Engine] Nessun engine.pid attivo trovato.")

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
    print(f"=== Sistema One Engine Status ===")
    print(f"Stato      : {'ATTIVO' if running else 'SPENTO'}")
    print(f"Preset     : {args.preset.name} (variante: {chosen})")
    print(f"Modello    : {model_path} ({'presente' if model_path.exists() else 'MANCANTE'})")
    if running and state:
        print(f"Supervisore: PID {state['supervisor_pid']} | direct={state['direct']} | focus={state['focus']}")
        print(f"llama-srv  : PID {state['llama_pid']} -> {state['llama_url']}")
        if state.get("router_url"):
            print(f"Router     : PID {state['router_pid']} -> {state['router_url']}")

    opt = ResourceOptimizer()
    snap = opt.scan_resources(ConfigManager(_REPO_ROOT / str(preset.get("router_config", "config.yaml"))).current.optimizer, top_n=1)
    gpu = snap["gpu"]
    ram = snap["system"]
    if gpu["available"]:
        print(f"GPU        : {gpu['name']} | VRAM libera {gpu['vram_free_mb']}/{gpu['vram_total_mb']} MB")
    print(f"RAM        : libera {ram['ram_free_mb']:.0f}/{ram['ram_total_mb']:.0f} MB")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    preset = load_preset(args.preset)
    gates = preset.get("bench_gates", {})
    base_url = args.url.rstrip("/")
    chat_url = f"{base_url}/v1/chat/completions"

    print(f"=== Sistema One Benchmark ({chat_url}) ===")
    # 1. Warmup
    print("Warmup...")
    httpx.post(
        chat_url,
        json={
            "model": args.model,
            "messages": [{"role": "user", "content": "Rispondi solo OK."}],
            "max_tokens": 8,
            "temperature": 0.0,
        },
        timeout=120.0,
    ).raise_for_status()

    # Prompt di lunghezza approssimativa 200, 4k, 16k token (~4 char/token)
    base_block = "def compute_sum(items: list[int]) -> int:\n    return sum(x for x in items if x > 0)\n"
    profiles = [
        ("200t", base_block * 8),
        ("4kt", base_block * 160),
        ("16kt", base_block * 640),
    ]

    for label, ctx_text in profiles:
        ttfts: list[float] = []
        decode_tps_list: list[float] = []
        cache_ratios: list[float] = []
        for run_idx in range(1, args.runs + 1):
            t0 = time.perf_counter()
            prompt = f"Analizza brevemente questo codice ({label}):\n```python\n{ctx_text}\n```\nTurno {run_idx}: indica la complessità."
            resp = httpx.post(
                chat_url,
                json={
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                },
                timeout=300.0,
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
            ttfts.append(ttft_s)
            if pred_tps > 0:
                decode_tps_list.append(pred_tps)
            total_in = prompt_n + cache_n
            if run_idx > 1 and total_in > 0:
                cache_ratios.append(cache_n / total_in)

        avg_ttft = sum(ttfts) / len(ttfts)
        avg_tps = (sum(decode_tps_list) / len(decode_tps_list)) if decode_tps_list else 0.0
        avg_cache = (sum(cache_ratios) / len(cache_ratios) * 100.0) if cache_ratios else 0.0
        print(
            f"[{label:4s}] TTFT={avg_ttft:5.2f}s | Decode={avg_tps:5.1f} tok/s | "
            f"Cache hit (t+1)={avg_cache:5.1f}%"
        )

    print(
        f"Soglie target (Q4): decode >= {gates.get('min_decode_tps', 20.0)} tok/s | "
        f"TTFT cache <= {gates.get('max_ttft_cached_s', 5.0)}s | "
        f"TTFT 16K cold <= {gates.get('max_ttft_cold_16k_s', 60.0)}s"
    )
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Sistema One Engine — Launcher llama.cpp + Router")
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--llama-bin", type=str, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)

    sub = parser.add_subparsers(dest="cmd", required=True)

    for name, help_text in (("run", "Avvia in foreground (supervisore)"), ("up", "Avvia in background e attende /health")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--focus", action="store_true", help="Attiva AI Focus Mode (ripristinato automaticamente su down)")
        p.add_argument("--direct", action="store_true", help="Solo llama-server senza proxy FastAPI")
        p.add_argument("--startup-timeout", type=float, default=180.0)
        p.add_argument("--skip-preflight", action="store_true")

    sub.add_parser("down", help="Spegne ordinatamente motore, llama-server e ripristina AI Focus")

    p_st = sub.add_parser("status", help="Stato processi, VRAM/RAM o comando manuale")
    p_st.add_argument("--print-cmd", action="store_true", help="Stampa il comando manuale llama-server")

    p_b = sub.add_parser("bench", help="Benchmark ripetibile (200 / 4k / 16k tok) con TTFT, tok/s e cache_n")
    p_b.add_argument("--url", type=str, default="http://127.0.0.1:8081")
    p_b.add_argument("--model", type=str, default="qwen4-35b-a3b")
    p_b.add_argument("--runs", type=int, default=3)

    args = parser.parse_args()
    try:
        if args.cmd == "run":
            sys.exit(cmd_run(args))
        elif args.cmd == "up":
            sys.exit(cmd_up(args))
        elif args.cmd == "down":
            sys.exit(cmd_down(args))
        elif args.cmd == "status":
            sys.exit(cmd_status(args))
        elif args.cmd == "bench":
            sys.exit(cmd_bench(args))
    except Exception as exc:
        print(f"ERRORE: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
