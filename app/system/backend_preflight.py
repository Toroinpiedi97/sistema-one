from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

from app.backends.registry import (
    DEFAULT_BACKENDS_DIR,
    discover_backends,
    load_backend_spec,
    resolve_backend_launcher,
)
from app.backends.spec import BackendSpec
from app.system.optimizer import ResourceOptimizer


@dataclass(frozen=True)
class PreflightResult:
    ok: bool
    engine: str
    binary_resolved: str | None
    model_or_config_resolved: str | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    ram_free_gib: float
    vram_free_gib: float | None


def is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) != 0


def resolve_backend_binary(spec: BackendSpec, *, env: dict[str, str] | None = None) -> str | None:
    src_env = env if env is not None else os.environ
    raw = (src_env.get(spec.binary_env_var, "").strip() if spec.binary_env_var else "") or spec.binary_name
    candidate = Path(raw)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(raw)


def _resolve_model_or_config(spec: BackendSpec, *, env: dict[str, str]) -> tuple[str | None, str | None]:
    cfg_val = env.get(spec.config_env_var, "").strip() if spec.config_env_var else ""
    if cfg_val:
        if Path(cfg_val).exists():
            return cfg_val, None
        return None, f"File di configurazione {spec.config_env_var} non trovato: {cfg_val}"

    model_val = env.get(spec.model_env_var, "").strip() if spec.model_env_var else ""
    if model_val:
        if Path(model_val).exists():
            return model_val, None
        return None, f"Modello {spec.model_env_var} non trovato: {model_val}"

    return None, None


def run_backend_preflight(
    spec: BackendSpec,
    *,
    router_host: str = "127.0.0.1",
    router_port: int = 4000,
    check_router_port: bool = True,
    check_backend_port: bool = True,
    strict: bool = False,
    env: dict[str, str] | None = None,
    platform_name: str | None = None,
) -> PreflightResult:
    """Esegue i controlli fail-fast pre-avvio per qualsiasi backend (binario, launcher, porte, RAM, VRAM)."""
    src_env = dict(os.environ if env is None else env)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        resolve_backend_launcher(spec, platform_name=platform_name)
    except Exception as exc:
        errors.append(str(exc))

    binary_resolved = resolve_backend_binary(spec, env=src_env)
    fallback_runner = (
        src_env.get(spec.fallback_runner_env_var, "").strip()
        if spec.fallback_runner_env_var
        else ""
    )
    if not binary_resolved and not fallback_runner:
        hint = f" (o imposta {spec.binary_env_var})" if spec.binary_env_var else ""
        errors.append(f"Binario '{spec.binary_name}' non trovato nel PATH{hint}.")

    model_resolved, model_err = _resolve_model_or_config(spec, env=src_env)
    if model_err:
        errors.append(model_err)

    if check_backend_port and not is_port_free(spec.host, spec.port):
        errors.append(
            f"Porta backend occupata: {spec.host}:{spec.port} (possibile processo orfano in VRAM — verifica o spegni prima)."
        )
    if check_router_port and not is_port_free(router_host, router_port):
        errors.append(f"Porta router Sistema One occupata: {router_host}:{router_port}.")

    ram_free_gib = round(psutil.virtual_memory().available / (1024**3), 2)
    if spec.min_free_ram_gb > 0 and ram_free_gib < spec.min_free_ram_gb:
        warnings.append(
            f"RAM libera {ram_free_gib:.2f} GiB < soglia {spec.min_free_ram_gb:.1f} GiB per '{spec.name}' "
            "(rischio fallback su disco ~3x piu lento: chiudi app pesanti o esegui ai_focus.py)."
        )

    vram_free_gib: float | None = None
    if spec.min_free_vram_gb > 0:
        gpu = ResourceOptimizer()._query_nvidia_smi()
        if gpu.available:
            vram_free_gib = round(gpu.vram_free_mb / 1024.0, 2)
            if vram_free_gib < spec.min_free_vram_gb:
                warnings.append(
                    f"VRAM libera {vram_free_gib:.2f} GiB < soglia {spec.min_free_vram_gb:.1f} GiB ({gpu.name})."
                )

    if strict and warnings:
        errors.extend(warnings)

    return PreflightResult(
        ok=len(errors) == 0,
        engine=spec.name,
        binary_resolved=binary_resolved,
        model_or_config_resolved=model_resolved,
        errors=tuple(errors),
        warnings=tuple(warnings),
        ram_free_gib=ram_free_gib,
        vram_free_gib=vram_free_gib,
    )


def run_backend_stop_command(
    stop_command: tuple[str, ...] | list[str],
    *,
    binary_env_var: str | None = None,
    fallback_runner_env_var: str | None = None,
    timeout_s: float = 15.0,
    env: dict[str, str] | None = None,
) -> bool:
    """Esegue il comando di stop esplicito del backend (es. strata launch --stop) su Linux e Windows."""
    if not stop_command:
        return False
    src_env = dict(os.environ if env is None else env)
    if fallback_runner_env_var and src_env.get(fallback_runner_env_var, "").strip():
        return True
    cmd = [str(x) for x in stop_command]
    if binary_env_var and src_env.get(binary_env_var, "").strip():
        cmd[0] = src_env[binary_env_var].strip()
    resolved = cmd[0] if Path(cmd[0]).is_file() else shutil.which(cmd[0])
    if not resolved:
        print(f"[AVVISO] stop_command non eseguibile (binario non trovato): {cmd[0]}", file=sys.stderr)
        return False
    cmd[0] = resolved
    if platform.system().lower() == "windows" and resolved.lower().endswith((".cmd", ".bat")):
        cmd = ["cmd.exe", "/d", "/c", *cmd]
    try:
        proc = subprocess.run(
            cmd,
            env=src_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or "").strip()[:200]
            print(f"[AVVISO] stop_command terminato con rc={proc.returncode}: {err}", file=sys.stderr)
            return False
        return True
    except Exception as exc:
        print(f"[AVVISO] stop_command fallito ({type(exc).__name__}): {exc}", file=sys.stderr)
        return False


def build_launcher_command(
    spec: BackendSpec,
    *,
    platform_name: str | None = None,
) -> list[str]:
    """Costruisce il comando OS-native per eseguire lo script isolato del backend."""
    launcher = resolve_backend_launcher(spec, platform_name=platform_name)
    plat = (platform_name or platform.system()).lower()
    if plat.startswith("win"):
        shell = shutil.which("pwsh") or shutil.which("powershell") or "powershell"
        return [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher)]
    return ["bash", str(launcher)]


def _print_shell_exports(spec: BackendSpec) -> None:
    launcher = resolve_backend_launcher(spec, platform_name="linux")
    profile_path = (spec.profile_dir / "profile.yaml") if spec.profile_dir else ""
    kv = {
        "BACKEND_NAME": spec.name,
        "BACKEND_DISPLAY_NAME": spec.label,
        "BACKEND_BINARY_NAME": spec.binary_name,
        "BACKEND_HOST": spec.host,
        "BACKEND_PORT": str(spec.port),
        "BACKEND_BASE_URL": spec.base_url,
        "BACKEND_HEALTH_URL": spec.health_url,
        "BACKEND_FALLBACK_HEALTH_URL": spec.fallback_health_url or "",
        "BACKEND_MODEL_ID": spec.model_id,
        "BACKEND_STARTUP_TIMEOUT_S": str(spec.startup_timeout_s),
        "BACKEND_LAUNCHER": str(launcher),
        "BACKEND_PROFILE_PATH": str(profile_path),
        "BACKEND_STOP_CMD": shlex.join(spec.stop_command) if spec.stop_command else "",
        "BACKEND_STOP_TIMEOUT_S": str(spec.stop_timeout_s),
        "BACKEND_BINARY_ENV_VAR": spec.binary_env_var or "",
    }
    for key, val in kv.items():
        print(f"{key}={shlex.quote(val)}")


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preflight e metadata export per backend Sistema One")
    parser.add_argument("--backends-dir", type=Path, default=DEFAULT_BACKENDS_DIR)
    parser.add_argument("--list", action="store_true", help="Elenca i backend disponibili in backends/")
    parser.add_argument("--engine", type=str, default=None)
    parser.add_argument("--router-host", type=str, default="127.0.0.1")
    parser.add_argument("--router-port", type=int, default=4000)
    parser.add_argument("--no-backend-port-check", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--print-env", action="store_true", help="Stampa export bash per scripts/start.sh")
    parser.add_argument("--stop", action="store_true", help="Esegue stop_command dichiarato nel profilo")
    args = parser.parse_args(argv)

    if args.list:
        for name, spec in discover_backends(args.backends_dir).items():
            found = "OK" if resolve_backend_binary(spec) else "binario non in PATH"
            print(f"  - {name:12s} | {spec.label:38s} | bin={spec.binary_name} ({found}) | RAM>={spec.min_free_ram_gb:.0f}G")
        return 0

    if not args.engine:
        parser.error("Specifica --engine <nome> oppure --list")

    spec = load_backend_spec(args.engine, backends_dir=args.backends_dir)
    if args.stop:
        if not spec.stop_command:
            return 0
        ok = run_backend_stop_command(
            spec.stop_command,
            binary_env_var=spec.binary_env_var,
            fallback_runner_env_var=spec.fallback_runner_env_var,
            timeout_s=spec.stop_timeout_s,
        )
        return 0 if ok else 1

    res = run_backend_preflight(
        spec,
        router_host=args.router_host,
        router_port=args.router_port,
        check_backend_port=not args.no_backend_port_check,
        strict=args.strict,
    )
    for w in res.warnings:
        print(f"[AVVISO] {w}", file=sys.stderr)
    if not res.ok:
        for err in res.errors:
            print(f"[ERRORE] {err}", file=sys.stderr)
        return 1
    if args.print_env:
        _print_shell_exports(spec)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
