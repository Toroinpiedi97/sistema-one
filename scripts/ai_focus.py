#!/usr/bin/env python3
"""
AI Focus Mode CLI per Sistema One (HP Omen Max AI — RTX 5070 Ti 12 GB + 32 GB RAM).

Esempi:
  python3 scripts/ai_focus.py status
  python3 scripts/ai_focus.py optimize --dry-run
  python3 scripts/ai_focus.py optimize --apply --mode throttle
  python3 scripts/ai_focus.py optimize --apply --mode suspend
  python3 scripts/ai_focus.py optimize --apply --mode terminate
  python3 scripts/ai_focus.py restore --server http://127.0.0.1:4000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.backends.registry import (
    apply_backend_to_router_config,
    collect_all_backend_process_names,
    load_backend_spec,
)
from app.config import ConfigManager, OptimizerAction, OptimizerConfig
from app.security import resolve_admin_token
from app.system.optimizer import ResourceOptimizer


def _detect_running_engine_name() -> str | None:
    env_eng = os.getenv("SYSROUTER_ENGINE", "").strip()
    if env_eng:
        return env_eng
    pid_file = Path(os.getenv("SYSROUTER_RUNTIME_DIR") or str(_REPO_ROOT / ".runtime")) / "engine.pid"
    if pid_file.is_file():
        try:
            data = json.loads(pid_file.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("engine"):
                return str(data["engine"]).strip()
        except Exception:
            pass
    return None


def _resolve_optimizer_config(config_path: Path, engine_override: str | None) -> tuple[OptimizerConfig, str | None]:
    mgr = ConfigManager(config_path)
    cfg = mgr.current
    chosen = (engine_override or _detect_running_engine_name() or "").strip() or None
    if chosen:
        spec = load_backend_spec(chosen)
        cfg = apply_backend_to_router_config(cfg, spec)
        return cfg.optimizer, spec.name

    all_procs = collect_all_backend_process_names()
    if all_procs:
        existing_low = {p.lower() for p in cfg.optimizer.protected_processes}
        extra = [p for p in all_procs if p.lower() not in existing_low]
        if extra:
            cfg = cfg.model_copy(
                update={
                    "optimizer": cfg.optimizer.model_copy(
                        update={"protected_processes": [*cfg.optimizer.protected_processes, *extra]}
                    )
                }
            )
    active_name = mgr.active_backend.name if mgr.active_backend is not None else None
    return cfg.optimizer, active_name


def _auth_headers(explicit_token: str | None) -> dict[str, str]:
    token = (explicit_token or resolve_admin_token()).strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _print_status(data: dict, active_engine: str | None = None) -> None:
    gpu = data["gpu"]
    sys_info = data["system"]
    summary = data["summary"]
    eng_tag = f" | engine={active_engine}" if active_engine else ""
    print(f"=== Sistema One — AI Focus Monitor ({data['platform']}{eng_tag}) ===")
    if gpu["available"]:
        warn = " [VRAM BASSA!]" if gpu["below_recommended_free_vram"] else ""
        print(
            f"GPU : {gpu['name']} | VRAM {gpu['vram_used_mb']}/{gpu['vram_total_mb']} MB "
            f"(libera: {gpu['vram_free_mb']} MB) | Load {gpu['gpu_util_pct']}% | {gpu['temp_c']}°C{warn}"
        )
    else:
        print("GPU : nvidia-smi non rilevato in questo ambiente")

    ram_warn = " [RAM BASSA!]" if sys_info["below_recommended_free_ram"] else ""
    print(
        f"RAM : {sys_info['ram_used_mb']:.0f}/{sys_info['ram_total_mb']:.0f} MB "
        f"(libera: {sys_info['ram_free_mb']:.0f} MB) | CPU {sys_info['cpu_percent']}% "
        f"({sys_info['cpu_cores_logical']} thread){ram_warn}"
    )
    print(
        f"App background recuperabili: {summary['reclaimable_processes']} "
        f"(~{summary['estimated_reclaimable_vram_mb']} MB VRAM, "
        f"~{summary['estimated_reclaimable_ram_mb']:.0f} MB RAM)\n"
    )
    print(f"{'PID':>7s} | {'PROCESSO':24s} | {'VRAM MB':>7s} | {'RAM MB':>8s} | {'TAG'}")
    print("-" * 74)
    for p in data["top_processes"][:15]:
        tags = []
        if p["is_llm_target"]:
            tags.append("LLM-BOOST")
        if p["protected"]:
            tags.append("PROTECTED")
        if p["is_closable"]:
            tags.append("CLOSABLE")
        elif p["is_heavy_background"]:
            tags.append("THROTTLE")
        print(
            f"{p['pid']:7d} | {p['name'][:24]:24s} | {p['vram_mb']:7d} | "
            f"{p['ram_mb']:8.1f} | {', '.join(tags) or '-'}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Focus Mode — Ottimizzatore GPU/CPU/RAM per Sistema One")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--engine", type=str, default=None, help="Backend attivo da proteggere/potenziare (da backends/)")
    parser.add_argument("--token", type=str, default=None, help="Bearer token admin (default: $SYSROUTER_ADMIN_TOKEN)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Mostra uso live di VRAM, RAM, CPU e processi pesanti")

    p_opt = sub.add_parser("optimize", help="Ottimizza risorse per gli LLM (default: --dry-run)")
    p_opt.add_argument("--mode", choices=["throttle", "suspend", "terminate"], default=None)
    p_opt.add_argument("--apply", action="store_true", help="Applica davvero le modifiche (altrimenti è dry-run)")
    p_opt.add_argument("--no-boost", action="store_true", help="Non alzare priorità ai motori LLM")
    p_opt.add_argument("--server", type=str, default=None, help="Delega al server Sistema One (es. http://127.0.0.1:4000)")

    p_res = sub.add_parser("restore", help="Ripristina i processi sospesi/throttled (da disco o da server)")
    p_res.add_argument("--server", type=str, default=None, help="Delega al server Sistema One (altrimenti ripristina da disco)")

    args = parser.parse_args()
    cfg, active_engine = _resolve_optimizer_config(args.config, args.engine)

    if args.cmd == "status":
        opt = ResourceOptimizer(state_path=cfg.state_file)
        _print_status(opt.scan_resources(cfg), active_engine=active_engine)
        return

    if args.cmd == "optimize":
        dry_run = not args.apply
        if args.server:
            import httpx

            body: dict[str, object] = {"dry_run": dry_run, "boost_llms": not args.no_boost}
            if args.mode:
                body["mode"] = args.mode
            resp = httpx.post(
                f"{args.server.rstrip('/')}/v1/admin/optimize",
                json=body,
                headers=_auth_headers(args.token),
                timeout=15.0,
            )
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        opt = ResourceOptimizer(state_path=cfg.state_file)
        action = OptimizerAction(args.mode) if args.mode else cfg.default_action
        res = opt.optimize(cfg, action=action, dry_run=dry_run, boost_llms=not args.no_boost)
        tag = "DRY-RUN (nessuna modifica applicata)" if dry_run else f"APPLICATO ({action.value})"
        print(f"=== AI Focus Optimize [{tag}] ===")
        print(f"Processi LLM potenziati : {res['boosted_count']}")
        print(f"Processi pesanti gestiti: {res['affected_count']}")
        if res["affected"]:
            for r in res["affected"]:
                print(
                    f"  PID {r['pid']:6d} | {r['name']:24s} | VRAM={r['vram_mb']}MB "
                    f"RAM={r['ram_mb']}MB -> {r['planned_action']} ({r['status']})"
                )
        if dry_run:
            print("\nPer applicare davvero: aggiungi --apply (es. --apply --mode throttle | suspend | terminate)")
        return

    if args.cmd == "restore":
        if args.server:
            import httpx

            resp = httpx.post(
                f"{args.server.rstrip('/')}/v1/admin/optimize/restore",
                headers=_auth_headers(args.token),
                timeout=15.0,
            )
            resp.raise_for_status()
            print(json.dumps(resp.json(), indent=2, ensure_ascii=False))
            return

        opt = ResourceOptimizer(state_path=cfg.state_file)
        print(json.dumps(opt.restore(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
