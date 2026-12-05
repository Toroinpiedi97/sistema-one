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

from app.config import ConfigManager, OptimizerAction
from app.security import resolve_admin_token
from app.system.optimizer import ResourceOptimizer


def _auth_headers(explicit_token: str | None) -> dict[str, str]:
    token = (explicit_token or resolve_admin_token()).strip()
    if not token:
        return {}
    return {"Authorization": f"Bearer {token}"}


def _print_status(data: dict) -> None:
    gpu = data["gpu"]
    sys_info = data["system"]
    summary = data["summary"]
    print(f"=== Sistema One — AI Focus Monitor ({data['platform']}) ===")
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
    cfg = ConfigManager(args.config).current.optimizer

    if args.cmd == "status":
        opt = ResourceOptimizer(state_path=cfg.state_file)
        _print_status(opt.scan_resources(cfg))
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
