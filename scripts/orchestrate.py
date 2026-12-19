#!/usr/bin/env python3
"""CLI ultra-compatto per comandare l'Orchestratore Ibrido Sistema One con consumo minimo di token.

Uso:
  python scripts/orchestrate.py plan "Analizza race condition nel proxy" [--brain auto|nemotron|kimi|both|local_only]
  python scripts/orchestrate.py show <job_id> [--full]
  python scripts/orchestrate.py edit <job_id> [--append-step "..."] [--budget 2048] [--cancel]
  python scripts/orchestrate.py proceed <job_id> [--budget 2048]
  python scripts/orchestrate.py audit <job_id>
  python scripts/orchestrate.py list [--status staged]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from urllib.parse import quote

from app.orchestrator.mcp_bridge import HttpOrchestratorTransport
from app.orchestrator.schemas import validate_job_id

_MAX_CONTEXT_FILE_BYTES = 60_000


def _job_path(raw_job_id: str, suffix: str = "") -> str:
    return f"/v1/orchestrate/jobs/{quote(validate_job_id(raw_job_id), safe='')}{suffix}"


def _load_context(inline: str, context_file: str | None) -> str:
    parts: list[str] = []
    if inline.strip():
        parts.append(inline.strip())
    if context_file:
        path = Path(context_file)
        if path.stat().st_size > _MAX_CONTEXT_FILE_BYTES:
            raise ValueError(f"context-file supera il limite di {_MAX_CONTEXT_FILE_BYTES} byte.")
        parts.append(f"# File: {context_file}\n{path.read_text(encoding='utf-8')}")
    return "\n\n".join(parts)


def _cmd_plan(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {
        "prompt": args.prompt,
        "context": _load_context(args.context, args.context_file),
        "brain": args.brain,
        "local_only": args.local_only,
        "extra_constraints": args.constraint or [],
    }
    if args.budget is not None:
        payload["thinking_budget_override"] = args.budget
    data = transport.request("POST", "/v1/orchestrate/plan", json_body=payload)
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else data["preview_markdown"])


def _cmd_show(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    params = {"include_compiled": "true" if args.full else "false"}
    data = transport.request("GET", _job_path(args.job_id), params=params)
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else data["preview_markdown"])


def _cmd_edit(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {
        "append_steps": args.append_step or [],
        "add_constraints": args.add_constraint or [],
        "cancel": args.cancel,
    }
    if args.replace_step is not None:
        payload["replace_steps"] = args.replace_step
    if args.context_notes is not None:
        payload["context_notes"] = args.context_notes
    if args.goal is not None:
        payload["goal"] = args.goal
    if args.budget is not None:
        payload["thinking_budget_override"] = args.budget
    data = transport.request("PATCH", _job_path(args.job_id), json_body=payload)
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else data["preview_markdown"])


def _cmd_proceed(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    payload: dict[str, Any] = {}
    if args.budget is not None:
        payload["thinking_budget_override"] = args.budget
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    data = transport.request("POST", _job_path(args.job_id, "/proceed"), json_body=payload)
    print(json.dumps(data, ensure_ascii=False, indent=2) if args.json else data["result_markdown"])


def _cmd_audit(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    data = transport.request("GET", _job_path(args.job_id, "/audit"))
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    print(
        f"Job `{data['job_id']}` | status=`{data['status']}` | verdict=`{data['verdict']}` | "
        f"brain=`{data['brain_selected']}` | budget=`{data['thinking_budget_tokens']}` | "
        f"cloud={data['cloud_latency_ms']:.0f}ms | local={data['local_latency_ms']:.0f}ms"
    )
    for item in data.get("findings", []):
        print(f"- [{item['severity'].upper()}] {item['code']}: {item['message']}")


def _cmd_list(transport: HttpOrchestratorTransport, args: argparse.Namespace) -> None:
    params: dict[str, Any] = {"limit": args.limit}
    if args.status:
        params["status"] = args.status
    data = transport.request("GET", "/v1/orchestrate/jobs", params=params)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return
    for j in data.get("jobs", []):
        print(
            f"{j['job_id']} | {j['status']:<9} | {j['brain']:<10} | "
            f"budget={str(j['budget']):<5} | {j['goal']}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sistema One Hybrid Orchestrator CLI")
    parser.add_argument("--url", default=os.getenv("SISTEMA_ONE_URL", "http://127.0.0.1:4000"))
    parser.add_argument("--json", action="store_true", help="Output JSON grezzo")
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="Delega ricerca cloud (Nemotron/Kimi) e prepara pacchetto Qwen4")
    p_plan.add_argument("prompt", help="Obiettivo da ricercare/pianificare")
    p_plan.add_argument("--brain", choices=["auto", "nemotron", "kimi", "both", "local_only"], default="auto")
    p_plan.add_argument("--local-only", action="store_true")
    p_plan.add_argument("--context", default="")
    p_plan.add_argument("--context-file", default=None)
    p_plan.add_argument("--budget", type=int, default=None)
    p_plan.add_argument("--constraint", action="append")

    p_show = sub.add_parser("show", help="Mostra un job staged o completato")
    p_show.add_argument("job_id")
    p_show.add_argument("--full", action="store_true", help="Includi payload XML compilato per Qwen4")

    p_edit = sub.add_parser("edit", help="Modifica o annulla un job staged prima di procedere")
    p_edit.add_argument("job_id")
    p_edit.add_argument("--goal", default=None)
    p_edit.add_argument("--append-step", action="append")
    p_edit.add_argument("--replace-step", action="append")
    p_edit.add_argument("--add-constraint", action="append")
    p_edit.add_argument("--context-notes", default=None)
    p_edit.add_argument("--budget", type=int, default=None)
    p_edit.add_argument("--cancel", action="store_true")

    p_proc = sub.add_parser("proceed", help="Inietta il pacchetto approvato nel modello locale uncensored")
    p_proc.add_argument("job_id")
    p_proc.add_argument("--budget", type=int, default=None)
    p_proc.add_argument("--max-tokens", type=int, default=None)
    p_proc.add_argument("--temperature", type=float, default=None)

    p_aud = sub.add_parser("audit", help="Report compatto di audit e anomalie")
    p_aud.add_argument("job_id")

    p_ls = sub.add_parser("list", help="Elenca gli ultimi job")
    p_ls.add_argument("--limit", type=int, default=10)
    p_ls.add_argument("--status", choices=["staged", "running", "completed", "failed", "cancelled"], default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    transport = HttpOrchestratorTransport(base_url=args.url)
    handlers = {
        "plan": _cmd_plan,
        "show": _cmd_show,
        "edit": _cmd_edit,
        "proceed": _cmd_proceed,
        "audit": _cmd_audit,
        "list": _cmd_list,
    }
    try:
        handlers[args.command](transport, args)
        return 0
    except Exception as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
