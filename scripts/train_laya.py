#!/usr/bin/env python3
"""
Addestra / ri-addestra il modello decisionale Laya su CPU (Ryzen AI 9, 0 MB VRAM)
combinando i seed di bootstrap IT/EN con i turni reali etichettati retroattivamente
in sysrouter_telemetry.db.

Uso:
  python3 scripts/train_laya.py                       # bootstrap + eventuali log reali
  python3 scripts/train_laya.py --reload-url http://127.0.0.1:4000/v1/admin/reload
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.router.system1 import LAYA_MULTI_QUESTIONS


def load_seed_examples(seeds_path: Path) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    if not seeds_path.exists():
        return examples
    for line in seeds_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        examples.append(json.loads(line))
    return examples


def load_telemetry_examples(db_path: Path, limit: int = 1000) -> list[dict[str, Any]]:
    if not db_path.exists():
        return []
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT probe_snippet, executed_tier, complexity, tool_profile, pruning_level,
               next_turn_had_error, next_turn_repeated_error, prompt_tokens_est
        FROM routing_events
        WHERE next_turn_repeated_error IS NOT NULL AND probe_snippet IS NOT NULL
        ORDER BY ts DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()

    examples: list[dict[str, Any]] = []
    for r in rows:
        # Labeling retroattivo oggettivo:
        # - Se worker_fast ha ripetuto l'errore -> serviva routing_deep = "yes"
        # - Se worker_fast ha chiuso pulito senza errori -> routing_deep = "no"
        repeated = int(r["next_turn_repeated_error"]) == 1
        had_err = int(r["next_turn_had_error"] or 0) == 1
        executed_worker = r["executed_tier"] == "worker_fast"

        routing_deep = "yes" if (executed_worker and repeated) else ("no" if (executed_worker and not had_err) else None)
        if routing_deep is None:
            continue

        labels: dict[str, str] = {"routing_deep": routing_deep}
        if r["tool_profile"] == "none" and not had_err:
            labels["needs_tools"] = "no"
        elif r["tool_profile"] in ("core", "full"):
            labels["needs_tools"] = "yes"

        if int(r["prompt_tokens_est"] or 0) >= 12000 and not had_err:
            labels["needs_heavy_pruning"] = "yes"
        elif int(r["prompt_tokens_est"] or 0) < 4000:
            labels["needs_heavy_pruning"] = "no"

        if r["complexity"] == "trivial" and not had_err:
            labels["is_trivial"] = "yes"
        elif repeated or routing_deep == "yes":
            labels["is_trivial"] = "no"

        examples.append({"state": r["probe_snippet"], "labels": labels})
    return examples


def train_laya_cpu(
    examples: list[dict[str, Any]],
    base_model: str,
    variant: str,
    output_dir: Path,
    cpu_threads: int,
) -> bool:
    try:
        import laya  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Pacchetto `laya` non installato nell'ambiente corrente.\n"
            "Installalo con: pip install -e '.[laya]' (oppure pip install -U laya)\n"
            f"Dataset pronto: {len(examples)} esempi combinati (bootstrap + telemetria).",
            file=sys.stderr,
        )
        return False

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Avvio training Laya su CPU ({cpu_threads} thread) con {len(examples)} esempi...")

    try:
        agent = laya.Agent(model=base_model, variant=variant, device="cpu", threads=cpu_threads)
    except TypeError:
        agent = laya.Agent(model=base_model)

    # Alimenta gli esempi confermati per ciascuna delle 4 teste tipizzate
    q_by_id = {q["id"]: q for q in LAYA_MULTI_QUESTIONS}
    confirmed_pairs: list[dict[str, Any]] = []
    for ex in examples:
        state = ex["state"]
        for qid, ans in ex.get("labels", {}).items():
            if qid in q_by_id:
                confirmed_pairs.append(
                    {
                        "state": state,
                        "question": q_by_id[qid]["question"],
                        "type": q_by_id[qid]["type"],
                        "answer": ans,
                    }
                )

    if hasattr(agent, "fit"):
        agent.fit(confirmed_pairs)
    elif hasattr(agent, "learn"):
        agent.learn(confirmed_pairs)
    else:
        raise RuntimeError("L'istanza `laya.Agent` installata non espone `.fit()` né `.learn()`.")

    if hasattr(agent, "save"):
        agent.save(str(output_dir))

    elapsed = time.perf_counter() - t0
    print(
        f"Training completato in {elapsed:.1f}s ({len(confirmed_pairs)} coppie stato-domanda) -> {output_dir}"
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Addestra Laya su CPU per Sistema One")
    parser.add_argument("--seeds", type=Path, default=Path("seeds/laya_bootstrap_it_en.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("sysrouter_telemetry.db"))
    parser.add_argument("--base-model", type=str, default="convaiinnovations/laya")
    parser.add_argument("--variant", type=str, default="multilingual")
    parser.add_argument("--out", type=Path, default=Path("models/laya_router"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--export-merged", type=Path, default=None, help="Salva il dataset unito in JSONL")
    parser.add_argument("--reload-url", type=str, default=None, help="Chiama POST /v1/admin/reload al termine")
    parser.add_argument("--token", type=str, default=None, help="Bearer token admin (default: $SYSROUTER_ADMIN_TOKEN)")
    args = parser.parse_args()

    seeds = load_seed_examples(args.seeds)
    real = load_telemetry_examples(args.db)
    merged = [*seeds, *real]
    print(f"Esempi caricati: {len(seeds)} bootstrap IT/EN + {len(real)} telemetria reale = {len(merged)} totali.")

    if args.export_merged:
        args.export_merged.parent.mkdir(parents=True, exist_ok=True)
        with args.export_merged.open("w", encoding="utf-8") as f:
            for item in merged:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Dataset unito salvato in {args.export_merged}")

    ok = train_laya_cpu(merged, args.base_model, args.variant, args.out, args.threads)
    if ok and args.reload_url:
        import httpx

        from app.security import resolve_admin_token

        token = (args.token or resolve_admin_token()).strip()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        resp = httpx.post(args.reload_url, headers=headers, timeout=15.0)
        print(f"Hot-reload {args.reload_url} -> HTTP {resp.status_code}: {resp.text}")


if __name__ == "__main__":
    main()
