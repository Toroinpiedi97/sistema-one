#!/usr/bin/env python3
"""Analizza sysrouter_telemetry.db per calibrare architect_prob_threshold ed esportare dataset per Laya."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def analyze(db_path: Path, export_jsonl: Path | None = None) -> None:
    if not db_path.exists():
        print(f"Database non trovato: {db_path}")
        return

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    total = conn.execute("SELECT COUNT(*) FROM routing_events").fetchone()[0]
    labeled = conn.execute(
        "SELECT COUNT(*) FROM routing_events WHERE next_turn_repeated_error IS NOT NULL"
    ).fetchone()[0]
    print(f"=== Sistema One — Report Calibrazione ({db_path}) ===")
    print(f"Eventi totali: {total} | Eventi etichettati (t+1): {labeled}\n")

    print("--- Sommario per Tier e Modalità ---")
    for r in conn.execute(
        """
        SELECT executed_tier, mode, COUNT(*) AS n,
               ROUND(AVG(router_latency_ms), 1) AS avg_router_ms,
               ROUND(AVG(ttft_ms), 1) AS avg_ttft_ms,
               ROUND(AVG(next_turn_repeated_error), 3) AS repeat_err_rate
        FROM routing_events
        GROUP BY executed_tier, mode
        """
    ):
        print(
            f"  {r['executed_tier']:14s} | {r['mode']:19s} | n={r['n']:4d} "
            f"| router={r['avg_router_ms']}ms | ttft={r['avg_ttft_ms']}ms "
            f"| repeat_err={r['repeat_err_rate']}"
        )

    print("\n--- Tasso di errore ripetuto per fascia di P(architect) ---")
    buckets = conn.execute(
        """
        SELECT
            CASE
                WHEN p_architect < 0.2 THEN '0.0-0.2'
                WHEN p_architect < 0.4 THEN '0.2-0.4'
                WHEN p_architect < 0.5 THEN '0.4-0.5'
                WHEN p_architect < 0.6 THEN '0.5-0.6'
                WHEN p_architect < 0.7 THEN '0.6-0.7'
                WHEN p_architect < 0.8 THEN '0.7-0.8'
                ELSE '0.8-1.0'
            END AS bucket,
            COUNT(*) AS n,
            ROUND(AVG(next_turn_had_error), 3) AS err_rate,
            ROUND(AVG(next_turn_repeated_error), 3) AS repeat_err_rate
        FROM routing_events
        WHERE p_architect IS NOT NULL AND next_turn_repeated_error IS NOT NULL
        GROUP BY bucket
        ORDER BY bucket ASC
        """
    ).fetchall()

    recommended: str | None = None
    if not buckets:
        print("  (Nessun dato System 1 etichettato ancora. Usa shadow_mode: true per 50-100 turni.)")
    else:
        for b in buckets:
            print(
                f"  P(B) in [{b['bucket']}] | n={b['n']:4d} "
                f"| next_err={b['err_rate']:.3f} | repeat_err={b['repeat_err_rate']:.3f}"
            )
            if recommended is None and b["n"] >= 5 and b["repeat_err_rate"] >= 0.25:
                recommended = b["bucket"].split("-")[0]

    if recommended:
        print(f"\n>>> Soglia consigliata per `architect_prob_threshold`: ~{recommended}")

    if export_jsonl:
        rows = conn.execute(
            """
            SELECT request_id, p_architect, next_turn_had_error, next_turn_repeated_error, probe_snippet
            FROM routing_events
            WHERE next_turn_repeated_error IS NOT NULL AND probe_snippet IS NOT NULL
            ORDER BY ts ASC
            """
        ).fetchall()
        export_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with export_jsonl.open("w", encoding="utf-8") as f:
            for r in rows:
                record = {
                    "request_id": r["request_id"],
                    "state": r["probe_snippet"],
                    "label": "architect_moe" if r["next_turn_repeated_error"] == 1 else "worker_fast",
                    "p_architect_prev": r["p_architect"],
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"\nEsportati {len(rows)} esempi etichettati in {export_jsonl} (pronti per training Laya).")

    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrazione e export training per Sistema One")
    parser.add_argument("--db", type=Path, default=Path("sysrouter_telemetry.db"))
    parser.add_argument("--export-laya", type=Path, default=None, help="Esporta JSONL etichettato per Laya")
    args = parser.parse_args()
    analyze(args.db, args.export_laya)


if __name__ == "__main__":
    main()
