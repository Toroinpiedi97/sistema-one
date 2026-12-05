#!/usr/bin/env python3
"""
Analisi telemetria, Temperature Scaling offline (su logit grezzi o probabilità),
valutazione Hold-Out reale (Laya vs Baseline Regole Fase 1) e Gate Go/No-Go.

Uso:
  python3 scripts/calibrate.py --db sysrouter_telemetry.db
  python3 scripts/calibrate.py --db sysrouter_telemetry.db --fit-temperature --eval-holdout
  python3 scripts/calibrate.py --eval-jsonl data/holdout_gold.jsonl --model models/laya_router
  python3 scripts/calibrate.py --db sysrouter_telemetry.db --export-laya data/laya_dataset.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import BackendKind, RouterConfig, RoutingMode, TierConfig
from app.router.system1 import LAYA_EFFORT_QUESTIONS, LAYA_ERROR_SEVERITY_QUESTIONS, apply_safe_bump
from app.router.unified_rules import evaluate_unified_rules, extract_probe_context, strip_routing_directives
from app.schemas import ChatCompletionRequest, ComplexityClass, TierName

_BUDGET_COST_EST = {"trivial": 0, "standard": 1024, "deep": 2048}


def _softmax_logits(logits: dict[str, float], temperature: float) -> dict[str, float]:
    inv_t = 1.0 / max(1e-4, temperature)
    max_z = max(float(v) * inv_t for v in logits.values())
    exps = {k: math.exp((float(v) * inv_t) - max_z) for k, v in logits.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


def _scale_distribution(
    dist: dict[str, float],
    temperature: float,
    *,
    is_logits: bool = False,
) -> dict[str, float]:
    if is_logits:
        return _softmax_logits(dist, temperature)
    inv_t = 1.0 / max(1e-4, temperature)
    scaled = {k: math.pow(max(1e-9, min(1.0, float(v))), inv_t) for k, v in dist.items()}
    total = sum(scaled.values()) or 1.0
    return {k: v / total for k, v in scaled.items()}


def _mean_nll(samples: list[tuple[dict[str, float], str]], temperature: float, *, is_logits: bool = False) -> float:
    if not samples:
        return 0.0
    loss = 0.0
    for dist, label in samples:
        scaled = _scale_distribution(dist, temperature, is_logits=is_logits)
        loss -= math.log(max(1e-9, scaled.get(label, 1e-9)))
    return loss / len(samples)


def _compute_ece(
    samples: list[tuple[dict[str, float], str]],
    temperature: float,
    *,
    is_logits: bool = False,
    bins: int = 10,
) -> float:
    if not samples:
        return 0.0
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for dist, label in samples:
        scaled = _scale_distribution(dist, temperature, is_logits=is_logits)
        pred, conf = max(scaled.items(), key=lambda kv: kv[1])
        idx = min(bins - 1, int(conf * bins))
        buckets[idx].append((conf, 1.0 if pred == label else 0.0))
    n = len(samples)
    ece = sum((len(b) / n) * abs((sum(c for c, _ in b) / len(b)) - (sum(a for _, a in b) / len(b))) for b in buckets if b)
    return round(ece, 4)


def fit_temperature_scalar(
    samples: list[tuple[dict[str, float], str]],
    t_min: float = 0.25,
    t_max: float = 6.0,
    *,
    is_logits: bool = False,
) -> dict[str, float]:
    """Ottimizza T* (Temperature Scaling) minimizzando NLL su logit o probabilità (stdlib)."""
    if not samples:
        return {"t_opt": 1.0, "nll_before": 0.0, "nll_after": 0.0, "ece_before": 0.0, "ece_after": 0.0, "n": 0}

    nll_before = _mean_nll(samples, 1.0, is_logits=is_logits)
    ece_before = _compute_ece(samples, 1.0, is_logits=is_logits)
    steps = 60
    best_t, best_loss = 1.0, nll_before
    for i in range(steps + 1):
        cand = t_min + (t_max - t_min) * (i / steps)
        loss = _mean_nll(samples, cand, is_logits=is_logits)
        if loss < best_loss:
            best_loss, best_t = loss, cand

    span = (t_max - t_min) / steps
    lo, hi = max(t_min, best_t - span), min(t_max, best_t + span)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(25):
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
        if _mean_nll(samples, c, is_logits=is_logits) < _mean_nll(samples, d, is_logits=is_logits):
            hi = d
        else:
            lo = c

    t_opt = round((lo + hi) / 2.0, 4)
    return {
        "t_opt": t_opt,
        "nll_before": round(nll_before, 4),
        "nll_after": round(_mean_nll(samples, t_opt, is_logits=is_logits), 4),
        "ece_before": ece_before,
        "ece_after": _compute_ece(samples, t_opt, is_logits=is_logits),
        "n": len(samples),
    }


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    ordered = sorted(vals)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def _extract_score_sample(scores_json: str, head: str) -> tuple[dict[str, float], bool] | None:
    try:
        parsed = json.loads(scores_json)
    except Exception:
        return None
    if not isinstance(parsed, dict) or parsed.get("head") != head:
        return None
    raw_logits = parsed.get("raw_logits")
    if isinstance(raw_logits, dict) and raw_logits:
        return raw_logits, True
    raw_p = parsed.get("raw_probabilities") or parsed.get("probabilities")
    if isinstance(raw_p, dict) and raw_p:
        return raw_p, False
    return None


def _build_gate_report(
    *,
    laya_n: int,
    fallback_n: int,
    shadow_total: int,
    shadow_agree: int,
    overrouted_n: int,
    eval_n: int,
    laya_correct: int,
    rules_correct: int,
    laya_budget_sum: int,
    rules_budget_sum: int,
    repeat_err_rate: float | None,
    latencies: list[float],
    temp_effort: dict[str, float],
    temp_err: dict[str, float],
    min_samples: int,
    min_accuracy_gain: float,
    max_p95_latency_ms: float,
) -> dict[str, Any]:
    laya_acc = round(laya_correct / eval_n, 4) if eval_n > 0 else None
    rules_acc = round(rules_correct / eval_n, 4) if eval_n > 0 else None
    acc_gain = round(laya_acc - rules_acc, 4) if (laya_acc is not None and rules_acc is not None) else None
    est_tokens_saved = round((rules_budget_sum - laya_budget_sum) / eval_n, 1) if eval_n > 0 else None
    p50_ms, p95_ms = _percentile(latencies, 50), _percentile(latencies, 95)

    go_checks = {
        "enough_eval_samples": eval_n >= min_samples,
        "beats_rules_margin": acc_gain is not None and acc_gain >= min_accuracy_gain,
        "latency_within_budget": p95_ms is not None and p95_ms <= max_p95_latency_ms,
        "zero_fallback_failures": fallback_n == 0 and laya_n > 0,
    }
    return {
        "available": True,
        "laya_calls": laya_n,
        "fallback_calls": fallback_n,
        "shadow_turns": shadow_total,
        "shadow_agreement_rate": round(shadow_agree / shadow_total, 4) if shadow_total > 0 else None,
        "likely_overrouted_turns": overrouted_n,
        "repeat_error_rate": repeat_err_rate,
        "eval_gold_samples": eval_n,
        "laya_accuracy": laya_acc,
        "rules_accuracy": rules_acc,
        "accuracy_gain": acc_gain,
        "est_thinking_tokens_saved_per_turn": est_tokens_saved,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "temperature_scaling_effort": temp_effort,
        "temperature_scaling_error_severity": temp_err,
        "gate_checks": go_checks,
        "verdict": "GO" if all(go_checks.values()) else "NO-GO",
    }


def evaluate_laya_vs_rules(
    conn: sqlite3.Connection,
    *,
    min_samples: int = 300,
    min_accuracy_gain: float = 0.05,
    max_p95_latency_ms: float = 500.0,
) -> dict[str, Any]:
    """Valutazione online da DB SQLite (turni shadow/active + Gold Label)."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(routing_events);").fetchall()}
    if not {"system1_backend", "system1_scores_json", "baseline_effort", "gold_label"} <= cols:
        return {"available": False, "reason": "Schema DB legacy privo di colonne v2."}

    rows = conn.execute(
        """
        SELECT complexity, baseline_effort, shadow_effort, gold_label, shadow_active,
               system1_backend, system1_latency_ms, system1_scores_json,
               likely_overrouted, next_turn_repeated_error
        FROM routing_events
        ORDER BY ts ASC
        """
    ).fetchall()

    effort_logits: list[tuple[dict[str, float], str]] = []
    effort_probs: list[tuple[dict[str, float], str]] = []
    err_logits: list[tuple[dict[str, float], str]] = []
    err_probs: list[tuple[dict[str, float], str]] = []
    laya_correct = rules_correct = eval_n = shadow_total = shadow_agree = overrouted_n = fallback_n = laya_n = 0
    laya_budget_sum = rules_budget_sum = 0
    latencies: list[float] = []
    rep_vals: list[int] = []

    for r in rows:
        backend = r["system1_backend"]
        laya_n += int(backend == "laya")
        fallback_n += int(backend == "regex_fallback")
        if r["system1_latency_ms"] is not None and backend == "laya":
            latencies.append(float(r["system1_latency_ms"]))
        overrouted_n += int(int(r["likely_overrouted"] or 0) == 1)
        if r["next_turn_repeated_error"] is not None:
            rep_flag = int(r["next_turn_repeated_error"])
            rep_vals.append(rep_flag)
            if r["system1_scores_json"] and backend == "laya":
                ext_err = _extract_score_sample(r["system1_scores_json"], "error_severity")
                if ext_err is not None:
                    (err_logits if ext_err[1] else err_probs).append((ext_err[0], "true" if rep_flag == 1 else "false"))
        if int(r["shadow_active"] or 0) == 1 and r["shadow_effort"] and r["baseline_effort"]:
            shadow_total += 1
            shadow_agree += int(r["shadow_effort"] == r["baseline_effort"])

        gold = r["gold_label"]
        if gold not in ("trivial", "standard", "deep"):
            continue
        laya_pred = r["shadow_effort"] or (r["complexity"] if backend == "laya" else None)
        rule_pred = r["baseline_effort"]
        if laya_pred and rule_pred:
            eval_n += 1
            laya_correct += int(laya_pred == gold)
            rules_correct += int(rule_pred == gold)
            laya_budget_sum += _BUDGET_COST_EST.get(str(laya_pred), 1024)
            rules_budget_sum += _BUDGET_COST_EST.get(str(rule_pred), 1024)
        if r["system1_scores_json"] and backend == "laya":
            ext = _extract_score_sample(r["system1_scores_json"], "effort_level")
            if ext is not None:
                (effort_logits if ext[1] else effort_probs).append((ext[0], str(gold)))

    temp_effort = (
        fit_temperature_scalar(effort_logits, is_logits=True)
        if effort_logits
        else fit_temperature_scalar(effort_probs, is_logits=False)
    )
    temp_err = (
        fit_temperature_scalar(err_logits, is_logits=True)
        if err_logits
        else fit_temperature_scalar(err_probs, is_logits=False)
    )
    rep_rate = round(sum(rep_vals) / len(rep_vals), 4) if rep_vals else None
    return _build_gate_report(
        laya_n=laya_n,
        fallback_n=fallback_n,
        shadow_total=shadow_total,
        shadow_agree=shadow_agree,
        overrouted_n=overrouted_n,
        eval_n=eval_n,
        laya_correct=laya_correct,
        rules_correct=rules_correct,
        laya_budget_sum=laya_budget_sum,
        rules_budget_sum=rules_budget_sum,
        repeat_err_rate=rep_rate,
        latencies=latencies,
        temp_effort=temp_effort,
        temp_err=temp_err,
        min_samples=min_samples,
        min_accuracy_gain=min_accuracy_gain,
        max_p95_latency_ms=max_p95_latency_ms,
    )


def _dummy_unified_cfg() -> RouterConfig:
    return RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        tiers={TierName.WORKER_FAST: TierConfig(backend=BackendKind.LLAMA_CPP, base_url="http://127.0.0.1:8081/v1", model="local")},
    )


def _rule_effort_for_probe(state: str, cfg: RouterConfig) -> str:
    clean = strip_routing_directives(state)
    lines = [ln for ln in clean.splitlines() if not ln.startswith("[turn=")]
    text = "\n".join(lines).replace("[human_user] ", "").strip()
    req = ChatCompletionRequest(messages=[{"role": "user", "content": text}])
    ctx = extract_probe_context(req, None, prompt_tokens_est=max(16, len(text) // 4))
    return evaluate_unified_rules(req, None, ctx, cfg).complexity.value


def evaluate_holdout_offline(
    holdout_rows: list[dict[str, Any]],
    agent: Any,
    *,
    abstain_margin: float = 0.12,
    min_samples: int = 300,
    min_accuracy_gain: float = 0.05,
    max_p95_latency_ms: float = 500.0,
) -> dict[str, Any]:
    """
    Valutazione offline reale su hold-out JSONL / Gold override del DB:
    confronta sullo stesso set di probe sia la Baseline Regole Fase 1 sia Laya (con latenza CPU reale).
    """
    cfg = _dummy_unified_cfg()
    effort_samples: list[tuple[dict[str, float], str]] = []
    err_samples: list[tuple[dict[str, float], str]] = []
    laya_correct = rules_correct = eval_n = laya_budget_sum = rules_budget_sum = 0
    latencies: list[float] = []

    for row in holdout_rows:
        state = strip_routing_directives(str(row.get("state") or "")).strip()
        labels = row.get("labels") or {}
        if not state or not isinstance(labels, dict):
            continue
        if "effort_level" in labels and str(labels["effort_level"]).lower() in ("trivial", "standard", "deep"):
            gold = str(labels["effort_level"]).lower()
            t0 = time.perf_counter()
            res = agent.predict(state=state, questions=LAYA_EFFORT_QUESTIONS)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            probs = res["answers"]["effort_level"]["probabilities"]
            winner = max(probs.items(), key=lambda kv: kv[1])[0]
            final_eff, _ = apply_safe_bump(ComplexityClass(winner), probs, abstain_margin)
            rule_eff = _rule_effort_for_probe(state, cfg)
            eval_n += 1
            laya_correct += int(final_eff.value == gold)
            rules_correct += int(rule_eff == gold)
            laya_budget_sum += _BUDGET_COST_EST[final_eff.value]
            rules_budget_sum += _BUDGET_COST_EST[rule_eff]
            effort_samples.append((probs, gold))
        elif "error_severity" in labels:
            raw_err = labels["error_severity"]
            is_true = raw_err if isinstance(raw_err, bool) else str(raw_err).strip().lower() in ("true", "yes", "1")
            gold_b = "true" if is_true else "false"
            res = agent.predict(state=state, questions=LAYA_ERROR_SEVERITY_QUESTIONS)
            p_true = float(res["answers"]["error_severity"]["noul"])
            err_samples.append(({"false": 1.0 - p_true, "true": p_true}, gold_b))

    return _build_gate_report(
        laya_n=len(latencies),
        fallback_n=0,
        shadow_total=0,
        shadow_agree=0,
        overrouted_n=0,
        eval_n=eval_n,
        laya_correct=laya_correct,
        rules_correct=rules_correct,
        laya_budget_sum=laya_budget_sum,
        rules_budget_sum=rules_budget_sum,
        repeat_err_rate=None,
        latencies=latencies,
        temp_effort=fit_temperature_scalar(effort_samples),
        temp_err=fit_temperature_scalar(err_samples),
        min_samples=min_samples,
        min_accuracy_gain=min_accuracy_gain,
        max_p95_latency_ms=max_p95_latency_ms,
    )


def _export_dataset(conn: sqlite3.Connection, export_jsonl: Path) -> None:
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(routing_events);").fetchall()}
    has_gold = "is_manual_override" in cols and "gold_label" in cols
    select_gold = "is_manual_override, gold_label" if has_gold else "0 AS is_manual_override, NULL AS gold_label"
    where_clause = (
        "probe_snippet IS NOT NULL AND (next_turn_repeated_error IS NOT NULL OR is_manual_override = 1)"
        if has_gold
        else "probe_snippet IS NOT NULL AND next_turn_repeated_error IS NOT NULL"
    )
    rows = conn.execute(
        f"""
        SELECT request_id, complexity, next_turn_repeated_error, probe_snippet, {select_gold}
        FROM routing_events
        WHERE {where_clause}
        ORDER BY ts ASC
        """
    ).fetchall()
    export_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with export_jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            label = r["gold_label"] or ("deep" if r["next_turn_repeated_error"] == 1 else r["complexity"])
            record = {
                "request_id": r["request_id"],
                "state": strip_routing_directives(str(r["probe_snippet"])),
                "labels": {"effort_level": label},
                "is_manual_override": bool(r["is_manual_override"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"\nEsportati {len(rows)} esempi in {export_jsonl}.")


def _print_v2_report(v2_report: dict[str, Any]) -> None:
    print("\n--- Valutazione Laya v2 vs Baseline Regole Fase 1 ---")
    print(
        f"  Chiamate Laya={v2_report['laya_calls']} | Fallback={v2_report['fallback_calls']} "
        f"| Shadow agreement={v2_report['shadow_agreement_rate']} "
        f"| Overrouted={v2_report['likely_overrouted_turns']}"
    )
    print(
        f"  Eval Gold n={v2_report['eval_gold_samples']} | Laya acc={v2_report['laya_accuracy']} "
        f"| Regole acc={v2_report['rules_accuracy']} | Gain={v2_report['accuracy_gain']} "
        f"| Est. thinking tok risparmiati/turno={v2_report['est_thinking_tokens_saved_per_turn']}"
    )
    print(f"  Latenza CPU Laya: p50={v2_report['latency_p50_ms']}ms | p95={v2_report['latency_p95_ms']}ms")
    ts = v2_report["temperature_scaling_effort"]
    print(f"  Temperature Scaling effort (n={ts['n']}): T*={ts['t_opt']} | NLL {ts['nll_before']} -> {ts['nll_after']} | ECE {ts['ece_before']} -> {ts['ece_after']}")
    print(f"  >>> VERDETTO GATE FASE 3: {v2_report['verdict']} ({v2_report['gate_checks']})")


def analyze(
    db_path: Path,
    export_jsonl: Path | None = None,
    *,
    fit_temp: bool = False,
    eval_holdout: bool = False,
) -> dict[str, Any] | None:
    if not db_path.exists():
        print(f"Database non trovato: {db_path}")
        return None

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    total = conn.execute("SELECT COUNT(*) FROM routing_events").fetchone()[0]
    labeled = conn.execute("SELECT COUNT(*) FROM routing_events WHERE next_turn_repeated_error IS NOT NULL").fetchone()[0]
    print(f"=== Sistema One — Report Calibrazione ({db_path}) ===")
    print(f"Eventi totali: {total} | Eventi etichettati (t+1): {labeled}\n")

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
            f"| router={r['avg_router_ms']}ms | ttft={r['avg_ttft_ms']}ms | repeat_err={r['repeat_err_rate']}"
        )

    v2_report = evaluate_laya_vs_rules(conn)
    if v2_report.get("available") and (fit_temp or eval_holdout or v2_report["laya_calls"] > 0):
        _print_v2_report(v2_report)
    if export_jsonl:
        _export_dataset(conn, export_jsonl)
    conn.close()
    return v2_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrazione, Temperature Scaling e Gate Go/No-Go per Sistema One")
    parser.add_argument("--db", type=Path, default=Path("sysrouter_telemetry.db"))
    parser.add_argument("--export-laya", type=Path, default=None, help="Esporta JSONL etichettato per Laya")
    parser.add_argument("--eval-jsonl", type=Path, default=None, help="Valuta offline Laya vs Regole su un hold-out JSONL")
    parser.add_argument("--model", default="models/laya_router", help="Checkpoint locale o HF repo per --eval-jsonl")
    parser.add_argument("--subfolder", default="multilingual")
    parser.add_argument("--fit-temperature", action="store_true", help="Stampa ottimizzazione Temperature Scaling")
    parser.add_argument("--eval-holdout", action="store_true", help="Stampa valutazione Laya vs Baseline Regole + Gate")
    args = parser.parse_args()

    if args.eval_jsonl:
        os.environ.setdefault("USE_TF", "0")
        import laya  # type: ignore[import-not-found]

        rows = [json.loads(ln) for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        model_path = Path(args.model)
        agent = (
            laya.load(str(model_path), device="cpu", vegaml=False)
            if (model_path.exists() and (model_path / "rl_agent_config.json").exists())
            else laya.load(args.model, subfolder=args.subfolder, device="cpu", vegaml=False)
        )
        rep = evaluate_holdout_offline(rows, agent)
        _print_v2_report(rep)
        return

    analyze(args.db, args.export_laya, fit_temp=args.fit_temperature, eval_holdout=args.eval_holdout)


if __name__ == "__main__":
    main()
