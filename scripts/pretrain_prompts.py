#!/usr/bin/env python3
"""
Pre-addestramento automatico di Laya da prompt già preparati (JSONL / JSON).

Converte prompt grezzi (umani, errori tool o conversazioni OpenAI) nello stesso identico
formato probe usato in produzione (`extract_probe_context` + `System1Classifier.build_probe`),
evitando train/serving skew e target leakage (`@trivial/@std/@deep` sempre strippati).

Formati accettati in input (anche misti nello stesso file `.jsonl` o `.json`):
  1. Prompt semplice:
     {"prompt": "Spiegami yield in Python", "label": "trivial"}
     (alias: "effort" / "effort_level" / "complexity"; opzionali: turn, ctx_pct, tools, err_streak, last_effort, history)
  2. Errore tool:
     {"tool_output": "Deadlock detected on SQLite WAL", "error_severity": true, "err_streak": 2}
     (alias: "severe"; opzionale: "prompt" precedente)
  3. Conversazione OpenAI:
     {"messages": [{"role": "user", "content": "..."}], "label": "deep"}
  4. Record Laya già formattato:
     {"state": "[turn=...]\\n[human_user] ...", "labels": {"effort_level": "standard"}}

Esempi d'uso:
  # Anteprima + confronto con la baseline Regole Fase 1 (senza torch/laya)
  python3 scripts/pretrain_prompts.py --input data/miei_prompt.jsonl --dry-run

  # Converte, esporta train + holdout disgiunto e addestra + calibra Laya su CPU
  python3 scripts/pretrain_prompts.py \
      --input data/miei_prompt.jsonl \
      --out data/prepared_gold.jsonl \
      --holdout-out data/prepared_holdout.jsonl \
      --holdout-frac 0.2 \
      --train
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.config import BackendKind, RouterConfig, RoutingMode, TierConfig
from app.router.system1 import System1Classifier
from app.router.unified_rules import (
    evaluate_unified_rules,
    extract_probe_context,
    strip_routing_directives,
)
from app.schemas import (
    ChatCompletionRequest,
    TierName,
    estimate_conversation_tokens,
    estimate_tools_tokens,
)
from app.state.session_store import TurnObservation
from scripts.train_laya import (
    load_seed_examples,
    load_telemetry_examples,
    train_laya_cpu,
)

_VALID_EFFORTS = frozenset({"trivial", "standard", "deep"})
_EFFORT_ALIASES: dict[str, str] = {
    "trivial": "trivial",
    "fast": "trivial",
    "low": "standard",
    "std": "standard",
    "standard": "standard",
    "deep": "deep",
    "architect": "deep",
    "high": "deep",
}
_PROBE_BUILDER = System1Classifier(cast(Any, None))


def _parse_bool(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)) and val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "yes", "1", "severe", "structural"):
            return True
        if low in ("false", "no", "0", "local", "minor"):
            return False
    return None


def _extract_labels(raw: dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(raw.get("labels"), dict):
        labels = raw["labels"]
        if "effort_level" in labels:
            norm = _EFFORT_ALIASES.get(str(labels["effort_level"]).strip().lower())
            if norm in _VALID_EFFORTS:
                return {"effort_level": norm}
        if "error_severity" in labels:
            parsed = _parse_bool(labels["error_severity"])
            if parsed is not None:
                return {"error_severity": parsed}

    for key in ("error_severity", "severe"):
        if key in raw and raw[key] is not None:
            parsed = _parse_bool(raw[key])
            if parsed is not None:
                return {"error_severity": parsed}

    for key in ("effort_level", "effort", "complexity", "label"):
        if key in raw and raw[key] is not None:
            val = raw[key]
            if "tool_output" in raw and key == "label":
                parsed = _parse_bool(val)
                if parsed is not None:
                    return {"error_severity": parsed}
            norm = _EFFORT_ALIASES.get(str(val).strip().lower())
            if norm in _VALID_EFFORTS:
                return {"effort_level": norm}
    return None


def _build_messages(raw: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(raw.get("messages"), list) and raw["messages"]:
        return [m for m in raw["messages"] if isinstance(m, dict) and "role" in m]

    messages: list[dict[str, Any]] = []
    history = raw.get("history")
    if isinstance(history, list):
        for item in history:
            if isinstance(item, dict) and "role" in item:
                messages.append(item)

    prompt = raw.get("prompt")
    tool_output = raw.get("tool_output")
    if isinstance(prompt, str) and prompt.strip():
        messages.append({"role": "user", "content": prompt.strip()})
    if isinstance(tool_output, str) and tool_output.strip():
        messages.append({"role": "tool", "content": tool_output.strip()})
    return messages


def convert_prompt_record(raw: dict[str, Any], *, ctx_limit: int = 32768) -> dict[str, Any] | None:
    """Converte un record grezzo in `{"state": ..., "labels": ..., "is_gold": True}` senza skew."""
    labels = _extract_labels(raw)
    if labels is None:
        return None

    if isinstance(raw.get("state"), str) and raw["state"].strip():
        clean_state = strip_routing_directives(raw["state"]).strip()
        if not clean_state:
            return None
        return {"state": clean_state, "labels": labels, "is_gold": True}

    messages = _build_messages(raw)
    if not messages:
        return None

    tools_raw = raw.get("tools")
    tools_list = tools_raw if isinstance(tools_raw, list) else None
    tools_count_override = int(tools_raw) if isinstance(tools_raw, int) and tools_raw >= 0 else None

    req = ChatCompletionRequest(messages=messages, tools=tools_list)
    prompt_tokens = estimate_conversation_tokens(req.messages) + estimate_tools_tokens(req.tools)

    err_streak = int(raw.get("err_streak") or (1 if "error_severity" in labels else 0))
    last_effort = str(raw.get("last_effort") or "none").strip().lower() or "none"
    obs = TurnObservation(
        session_key="pretrain",
        sticky_tier=TierName.WORKER_FAST,
        is_retry=False,
        breaker_tripped=False,
        breaker_reason=None,
        latest_error_sig="tool_err" if "error_severity" in labels else None,
        repeated_prev_error=False,
        prev_request_id=None,
        total_consults=0,
        err_streak=max(0, err_streak),
        last_effort=last_effort,
    )
    ctx = extract_probe_context(req, obs, prompt_tokens_est=prompt_tokens, ctx_limit=ctx_limit)
    overrides: dict[str, Any] = {}
    if isinstance(raw.get("turn"), int) and raw["turn"] > 0:
        overrides["turns"] = int(raw["turn"])
    if isinstance(raw.get("ctx_pct"), int) and 0 <= raw["ctx_pct"] <= 100:
        overrides["ctx_pct"] = int(raw["ctx_pct"])
    if tools_count_override is not None:
        overrides["tool_count"] = tools_count_override
    if overrides:
        ctx = replace(ctx, **overrides)

    probe = _PROBE_BUILDER.build_probe(req, ctx=ctx).strip()
    if not probe:
        return None
    return {"state": probe, "labels": labels, "is_gold": True}


def load_prompt_file(path: Path, *, ctx_limit: int = 32768) -> tuple[list[dict[str, Any]], int]:
    """Carica file `.jsonl` o `.json` (array o oggetto con chiave `items`/`prompts`)."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [], 0

    raw_rows: list[Any]
    if path.suffix.lower() == ".json":
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_rows = parsed
        elif isinstance(parsed, dict):
            raw_rows = parsed.get("items") or parsed.get("prompts") or parsed.get("examples") or []
        else:
            raw_rows = []
    else:
        raw_rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]

    converted: list[dict[str, Any]] = []
    skipped = 0
    for row in raw_rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        item = convert_prompt_record(row, ctx_limit=ctx_limit)
        if item is None:
            skipped += 1
        else:
            converted.append(item)
    return converted, skipped


def deduplicate_examples(examples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    seen: dict[str, dict[str, Any]] = {}
    dups = 0
    for ex in examples:
        key = strip_routing_directives(str(ex["state"])).strip()
        if key in seen:
            dups += 1
            continue
        seen[key] = {"state": key, "labels": ex["labels"], "is_gold": bool(ex.get("is_gold", True))}
    return list(seen.values()), dups


def _label_key(ex: dict[str, Any]) -> str:
    labels = ex["labels"]
    if "effort_level" in labels:
        return f"effort_level={labels['effort_level']}"
    return f"error_severity={labels['error_severity']}"


def stratified_holdout_split(
    examples: list[dict[str, Any]],
    *,
    holdout_frac: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Divide in (train_set, holdout_set) stratificato per classe con 0 overlap."""
    if holdout_frac <= 0.0:
        return list(examples), []
    by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_cls[_label_key(ex)].append(ex)
    rng = random.Random(seed)
    train_out: list[dict[str, Any]] = []
    holdout_out: list[dict[str, Any]] = []
    for items in by_cls.values():
        rng.shuffle(items)
        n_hold = max(1, int(round(len(items) * holdout_frac))) if len(items) >= 4 else 0
        holdout_out.extend(items[:n_hold])
        train_out.extend(items[n_hold:])
    rng.shuffle(train_out)
    rng.shuffle(holdout_out)
    return train_out, holdout_out


def evaluate_rules_baseline_on_examples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """Misura l'accuratezza della Baseline Regole Fase 1 sugli esempi `effort_level`."""
    cfg = RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:8081/v1",
                model="local",
            )
        },
    )
    total = 0
    correct = 0
    mismatches: Counter[str] = Counter()
    for ex in examples:
        gold = ex.get("labels", {}).get("effort_level")
        if gold not in _VALID_EFFORTS:
            continue
        lines = [ln for ln in str(ex["state"]).splitlines() if not ln.startswith("[turn=")]
        text = "\n".join(lines).replace("[human_user] ", "").strip()
        req = ChatCompletionRequest(messages=[{"role": "user", "content": text}])
        ctx = extract_probe_context(req, None, prompt_tokens_est=max(16, len(text) // 4))
        pred = evaluate_unified_rules(req, None, ctx, cfg).complexity.value
        total += 1
        if pred == gold:
            correct += 1
        else:
            mismatches[f"gold={gold}->rules={pred}"] += 1
    return {
        "effort_samples": total,
        "rules_correct": correct,
        "rules_accuracy": round(correct / total, 4) if total else None,
        "top_mismatches": dict(mismatches.most_common(6)),
    }


def write_laya_jsonl(examples: list[dict[str, Any]], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps({"state": ex["state"], "labels": ex["labels"]}, ensure_ascii=False) + "\n")
    return len(examples)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Importa prompt preparati in formato probe Laya (zero skew) e pre-addestra su CPU."
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="File .jsonl o .json con i prompt preparati (ripetibile).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Salva il dataset normalizzato (train) in JSONL.")
    parser.add_argument("--holdout-out", type=Path, default=None, help="Salva uno split hold-out disgiunto in JSONL.")
    parser.add_argument("--holdout-frac", type=float, default=0.2, help="Quota hold-out se --holdout-out è impostato.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train", action="store_true", help="Avvia subito train_laya_cpu sul dataset preparato.")
    parser.add_argument("--no-seeds", action="store_true", help="Non unire seeds/laya_bootstrap_it_en.jsonl durante --train.")
    parser.add_argument("--seeds", type=Path, default=Path("seeds/laya_bootstrap_it_en.jsonl"))
    parser.add_argument("--db", type=Path, default=Path("sysrouter_telemetry.db"))
    parser.add_argument("--include-weak", action="store_true", help="Includi anche eventi deboli dal DB durante --train.")
    parser.add_argument("--base-model", default="convaiinnovations/laya")
    parser.add_argument("--subfolder", default="multilingual")
    parser.add_argument("--output", type=Path, default=Path("models/laya_router"))
    parser.add_argument("--calibration-out", type=Path, default=Path("models/laya_calibration.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--loss", choices=("soft-ce", "rlcd"), default="soft-ce")
    parser.add_argument("--gold-weight", type=int, default=3)
    parser.add_argument("--unfreeze-encoder", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Valida, mostra statistiche e non avvia il training.")
    parser.add_argument("--reload-url", default=None, help="Es. http://127.0.0.1:4000/v1/admin/reload")
    args = parser.parse_args()

    loaded: list[dict[str, Any]] = []
    total_skipped = 0
    for inp in args.input:
        if not inp.exists():
            print(f"File di input non trovato: {inp}", file=sys.stderr)
            return 1
        rows, skipped = load_prompt_file(inp)
        loaded.extend(rows)
        total_skipped += skipped

    unique_rows, dup_count = deduplicate_examples(loaded)
    if not unique_rows:
        print("Nessun prompt valido trovato nei file di input.", file=sys.stderr)
        return 1

    dist = Counter(_label_key(ex) for ex in unique_rows)
    baseline = evaluate_rules_baseline_on_examples(unique_rows)
    print(
        f"Importati {len(unique_rows)} prompt UNICI (scartati={total_skipped}, duplicati={dup_count})\n"
        f"  Distribuzione classi: {dict(sorted(dist.items()))}\n"
        f"  Baseline Regole Fase 1: acc={baseline['rules_accuracy']} "
        f"({baseline['rules_correct']}/{baseline['effort_samples']}) | errori={baseline['top_mismatches']}"
    )

    if args.holdout_out is not None:
        train_rows, holdout_rows = stratified_holdout_split(
            unique_rows,
            holdout_frac=args.holdout_frac,
            seed=args.seed,
        )
        write_laya_jsonl(holdout_rows, args.holdout_out)
        print(f"Hold-out disgiunto salvato in {args.holdout_out} ({len(holdout_rows)} esempi).")
    else:
        train_rows, holdout_rows = unique_rows, []

    if args.out is not None:
        write_laya_jsonl(train_rows, args.out)
        print(f"Dataset normalizzato salvato in {args.out} ({len(train_rows)} esempi).")

    if not args.train:
        return 0

    holdout_states = {ex["state"] for ex in holdout_rows}
    seeds = [] if args.no_seeds else [s for s in load_seed_examples(args.seeds) if s["state"] not in holdout_states]
    telem, tstats = load_telemetry_examples(args.db, include_weak=args.include_weak)
    telem = [t for t in telem if t["state"] not in holdout_states]
    combined = seeds + train_rows + telem
    print(
        f"Merge training: {len(seeds)} seeds + {len(train_rows)} prompt importati "
        f"+ {tstats['gold_rows']} gold DB + {tstats['weak_rows']} weak DB"
    )

    ok = train_laya_cpu(
        combined,
        args.base_model,
        args.subfolder,
        args.output,
        args.threads,
        calibration_out=args.calibration_out,
        epochs=args.epochs,
        loss=args.loss,
        gold_weight=args.gold_weight,
        freeze_encoder=not args.unfreeze_encoder,
        dry_run=args.dry_run,
    )
    if not ok:
        return 2

    if args.reload_url and not args.dry_run:
        import httpx
        from scripts.train_laya import _resolve_admin_token

        token = _resolve_admin_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        resp = httpx.post(args.reload_url, headers=headers, timeout=15.0)
        resp.raise_for_status()
        print(f"Reload router riuscito: {resp.json()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
