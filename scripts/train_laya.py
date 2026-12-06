#!/usr/bin/env python3
"""
Addestra / ri-addestra il checkpoint encoder multilingua Laya (`laya==0.5.12`) su CPU (0 MB VRAM)
usando l'API reale `laya.train.finetune` + calibrazione nativa disgiunta (`laya.calibrate`).

Garanzie anti-leakage e sicurezza CPU:
  - Stripping difensivo dei tag `@trivial/@std/@deep/...` da tutti i probe (zero target leakage).
  - Deduplicazione per `state` e split stratificato (train_unique, calib_unique) PRIMA di applicare `gold_weight`
    (zero leakage tra training e calibrazione).
  - Soglia minima 300-500 calcolata sugli esempi UNICI, mai sulle copie duplicate.
  - `freeze_encoder=True` di default su CPU (addestra solo la decision head; flag `--unfreeze-encoder` opt-in).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sqlite3
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import psutil

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.router.system1 import LAYA_EFFORT_QUESTIONS, LAYA_ERROR_SEVERITY_QUESTIONS
from app.router.unified_rules import strip_routing_directives

_VALID_EFFORTS = frozenset({"trivial", "standard", "deep"})


def _clean_state(state: str) -> str:
    return strip_routing_directives(state).strip()


def load_seed_examples(seeds_path: Path) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    if not seeds_path.exists():
        return examples
    for line in seeds_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if isinstance(row, dict) and "state" in row and "labels" in row:
            examples.append({"state": _clean_state(str(row["state"])), "labels": row["labels"], "is_gold": True})
    return examples


def _row_to_laya_record(state: str, labels: dict[str, Any]) -> dict[str, Any] | None:
    clean = _clean_state(state)
    if "effort_level" in labels:
        val = str(labels["effort_level"]).strip().lower()
        if val not in _VALID_EFFORTS:
            return None
        return {"state": clean, "questions": LAYA_EFFORT_QUESTIONS, "expected": {"effort_level": val}}
    if "error_severity" in labels:
        raw = labels["error_severity"]
        val_bool = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "yes", "1")
        return {"state": clean, "questions": LAYA_ERROR_SEVERITY_QUESTIONS, "expected": {"error_severity": val_bool}}
    return None


def _example_label_key(ex: dict[str, Any]) -> str | None:
    labels = ex.get("labels") or {}
    if "effort_level" in labels:
        val = str(labels["effort_level"]).strip().lower()
        return f"effort_level={val}" if val in _VALID_EFFORTS else None
    if "error_severity" in labels:
        raw = labels["error_severity"]
        val_bool = raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "yes", "1")
        return f"error_severity={val_bool}"
    return None


def load_telemetry_examples(
    db_path: Path,
    *,
    limit: int = 2000,
    include_weak: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {"gold_rows": 0, "weak_rows": 0}
    if not db_path.exists():
        return [], stats

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(routing_events);").fetchall()}
    if not {"is_manual_override", "gold_label", "had_tool_calls", "likely_overrouted"} <= cols:
        conn.close()
        return [], stats

    rows = conn.execute(
        """
        SELECT probe_snippet, complexity, is_manual_override, gold_label,
               had_input_error, had_tool_calls, likely_overrouted,
               next_turn_had_error, next_turn_repeated_error
        FROM routing_events
        WHERE probe_snippet IS NOT NULL
          AND (is_manual_override = 1 OR next_turn_repeated_error IS NOT NULL)
        ORDER BY ts DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    conn.close()

    examples: list[dict[str, Any]] = []
    for r in rows:
        state = _clean_state(str(r["probe_snippet"]))
        if int(r["is_manual_override"] or 0) == 1 and str(r["gold_label"] or "").lower() in _VALID_EFFORTS:
            stats["gold_rows"] += 1
            examples.append({"state": state, "labels": {"effort_level": str(r["gold_label"]).lower()}, "is_gold": True})
            continue
        if not include_weak:
            continue
        weak_ex = _weak_example_from_row(state, r)
        if weak_ex is not None:
            stats["weak_rows"] += 1
            examples.append(weak_ex)
    return examples, stats


def _weak_example_from_row(state: str, r: sqlite3.Row) -> dict[str, Any] | None:
    repeated = int(r["next_turn_repeated_error"] or 0) == 1
    had_err = int(r["next_turn_had_error"] or 0) == 1
    if int(r["had_input_error"] or 0) == 1:
        return {"state": state, "labels": {"error_severity": repeated}, "is_gold": False}
    if repeated:
        return {"state": state, "labels": {"effort_level": "deep"}, "is_gold": False}
    if int(r["likely_overrouted"] or 0) == 1 and int(r["had_tool_calls"] or 0) == 0 and not had_err:
        return {"state": state, "labels": {"effort_level": "trivial"}, "is_gold": False}
    if not had_err and str(r["complexity"] or "") in _VALID_EFFORTS:
        return {"state": state, "labels": {"effort_level": str(r["complexity"])}, "is_gold": False}
    return None


def split_unique_train_calib(
    examples: list[dict[str, Any]],
    *,
    calib_frac: float = 0.15,
    gold_weight: int = 3,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """
    Deduplica per `state` (privilegiando Gold), esegue split stratificato PRIMA di pesare
    e applica `gold_weight` SOLO al train set -> zero leakage train/calibration.
    """
    by_state: dict[str, dict[str, Any]] = {}
    for ex in examples:
        key = _example_label_key(ex)
        if key is None:
            continue
        clean = _clean_state(str(ex["state"]))
        prev = by_state.get(clean)
        if prev is None or (ex.get("is_gold") and not prev.get("is_gold")):
            by_state[clean] = {"state": clean, "labels": ex["labels"], "is_gold": bool(ex.get("is_gold"))}

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in by_state.values():
        k = _example_label_key(item)
        if k is not None:
            by_class[k].append(item)

    rng = random.Random(seed)
    train_unique: list[dict[str, Any]] = []
    calib_unique: list[dict[str, Any]] = []
    for cls_items in by_class.values():
        rng.shuffle(cls_items)
        n_cal = max(1, int(round(len(cls_items) * calib_frac))) if len(cls_items) >= 4 else 0
        calib_unique.extend(cls_items[:n_cal])
        train_unique.extend(cls_items[n_cal:])

    has_weak = any(not item.get("is_gold") for item in train_unique)
    effective_gold_weight = max(1, gold_weight) if has_weak else 1
    weighted_train: list[dict[str, Any]] = []
    for item in train_unique:
        reps = effective_gold_weight if item.get("is_gold") else 1
        weighted_train.extend([item] * reps)
    rng.shuffle(weighted_train)
    return weighted_train, calib_unique, len(by_state)


def build_finetune_jsonl(examples: list[dict[str, Any]], out_path: Path) -> tuple[int, Counter[str]]:
    counts: Counter[str] = Counter()
    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ex in examples:
            rec = _row_to_laya_record(ex["state"], ex.get("labels") or {})
            if rec is None:
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            for k, v in rec["expected"].items():
                counts[f"{k}={v}"] += 1
    return written, counts


def _resolve_local_model_dir(base_model: str, subfolder: str) -> Path:
    local_candidate = Path(base_model)
    if local_candidate.exists():
        sub = local_candidate / subfolder
        return sub if (sub / "rl_agent_config.json").exists() else local_candidate

    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    snap = snapshot_download(repo_id=base_model, allow_patterns=[f"{subfolder}/*"])
    model_dir = Path(snap) / subfolder
    if not (model_dir / "rl_agent_config.json").exists():
        raise FileNotFoundError(f"Checkpoint encoder non trovato in {model_dir} (manca rl_agent_config.json)")
    return model_dir


def _build_calibration_pairs(
    agent: Any,
    calib_examples: list[dict[str, Any]],
) -> list[tuple[str, dict[str, dict[str, Any]], dict[str, list[float]]]]:
    """Converte `expected` (str/bool) in vettori target numerici nell'ordine atteso da `records_from_labeled`."""
    from laya.train import target_from_expected  # type: ignore[import-not-found]

    pairs: list[tuple[str, dict[str, dict[str, Any]], dict[str, list[float]]]] = []
    for ex in calib_examples:
        rec = _row_to_laya_record(ex["state"], ex.get("labels") or {})
        if rec is None:
            continue
        targets: dict[str, list[float]] = {}
        for qid, qdef in rec["questions"].items():
            internal_q = agent._to_internal(qdef)
            targets[qid] = target_from_expected(internal_q, rec["expected"][qid])
        pairs.append((rec["state"], rec["questions"], targets))
    return pairs


def _fit_and_save_native_calibration(output_dir: Path, calib_examples: list[dict[str, Any]], cal_out: Path) -> None:
    if len(calib_examples) < 10:
        return
    import laya  # type: ignore[import-not-found]
    from laya.calibrate import records_from_labeled  # type: ignore[import-not-found]

    agent = laya.load(str(output_dir), device="cpu", vegaml=False)
    pairs = _build_calibration_pairs(agent, calib_examples)
    if len(pairs) < 10:
        return
    records = records_from_labeled(agent, pairs)
    res = agent.fit_temperatures(records, compute_ece=True)
    cal_out.parent.mkdir(parents=True, exist_ok=True)
    agent.save_calibration(str(cal_out))
    print(f"Calibrazione nativa salvata in {cal_out}: {res}")


def train_laya_cpu(
    examples: list[dict[str, Any]],
    base_model: str,
    subfolder: str,
    output_dir: Path,
    cpu_threads: int,
    *,
    calibration_out: Path | None = Path("models/laya_calibration.json"),
    epochs: int = 3,
    loss: str = "soft-ce",
    gold_weight: int = 3,
    freeze_encoder: bool = True,
    dry_run: bool = False,
) -> bool:
    os.environ.setdefault("USE_TF", "0")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows, calib_rows, unique_total = split_unique_train_calib(examples, gold_weight=gold_weight)
    with tempfile.TemporaryDirectory(prefix="laya_train_") as tmp:
        jsonl_path = Path(tmp) / "train.jsonl"
        n_train, counts = build_finetune_jsonl(train_rows, jsonl_path)
        print(
            f"Dataset pronto: {unique_total} esempi UNICI ({len(calib_rows)} calib disgiunti, "
            f"{n_train} righe train pesate) | distribuzione_train={dict(counts)}"
        )
        if unique_total < 300:
            print(
                f"[AVVISO] Esempi UNICI sotto la soglia realistica consigliata (300-500; attuali={unique_total}).",
                file=sys.stderr,
            )
        if dry_run:
            return True

        free_ram_gib = psutil.virtual_memory().available / (1024 ** 3)
        if free_ram_gib < 6.0:
            print(
                f"[AVVISO] RAM libera bassa ({free_ram_gib:.1f} GiB < 6.0 GiB): chiudi llama-server prima di train su CPU.",
                file=sys.stderr,
            )

        try:
            import torch  # type: ignore[import-not-found]
            from laya.train import TrainConfig, finetune  # type: ignore[import-not-found]
        except ImportError:
            print("Pacchetto `laya==0.5.12` non installato. Installa con: pip install -e '.[laya]'", file=sys.stderr)
            return False

        if cpu_threads > 0:
            torch.set_num_threads(cpu_threads)

        model_dir = _resolve_local_model_dir(base_model, subfolder)
        cfg = TrainConfig(
            epochs=epochs,
            micro_batch=4,
            grad_accum=4,
            loss=loss,
            freeze_encoder=freeze_encoder,
            calib_frac=0.0,
            shuffle_options=("choice",),
            amp=False,
            gradient_checkpointing=False,
        )
        t0 = time.perf_counter()
        print(
            f"Avvio laya.train.finetune su CPU ({cpu_threads} thread, freeze_encoder={freeze_encoder}) "
            f"da {model_dir} -> {output_dir}..."
        )
        summary = finetune(data=str(jsonl_path), model_dir=str(model_dir), output_dir=str(output_dir), config=cfg, device="cpu")
        print(f"Fine-tuning completato in {time.perf_counter() - t0:.1f}s -> {output_dir} | summary={summary}")
        if calibration_out is not None and calib_rows:
            _fit_and_save_native_calibration(output_dir, calib_rows, calibration_out)
        return True


def _resolve_admin_token() -> str | None:
    env_tok = os.getenv("SYSROUTER_ADMIN_TOKEN", "").strip()
    if env_tok:
        return env_tok
    tok_file = _REPO_ROOT / ".runtime" / "admin.token"
    return (tok_file.read_text(encoding="utf-8").strip() or None) if tok_file.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Addestra Laya 0.5.12 encoder multilingua su CPU (0 MB VRAM)")
    parser.add_argument("--seeds", type=Path, default=Path("seeds/laya_bootstrap_it_en.jsonl"))
    parser.add_argument("--gold-jsonl", type=Path, default=None, help="File JSONL di turni revisionati manualmente")
    parser.add_argument("--db", type=Path, default=Path("sysrouter_telemetry.db"))
    parser.add_argument("--base-model", default="convaiinnovations/laya")
    parser.add_argument("--subfolder", default="multilingual")
    parser.add_argument("--output", type=Path, default=Path("models/laya_router"))
    parser.add_argument("--calibration-out", type=Path, default=Path("models/laya_calibration.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--loss", choices=("soft-ce", "rlcd"), default="soft-ce")
    parser.add_argument("--gold-weight", type=int, default=3)
    parser.add_argument("--unfreeze-encoder", action="store_true", help="Sblocca tutti i 322M parametri (pesante su CPU)")
    parser.add_argument("--include-weak", action="store_true", help="Includi anche label deboli retroattive")
    parser.add_argument("--dry-run", action="store_true", help="Costruisce il dataset e stampa le statistiche senza train")
    parser.add_argument("--reload-url", default=None, help="Es. http://127.0.0.1:4000/v1/admin/reload")
    args = parser.parse_args()

    seeds = load_seed_examples(args.seeds)
    manual_gold = load_seed_examples(args.gold_jsonl) if args.gold_jsonl else []
    telem, tstats = load_telemetry_examples(args.db, include_weak=args.include_weak)
    combined = seeds + manual_gold + telem
    print(
        f"Esempi grezzi: {len(seeds)} bootstrap + {len(manual_gold)} manuali "
        f"+ {tstats['gold_rows']} gold override + {tstats['weak_rows']} weak"
    )
    if not combined:
        print("Nessun esempio disponibile per il training.", file=sys.stderr)
        return 1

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

        token = _resolve_admin_token()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        resp = httpx.post(args.reload_url, headers=headers, timeout=15.0)
        resp.raise_for_status()
        print(f"Reload router riuscito: {resp.json()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
