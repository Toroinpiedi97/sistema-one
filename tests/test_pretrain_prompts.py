from __future__ import annotations

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.calibrate import evaluate_holdout_offline
from scripts.pretrain_prompts import (
    convert_prompt_record,
    deduplicate_examples,
    evaluate_rules_baseline_on_examples,
    load_prompt_file,
    stratified_holdout_split,
)
from scripts.train_laya import (
    build_finetune_jsonl,
    load_seed_examples,
    split_unique_train_calib,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_expanded_bootstrap_and_disjoint_holdout_invariants(tmp_path: Path) -> None:
    boot = load_seed_examples(_REPO_ROOT / "seeds" / "laya_bootstrap_it_en.jsonl")
    hold = load_seed_examples(_REPO_ROOT / "seeds" / "laya_holdout_it_en.jsonl")

    assert len(boot) >= 200
    assert len(hold) >= 50

    boot_states = [x["state"] for x in boot]
    hold_states = [x["state"] for x in hold]
    assert len(set(boot_states)) == len(boot_states), "Duplicati nei bootstrap seeds"
    assert len(set(hold_states)) == len(hold_states), "Duplicati nel holdout set"
    assert not (set(boot_states) & set(hold_states)), "Overlap tra bootstrap e holdout!"

    for state in boot_states + hold_states:
        assert state.startswith("[turn=")
        for leaked in ("@deep", "@trivial", "@std", "@fast", "@architect"):
            assert leaked not in state.lower()

    # Verifica che split_unique_train_calib produca >= 10 esempi di calibrazione nativa
    train_rows, calib_rows, unique_n = split_unique_train_calib(boot, calib_frac=0.15, gold_weight=3, seed=42)
    assert unique_n == len(boot)
    assert len(calib_rows) >= 20
    assert len(train_rows) == unique_n - len(calib_rows)
    assert not ({x["state"] for x in train_rows} & {x["state"] for x in calib_rows})

    # Verifica formato compatibile con laya.train.finetune e bilanciamento classi
    out_jsonl = tmp_path / "boot_train.jsonl"
    n_written, counts = build_finetune_jsonl(boot, out_jsonl)
    assert n_written == len(boot)
    assert counts["effort_level=trivial"] >= 50
    assert counts["effort_level=standard"] >= 50
    assert counts["effort_level=deep"] >= 50
    assert counts["error_severity=True"] >= 15
    assert counts["error_severity=False"] >= 15

    # Verifica compatibilità holdout con evaluate_holdout_offline
    class _OracleAgent:
        def __init__(self, mapping: dict[str, dict[str, Any]]) -> None:
            self._m = mapping

        def predict(self, *, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            lbl = self._m[state]
            if "error_severity" in questions:
                return {"answers": {"error_severity": {"type": "noul", "noul": 0.9 if lbl["error_severity"] else 0.1}}}
            eff = lbl["effort_level"]
            probs = {k: (0.9 if k == eff else 0.05) for k in ("trivial", "standard", "deep")}
            return {"answers": {"effort_level": {"type": "choice", "choice": eff, "probabilities": probs}}}

    oracle = _OracleAgent({x["state"]: x["labels"] for x in hold})
    rep = evaluate_holdout_offline(hold, oracle, min_samples=30)
    assert rep["eval_gold_samples"] >= 40
    assert rep["laya_accuracy"] == 1.0
    assert rep["accuracy_gain"] is not None and rep["accuracy_gain"] > 0.2


def test_split_unique_train_calib_gold_weight_only_when_weak_present() -> None:
    gold_only = [
        {"state": f"g-{i}", "labels": {"effort_level": ("trivial", "standard", "deep")[i % 3]}, "is_gold": True}
        for i in range(30)
    ]
    tr_g, cal_g, uniq_g = split_unique_train_calib(gold_only, calib_frac=0.2, gold_weight=3, seed=1)
    assert uniq_g == 30
    assert len(tr_g) == uniq_g - len(cal_g)  # nessuna moltiplicazione ridondante 3x

    mixed = gold_only[:15] + [
        {"state": f"w-{i}", "labels": {"effort_level": ("trivial", "standard", "deep")[i % 3]}, "is_gold": False}
        for i in range(15)
    ]
    tr_m, cal_m, uniq_m = split_unique_train_calib(mixed, calib_frac=0.2, gold_weight=3, seed=1)
    assert uniq_m == 30
    assert len(tr_m) > (uniq_m - len(cal_m))  # gold upweighted rispetto ai weak
    assert not ({x["state"] for x in tr_m} & {x["state"] for x in cal_m})


def test_pretrain_prompts_conversion_and_cli_dry_run(tmp_path: Path) -> None:
    # 1. Verifica conversione di tutti e 4 i formati + stripping @deep
    r1 = convert_prompt_record({"prompt": "@deep Progetta rate limiter distribuito su Redis", "label": "deep", "tools": 6})
    assert r1 is not None
    assert "@deep" not in r1["state"]
    assert r1["state"].startswith("[turn=1 ")
    assert "tools=6" in r1["state"]
    assert r1["labels"] == {"effort_level": "deep"}

    r2 = convert_prompt_record({"tool_output": "Deadlock detected on SQLite WAL", "error_severity": True, "err_streak": 2})
    assert r2 is not None
    assert "err_streak=2" in r2["state"]
    assert "[tool_output]" in r2["state"]
    assert r2["labels"] == {"error_severity": True}

    r3 = convert_prompt_record(
        {
            "messages": [
                {"role": "user", "content": "Leggi app/a.py e app/b.py"},
                {"role": "assistant", "content": "Letti"},
                {"role": "user", "content": "Fix typo riga 4"},
            ],
            "effort": "trivial",
        }
    )
    assert r3 is not None
    assert "[turn=3 " in r3["state"]
    assert "files=2" in r3["state"]
    assert r3["labels"] == {"effort_level": "trivial"}

    r4 = convert_prompt_record({"state": "[turn=2 ctx=5% tools=0 err_streak=0 files=0 code_blocks=0 last_effort=none]\n[human_user] @fast ciao", "labels": {"effort_level": "trivial"}})
    assert r4 is not None and "@fast" not in r4["state"]

    # 2. File JSON + JSONL, deduplicazione, split stratificato e CLI --dry-run
    prompts_json = tmp_path / "custom_prompts.json"
    raw_items = []
    for i in range(12):
        raw_items.append({"prompt": f"Spiegami il comando shell numero {i}", "label": "trivial"})
        raw_items.append({"prompt": f"Aggiungi endpoint FastAPI /v1/item_{i} in app/api.py con test", "label": "standard"})
        raw_items.append({"prompt": f"Ridisegna la concurrency del worker distribuita scenario {i}", "label": "deep"})
    raw_items.append(raw_items[0])  # duplicato intenzionale
    prompts_json.write_text(json.dumps(raw_items, ensure_ascii=False), encoding="utf-8")

    loaded, skipped = load_prompt_file(prompts_json)
    assert skipped == 0 and len(loaded) == 37
    uniq, dups = deduplicate_examples(loaded)
    assert len(uniq) == 36 and dups == 1

    tr, ho = stratified_holdout_split(uniq, holdout_frac=0.25, seed=7)
    assert len(tr) + len(ho) == 36
    assert not ({x["state"] for x in tr} & {x["state"] for x in ho})
    assert Counter(x["labels"]["effort_level"] for x in ho) == {"trivial": 3, "standard": 3, "deep": 3}

    base_rep = evaluate_rules_baseline_on_examples(uniq)
    assert base_rep["effort_samples"] == 36

    out_train = tmp_path / "out_train.jsonl"
    out_hold = tmp_path / "out_hold.jsonl"
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "pretrain_prompts.py"),
            "--input",
            str(prompts_json),
            "--out",
            str(out_train),
            "--holdout-out",
            str(out_hold),
            "--holdout-frac",
            "0.25",
            "--train",
            "--dry-run",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert out_train.exists() and out_hold.exists()
    t_lines = [json.loads(ln)["state"] for ln in out_train.read_text(encoding="utf-8").splitlines() if ln.strip()]
    h_lines = [json.loads(ln)["state"] for ln in out_hold.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(t_lines) == 27 and len(h_lines) == 9
    assert not (set(t_lines) & set(h_lines))
