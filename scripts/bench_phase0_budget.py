#!/usr/bin/env python3
"""
Fase 0 — Verifica Empirica Cache e Sampler contro llama-server (Qwen4-35B-A3B).

Verifica sulla stessa sessione:
  1. Cambio chat_template_kwargs.reasoning_effort vs cambio thinking_budget_tokens (-1 -> 1024 -> 0 -> -1) su cache_tokens,
     appendendo SEMPRE la risposta integrale dell'assistant per non invalidare artificialmente la prefix cache.
  2. Sweep qualitativo su 3 prompt reali di coding (Q&A, fix, debug) con thinking_budget_tokens in [0, 128, 256, 512, 1024, 2048, -1]
     rilevando risposte vuote e thinking leakage in content.
  3. Impatto memoria (--cache-ram / RAM libera residua >= 3.2 GiB e VRAM).
  4. Isolamento sidecar (cache_prompt: false) sullo slot principale.

Uso:
  python3 scripts/bench_phase0_budget.py --url http://127.0.0.1:8081 --out logs/phase0_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import psutil

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.system.optimizer import ResourceOptimizer

_SYSTEM_PREFIX_BUDGET = (
    "Sessione A (thinking_budget_tokens): assistente di ingegneria del software locale.\n"
    + ("def sample_helper_a(x: int) -> int:\n    return x * 2 + 1\n" * 180)
)
_SYSTEM_PREFIX_EFFORT = (
    "Sessione B (reasoning_effort): assistente di ingegneria del software locale.\n"
    + ("def sample_helper_b(x: int) -> int:\n    return x * 3 + 2\n" * 180)
)
_THINK_LEAK_RE = re.compile(r"(?i)(</?think>|let me think|wait, let's check|hmm,\s+actually)")
_SWEEP_PROMPTS: tuple[tuple[str, str], ...] = (
    ("qa", "In 2 righe: qual è la differenza tra list e tuple in Python?"),
    ("fix", "Scrivi una funzione Python `is_palindrome(s: str) -> bool` che ignora spazi e maiuscole, con 2 assert."),
    ("debug", "Perché `def f(x, acc=[]): acc.append(x); return acc` ha un bug e come si corregge in 3 righe?"),
)


def _sample_mem(opt: ResourceOptimizer) -> tuple[float, int | None]:
    ram_free_gib = round(psutil.virtual_memory().available / (1024 ** 3), 2)
    vram_free_mb: int | None = None
    try:
        gpu = opt._query_nvidia_smi()
        if gpu.available:
            vram_free_mb = int(gpu.vram_free_mb)
    except Exception:
        vram_free_mb = None
    return ram_free_gib, vram_free_mb


def _post_chat(
    client: httpx.Client,
    chat_url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    resp = client.post(chat_url, json=payload, headers=headers, timeout=300.0)
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    body = resp.json()
    timings = body.get("timings") or {}
    prompt_n = int(timings.get("prompt_n") or 0)
    cache_n = int(timings.get("cache_n") or 0)
    total_in = prompt_n + cache_n
    cache_hit = round(cache_n / total_in, 4) if total_in > 0 else 0.0
    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    usage = body.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    content_full = str(msg.get("content") or "")
    return {
        "elapsed_ms": round(elapsed_ms, 1),
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "cache_hit_ratio": cache_hit,
        "decode_tps": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "thinking_tokens": details.get("reasoning_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_preview": str(msg.get("reasoning_content") or "")[:160],
        "content_full": content_full,
        "content_preview": content_full[:200],
        "content_len": len(content_full),
        "thinking_leaked_in_content": bool(_THINK_LEAK_RE.search(content_full)),
    }


def _strip_full_text(res: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in res.items() if k != "content_full"}


def _run_cache_comparison(
    client: httpx.Client,
    chat_url: str,
    model: str,
    headers: dict[str, str],
) -> dict[str, Any]:
    # A) Sequenza thinking_budget_tokens (-1 -> 1024 -> 0 -> -1) su prefisso A
    budget_results: list[dict[str, Any]] = []
    msgs_b: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM_PREFIX_BUDGET}]
    for idx, budget in enumerate((-1, 1024, 0, -1), start=1):
        msgs_b.append({"role": "user", "content": f"Turno B{idx}: indica in 2 righe il valore di sample_helper_a({idx})."})
        res = _post_chat(
            client,
            chat_url,
            {"model": model, "messages": msgs_b, "thinking_budget_tokens": budget, "temperature": 0.0},
            headers,
        )
        msgs_b.append({"role": "assistant", "content": res["content_full"] or "OK"})
        entry = _strip_full_text(res)
        entry["thinking_budget_tokens"] = budget
        budget_results.append(entry)

    # B) Sequenza reasoning_effort (medium -> low -> high) su prefisso B distinto via chat_template_kwargs
    effort_results: list[dict[str, Any]] = []
    msgs_e: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM_PREFIX_EFFORT}]
    for idx, effort in enumerate(("medium", "low", "high"), start=1):
        msgs_e.append({"role": "user", "content": f"Turno E{idx}: indica in 2 righe il valore di sample_helper_b({idx})."})
        res = _post_chat(
            client,
            chat_url,
            {
                "model": model,
                "messages": msgs_e,
                "chat_template_kwargs": {"reasoning_effort": effort},
                "temperature": 0.0,
            },
            headers,
        )
        msgs_e.append({"role": "assistant", "content": res["content_full"] or "OK"})
        entry = _strip_full_text(res)
        entry["reasoning_effort"] = effort
        effort_results.append(entry)

    budget_warm_hits = [r["cache_hit_ratio"] for r in budget_results[1:]]
    effort_warm_hits = [r["cache_hit_ratio"] for r in effort_results[1:]]
    return {
        "thinking_budget_sequence": budget_results,
        "reasoning_effort_sequence": effort_results,
        "avg_budget_warm_cache_hit": round(sum(budget_warm_hits) / len(budget_warm_hits), 4) if budget_warm_hits else 0.0,
        "avg_effort_warm_cache_hit": round(sum(effort_warm_hits) / len(effort_warm_hits), 4) if effort_warm_hits else 0.0,
    }


def _run_budget_quality_sweep(
    client: httpx.Client,
    chat_url: str,
    model: str,
    headers: dict[str, str],
    budgets: list[int],
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for budget in budgets:
        for kind, prompt in _SWEEP_PROMPTS:
            res = _post_chat(
                client,
                chat_url,
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "thinking_budget_tokens": budget,
                    "temperature": 0.0,
                },
                headers,
            )
            entry = _strip_full_text(res)
            entry["prompt_kind"] = kind
            entry["thinking_budget_tokens"] = budget
            entry["empty_answer"] = entry["content_len"] == 0
            results.append(entry)
    return results


def _run_sidecar_isolation(
    client: httpx.Client,
    chat_url: str,
    model: str,
    headers: dict[str, str],
) -> dict[str, Any]:
    msgs = [
        {"role": "system", "content": _SYSTEM_PREFIX_BUDGET},
        {"role": "user", "content": "Turno principale 1: conferma la firma di sample_helper_a."},
    ]
    t1 = _post_chat(client, chat_url, {"model": model, "messages": msgs, "thinking_budget_tokens": 256}, headers)
    sidecar = _post_chat(
        client,
        chat_url,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Generate a short title for this chat."}],
            "max_tokens": 24,
            "thinking_budget_tokens": 0,
            "cache_prompt": False,
        },
        headers,
    )
    msgs_after = [
        *msgs,
        {"role": "assistant", "content": t1["content_full"] or "OK"},
        {"role": "user", "content": "Turno principale 2: aggiungi type hint."},
    ]
    t2 = _post_chat(client, chat_url, {"model": model, "messages": msgs_after, "thinking_budget_tokens": 256}, headers)
    return {
        "before_sidecar": _strip_full_text(t1),
        "sidecar_call": _strip_full_text(sidecar),
        "after_sidecar": _strip_full_text(t2),
        "cache_preserved": t2["cache_hit_ratio"] >= 0.70,
    }


def run_phase0(
    base_url: str,
    model: str,
    *,
    api_key: str | None = None,
    budgets: list[int] | None = None,
    min_cache_hit: float = 0.80,
    min_free_ram_gib: float = 3.2,
) -> dict[str, Any]:
    chat_url = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    opt = ResourceOptimizer()
    ram_before, vram_before = _sample_mem(opt)

    with httpx.Client(timeout=300.0) as client:
        cache_cmp = _run_cache_comparison(client, chat_url, model, headers)
        sweep = _run_budget_quality_sweep(client, chat_url, model, headers, budgets or [0, 128, 256, 512, 1024, 2048, -1])
        sidecar = _run_sidecar_isolation(client, chat_url, model, headers)

    ram_after, vram_after = _sample_mem(opt)
    zero_rows = [r for r in sweep if r["thinking_budget_tokens"] == 0]
    zero_ok = all((not r["empty_answer"] and not r["thinking_leaked_in_content"]) for r in zero_rows) if zero_rows else True
    gates = {
        "thinking_budget_preserves_cache": cache_cmp["avg_budget_warm_cache_hit"] >= min_cache_hit,
        "ram_margin_safe": min(ram_before, ram_after) >= min_free_ram_gib,
        "sidecar_cache_preserved": bool(sidecar["cache_preserved"]),
        "zero_budget_clean": zero_ok,
    }
    return {
        "url": base_url,
        "model": model,
        "memory": {
            "ram_free_before_gib": ram_before,
            "ram_free_after_gib": ram_after,
            "vram_free_before_mb": vram_before,
            "vram_free_after_mb": vram_after,
        },
        "cache_comparison": cache_cmp,
        "quality_sweep": sweep,
        "sidecar_isolation": sidecar,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
        "recommendation": {
            "trivial_tokens": 0 if zero_ok else 128,
            "standard_tokens": 1024,
            "deep_tokens": -1,
            "sidecar_note": (
                "OK: cache_prompt=false preserva lo slot principale."
                if sidecar["cache_preserved"]
                else "ATTENZIONE: sidecar azzera lo slot; valutare id_slot dedicato o --cache-ram."
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase 0 — Verifica empirica cache e sampler llama-server")
    parser.add_argument("--url", default="http://127.0.0.1:8081")
    parser.add_argument("--model", default=os.getenv("LLAMA_MODEL_NAME", "qwen4-35b-a3b"))
    parser.add_argument("--api-key", default=os.getenv("LLAMA_API_KEY", ""))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_phase0(args.url, args.model, api_key=args.api_key.strip() or None)
    print("=== Fase 0 — Report Verifica Cache & Sampler ===")
    print(f"Cache hit medio (thinking_budget_tokens): {report['cache_comparison']['avg_budget_warm_cache_hit']:.2%}")
    print(f"Cache hit medio (reasoning_effort):       {report['cache_comparison']['avg_effort_warm_cache_hit']:.2%}")
    print(f"Sidecar cache_prompt=false preservata:    {report['sidecar_isolation']['cache_preserved']}")
    print(f"RAM libera prima/dopo:                    {report['memory']['ram_free_before_gib']} / {report['memory']['ram_free_after_gib']} GiB")
    for k, ok in report["gates"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print(f"Raccomandazione: {report['recommendation']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Report salvato in {args.out}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
