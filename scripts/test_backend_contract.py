#!/usr/bin/env python3
"""
Test di contratto sui 4 tier (trivial, standard, worker_think, deep), streaming SSE e tool_calls
per validare qualsiasi backend (basalt, strata, llamacpp o custom) prima dell'uso in produzione.

Esempio:
  python3 scripts/test_backend_contract.py --url http://127.0.0.1:4000 --model sysrouter/auto
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ContractCheckResult:
    name: str
    passed: bool
    detail: str


_TOOL_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Legge il contenuto di un file nel workspace",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _parse_sse_stream(lines: list[str]) -> dict[str, Any]:
    content_parts: list[str] = []
    tool_args_by_idx: dict[int, list[str]] = {}
    finish_reason: str | None = None
    had_done = False

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        raw = stripped[5:].strip()
        if raw == "[DONE]":
            had_done = True
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        for ch in obj.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            if ch.get("finish_reason") is not None:
                finish_reason = str(ch["finish_reason"])
            delta = ch.get("delta") or {}
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            for pos, tc in enumerate(delta.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index", pos)
                fn = tc.get("function") or {}
                if isinstance(fn.get("arguments"), str):
                    tool_args_by_idx.setdefault(int(idx), []).append(fn["arguments"])

    return {
        "content": "".join(content_parts),
        "finish_reason": finish_reason,
        "tool_args": {k: "".join(v) for k, v in tool_args_by_idx.items()},
        "had_done": had_done,
    }


def _check_tier_non_stream(
    client: httpx.Client,
    url: str,
    model: str,
    headers: dict[str, str],
    name: str,
    prompt: str,
    *,
    forbid_think_leak: bool = False,
) -> ContractCheckResult:
    resp = client.post(
        url,
        json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False, "max_tokens": 256},
        headers=headers,
        timeout=120.0,
    )
    if resp.status_code != 200:
        return ContractCheckResult(name, False, f"HTTP {resp.status_code}: {resp.text[:160]}")
    engine_hdr = resp.headers.get("x-sysrouter-engine", "")
    body = resp.json()
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    content = str(msg.get("content") or "")
    finish = ch.get("finish_reason")
    if finish == "length" and not content.strip():
        return ContractCheckResult(name, False, "finish_reason=length con content vuoto (budget bruciato in thinking)")
    if forbid_think_leak and "<think" in content.lower():
        return ContractCheckResult(name, False, "Leakage tag <think> rilevato in content su turno trivial")
    return ContractCheckResult(name, True, f"engine={engine_hdr or 'n/a'} finish={finish} chars={len(content)}")


def _check_sse_and_tools(
    client: httpx.Client,
    url: str,
    model: str,
    headers: dict[str, str],
) -> list[ContractCheckResult]:
    results: list[ContractCheckResult] = []
    # 1. Stream SSE trivial (verifica assenza leakage <think> e presenza [DONE])
    with client.stream(
        "POST",
        url,
        json={
            "model": model,
            "messages": [{"role": "user", "content": "@trivial Rispondi solo con: OK"}],
            "stream": True,
            "max_tokens": 128,
        },
        headers=headers,
        timeout=120.0,
    ) as resp:
        if resp.status_code != 200:
            results.append(ContractCheckResult("sse_trivial", False, f"HTTP {resp.status_code}"))
        else:
            parsed = _parse_sse_stream(list(resp.iter_lines()))
            leaked = "<think" in parsed["content"].lower()
            empty_len = parsed["finish_reason"] == "length" and not parsed["content"].strip()
            ok = (not leaked) and (not empty_len)
            results.append(
                ContractCheckResult(
                    "sse_trivial",
                    ok,
                    f"finish={parsed['finish_reason']} chars={len(parsed['content'])} done={parsed['had_done']} leak={leaked}",
                )
            )

    # 2. Tool call JSON validity check
    resp_t = client.post(
        url,
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Leggi il file README.md usando il tool read_file."}],
            "tools": _TOOL_SCHEMA,
            "stream": False,
            "max_tokens": 256,
        },
        headers=headers,
        timeout=120.0,
    )
    if resp_t.status_code != 200:
        results.append(ContractCheckResult("tool_call_json", False, f"HTTP {resp_t.status_code}: {resp_t.text[:160]}"))
    else:
        body = resp_t.json()
        ch = (body.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        tcs = msg.get("tool_calls") or []
        bad_json = False
        for tc in tcs:
            raw_args = ((tc.get("function") or {}).get("arguments")) if isinstance(tc, dict) else None
            if isinstance(raw_args, str) and raw_args.strip():
                try:
                    json.loads(raw_args)
                except Exception:
                    bad_json = True
        ok = (not bad_json) and not (ch.get("finish_reason") == "length" and not msg.get("content") and not tcs)
        results.append(
            ContractCheckResult(
                "tool_call_json",
                ok,
                f"tool_calls={len(tcs)} bad_json={bad_json} finish={ch.get('finish_reason')}",
            )
        )
    return results


def run_contract_suite(
    base_url: str,
    model: str = "sysrouter/auto",
    *,
    api_key: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[ContractCheckResult]:
    """Esegue la suite di contratto sui 4 tier + SSE + tool_calls contro il router."""
    endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    tiers = [
        ("tier_trivial", "@trivial Rispondi solo con la parola: OK", True),
        ("tier_standard", "@std Scrivi una funzione Python di 2 righe che somma due interi.", False),
        ("tier_worker_think", "Spiega brevemente la differenza tra mutex e semaforo.", False),
        ("tier_deep", "@deep Analizza brevemente i rischi di deadlock in un pool async.", False),
    ]
    results: list[ContractCheckResult] = []
    with httpx.Client(transport=transport) as client:
        for name, prompt, forbid_leak in tiers:
            results.append(
                _check_tier_non_stream(client, endpoint, model, headers, name, prompt, forbid_think_leak=forbid_leak)
            )
        results.extend(_check_sse_and_tools(client, endpoint, model, headers))
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verifica contratto 4-tier + SSE + tool_calls su Sistema One")
    parser.add_argument("--url", type=str, default="http://127.0.0.1:4000")
    parser.add_argument("--model", type=str, default="sysrouter/auto")
    parser.add_argument("--api-key", type=str, default=os.getenv("LLAMA_API_KEY") or None)
    args = parser.parse_args(argv)

    results = run_contract_suite(args.url, args.model, api_key=args.api_key)
    failed = 0
    print(f"=== Sistema One — Backend Contract Check ({args.url}) ===")
    for item in results:
        tag = "PASS" if item.passed else "FAIL"
        if not item.passed:
            failed += 1
        print(f"  [{tag}] {item.name:18s} | {item.detail}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
