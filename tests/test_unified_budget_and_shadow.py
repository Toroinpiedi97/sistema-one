from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.backends.proxy import InferenceProxy
from app.config import (
    BackendKind,
    OutputBudgetConfig,
    PruningConfig,
    RouterConfig,
    RoutingMode,
    SessionConfig,
    System1Config,
    System1Engine,
    ThinkingBudgetConfig,
    ThinkingParamMode,
    TierConfig,
    ToolTrimmingConfig,
    UnifiedRulesConfig,
)
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier, apply_safe_bump
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.router.unified_rules import compute_likely_overrouted, extract_probe_context, format_probe_header
from app.schemas import ChatCompletionRequest, ComplexityClass, RoutingSource, TierName
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.telemetry import TelemetryDB
from scripts.bench_phase0_budget import run_phase0
from scripts.calibrate import evaluate_laya_vs_rules, fit_temperature_scalar
from scripts.train_laya import build_finetune_jsonl, load_seed_examples


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _unified_cfg(
    *,
    system1_enabled: bool = False,
    shadow_mode: bool = False,
    laya_endpoint: str | None = None,
) -> RouterConfig:
    return RouterConfig(
        routing_mode=RoutingMode.UNIFIED,
        shadow_mode=shadow_mode,
        store_probe_for_training=True,
        system1=System1Config(
            enabled=system1_enabled,
            engine=System1Engine.LAYA,
            laya_endpoint=laya_endpoint,
            abstain_margin=0.12,
            error_severity_threshold=0.65,
        ),
        thinking_budget=ThinkingBudgetConfig(enabled=True, trivial_tokens=0, standard_tokens=1024, deep_tokens=-1),
        unified_rules=UnifiedRulesConfig(enabled=True),
        output_budget=OutputBudgetConfig(enabled=False, apply_max_tokens_cap=False),
        pruning=PruningConfig(enabled=False),
        tool_trimming=ToolTrimmingConfig(enabled=False),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.LLAMA_CPP,
                base_url="http://127.0.0.1:8081/v1",
                model="qwen4-35b-a3b",
                num_ctx=32768,
                thinking_param_mode=ThinkingParamMode.NONE,
            )
        },
    )


def test_phase1_overrides_gold_labels_and_unified_rules() -> None:
    cfg = _unified_cfg(system1_enabled=False)
    store = SessionStore(SessionConfig(failure_threshold=2, error_patterns=["Traceback", "SyntaxError:"]))

    # 1. Override espliciti -> Gold Label + thinking_budget_tokens corretto
    cases = [
        ("@trivial cosa fa zip?", ComplexityClass.TRIVIAL, "trivial", 0),
        ("@fast rinomina x", ComplexityClass.TRIVIAL, "trivial", 0),
        ("@std aggiungi test", ComplexityClass.STANDARD, "standard", 1024),
        ("@low correggi import", ComplexityClass.STANDARD, "standard", 1024),
        ("@deep analizza deadlock", ComplexityClass.DEEP, "deep", -1),
        ("@architect ridisegna modulo", ComplexityClass.DEEP, "deep", -1),
    ]
    for prompt, expected_cmp, expected_gold, expected_budget in cases:
        req = ChatCompletionRequest(messages=[{"role": "user", "content": prompt}])
        obs = store.observe_turn(req.messages, explicit_session_id=f"s-{expected_gold}-{prompt[:6]}")
        dec = evaluate_tier0(req, cfg, obs)
        assert dec is not None
        assert dec.source == RoutingSource.MANUAL_OVERRIDE
        assert dec.is_manual_override is True
        assert dec.gold_label == expected_gold
        assert dec.complexity == expected_cmp
        assert dec.thinking_budget_tokens == expected_budget
        assert dec.max_tokens_cap is None

    # 2. Regole deterministiche Fase 1 senza override
    r_triv = ChatCompletionRequest(messages=[{"role": "user", "content": "Spiega cosa fa enumerate in Python"}])
    d_triv = evaluate_tier0(r_triv, cfg, store.observe_turn(r_triv.messages, explicit_session_id="r1"))
    assert d_triv is not None and d_triv.source == RoutingSource.UNIFIED_RULES
    assert d_triv.complexity == ComplexityClass.TRIVIAL and d_triv.thinking_budget_tokens == 0

    r_std = ChatCompletionRequest(messages=[{"role": "user", "content": "Crea un endpoint FastAPI GET /items con test."}])
    d_std = evaluate_tier0(r_std, cfg, store.observe_turn(r_std.messages, explicit_session_id="r2"))
    assert d_std is not None and d_std.complexity == ComplexityClass.STANDARD
    assert d_std.thinking_budget_tokens == 1024

    r_deep = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Risolvi la race condition nei file app/main.py, app/proxy.py, app/store.py"}]
    )
    d_deep = evaluate_tier0(r_deep, cfg, store.observe_turn(r_deep.messages, explicit_session_id="r3"))
    assert d_deep is not None and d_deep.complexity == ComplexityClass.DEEP
    assert d_deep.thinking_budget_tokens == -1


def test_probe_header_and_safe_bump_and_overrouted_rules() -> None:
    store = SessionStore(SessionConfig(failure_threshold=3, error_patterns=["SyntaxError:"]))
    msgs = [
        {"role": "user", "content": "Modifica app/main.py e app/config.py\n```python\nx = 1\n```"},
        {"role": "tool", "content": "SyntaxError: invalid syntax in app/main.py"},
    ]
    obs = store.observe_turn(msgs, explicit_session_id="hdr-sess")
    store.record_effort(obs.session_key, "standard")
    obs2 = store.observe_turn(msgs + [{"role": "user", "content": "controlla"}], explicit_session_id="hdr-sess")
    req = ChatCompletionRequest(messages=msgs + [{"role": "user", "content": "controlla"}], tools=[{"name": "a"}])
    ctx = extract_probe_context(req, obs2, prompt_tokens_est=12450, ctx_limit=32768)
    hdr = format_probe_header(ctx)
    assert "[turn=3 ctx=38% tools=1 err_streak=0 files=2 code_blocks=1 last_effort=standard]" == hdr

    # Safe Bump su margine p1-p2 <= 0.12
    assert apply_safe_bump(ComplexityClass.TRIVIAL, {"trivial": 0.45, "standard": 0.40, "deep": 0.15}, 0.12) == (
        ComplexityClass.STANDARD,
        True,
    )
    assert apply_safe_bump(ComplexityClass.STANDARD, {"trivial": 0.10, "standard": 0.48, "deep": 0.42}, 0.12) == (
        ComplexityClass.DEEP,
        True,
    )
    assert apply_safe_bump(ComplexityClass.DEEP, {"trivial": 0.10, "standard": 0.42, "deep": 0.48}, 0.12) == (
        ComplexityClass.DEEP,
        True,
    )

    # likely_overrouted esclude tassativamente i turni con tool call!
    rules_cfg = UnifiedRulesConfig()
    assert compute_likely_overrouted(ComplexityClass.DEEP, True, 2500, 12, rules_cfg) is False
    assert compute_likely_overrouted(ComplexityClass.DEEP, False, 2500, 40, rules_cfg) is True
    assert compute_likely_overrouted(ComplexityClass.STANDARD, False, 2500, 40, rules_cfg) is False


@pytest.mark.asyncio
async def test_proxy_sends_cache_safe_thinking_budget_and_records_metrics() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        is_tool = "emit_tool" in body["messages"][-1]["content"]
        msg: dict[str, Any] = {"role": "assistant", "content": "OK", "reasoning_content": "x" * 400}
        if is_tool:
            msg["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 1520,
                    "completion_tokens_details": {"reasoning_tokens": 1500},
                },
                "timings": {"prompt_n": 100, "cache_n": 900, "predicted_per_second": 30.0},
            },
        )

    cfg = _unified_cfg(system1_enabled=False)
    db = TelemetryDB(":memory:")
    store = SessionStore(cfg.session)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=db,
            tool_trimmer=CacheSafeToolTrimmer(),
        )

        # Turno 1: DEEP conversazionale con tanto thinking e breve output -> likely_overrouted = 1
        req1 = ChatCompletionRequest(messages=[{"role": "user", "content": "@deep spiega"}], stream=False)
        dec1 = evaluate_tier0(req1, cfg, store.observe_turn(req1.messages, explicit_session_id="s1"))
        assert dec1 is not None
        resp1 = await proxy.execute("req-conv", "s1", req1, dec1, cfg, 200, False, probe_snippet="p1")
        assert resp1.status_code == 200
        assert resp1.headers["X-SysRouter-Thinking-Budget"] == "-1"
        p1 = captured_payloads[-1]
        assert p1["thinking_budget_tokens"] == -1
        assert "reasoning_effort" not in p1
        assert "chat_template_kwargs" not in p1
        assert "max_tokens" not in p1

        # Turno 2: DEEP con tool_calls -> likely_overrouted DEVE essere 0
        req2 = ChatCompletionRequest(messages=[{"role": "user", "content": "@deep emit_tool"}], stream=False)
        dec2 = evaluate_tier0(req2, cfg, store.observe_turn(req2.messages, explicit_session_id="s2"))
        assert dec2 is not None
        await proxy.execute("req-tool", "s2", req2, dec2, cfg, 200, False, probe_snippet="p2")

    rows = {r["request_id"]: dict(r) for r in db._conn.execute("SELECT * FROM routing_events").fetchall()}
    assert rows["req-conv"]["likely_overrouted"] == 1
    assert rows["req-conv"]["had_tool_calls"] == 0
    assert rows["req-conv"]["thinking_tokens"] == 1500
    assert rows["req-conv"]["output_tokens"] == 20
    assert rows["req-conv"]["is_manual_override"] == 1
    assert rows["req-conv"]["gold_label"] == "deep"

    assert rows["req-tool"]["had_tool_calls"] == 1
    assert rows["req-tool"]["likely_overrouted"] == 0
    db.close()


@pytest.mark.asyncio
async def test_error_severity_head_only_on_tool_errors_and_explicit_fallback(caplog: pytest.LogCaptureFixture) -> None:
    seen_heads: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        q_keys = list(body["questions"].keys())
        seen_heads.extend(q_keys)
        if "error_severity" in body["questions"]:
            return httpx.Response(200, json={"answers": {"error_severity": {"type": "noul", "noul": 0.85}}})
        raise httpx.ConnectError("simulated laya outage")

    cfg = _unified_cfg(system1_enabled=True, laya_endpoint="http://127.0.0.1:8199/predict")
    store = SessionStore(SessionConfig(failure_threshold=3, error_patterns=["Deadlock"]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        s1 = System1Classifier(client)

        # Tool output con errore -> invoca head 'error_severity' (noul) -> promuove a DEEP
        msgs_err = [{"role": "user", "content": "lancia test"}, {"role": "tool", "content": "Deadlock detected"}]
        obs_err = store.observe_turn(msgs_err, explicit_session_id="err-1")
        dec_err = await s1.classify(ChatCompletionRequest(messages=msgs_err), cfg, obs=obs_err)
        assert seen_heads[-1] == "error_severity"
        assert dec_err.complexity == ComplexityClass.DEEP
        assert dec_err.system1_backend == "laya"

        # Fallimento su turno umano -> fallback esplicito (NON silenzioso)
        msgs_human = [{"role": "user", "content": "Refactor architettura websocket"}]
        obs_h = store.observe_turn(msgs_human, explicit_session_id="err-2")
        with caplog.at_level("ERROR"):
            dec_fb = await s1.classify(ChatCompletionRequest(messages=msgs_human), cfg, obs=obs_h)
        assert dec_fb.system1_backend == "regex_fallback"
        assert dec_fb.source == RoutingSource.SYSTEM1_FALLBACK_LOCAL
        status = s1.get_status()
        assert status["system1_backend"] == "regex_fallback"
        assert status["system1_fallback_count"] == 1
        assert status["system1_last_error"] is not None


def test_phase0_benchmark_against_fake_llama_server() -> None:
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(Path("tests/fake_llama_server.py")), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        report = run_phase0(base_url, "qwen4-35b-a3b", budgets=[0, 256, 1024, -1], min_free_ram_gib=0.1)
        assert report["cache_comparison"]["avg_budget_warm_cache_hit"] >= 0.85
        assert report["cache_comparison"]["avg_effort_warm_cache_hit"] == 0.0
        assert report["sidecar_isolation"]["cache_preserved"] is True
        assert report["all_gates_passed"] is True
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_phase3_temperature_scaling_finetune_jsonl_and_gate(tmp_path: Path) -> None:
    # 1. Verifica formato JSONL generato da train_laya compatibile con laya.train.finetune
    seeds = load_seed_examples(Path("seeds/laya_bootstrap_it_en.jsonl"))
    assert len(seeds) >= 30
    out_jsonl = tmp_path / "train.jsonl"
    n_rows, counts = build_finetune_jsonl(seeds, out_jsonl)
    assert n_rows == len(seeds)
    assert counts["effort_level=trivial"] >= 5
    assert counts["effort_level=standard"] >= 5
    assert counts["effort_level=deep"] >= 5
    first = json.loads(out_jsonl.read_text(encoding="utf-8").splitlines()[0])
    assert {"state", "questions", "expected"} <= set(first.keys())
    assert isinstance(first["questions"], dict)

    # 2. Verifica Temperature Scaling offline su probabilità overconfident
    overconfident = [
        ({"trivial": 0.99, "standard": 0.005, "deep": 0.005}, "trivial"),
        ({"trivial": 0.99, "standard": 0.005, "deep": 0.005}, "standard"),  # errore overconfident
        ({"trivial": 0.005, "standard": 0.99, "deep": 0.005}, "standard"),
        ({"trivial": 0.005, "standard": 0.005, "deep": 0.99}, "deep"),
        ({"trivial": 0.005, "standard": 0.005, "deep": 0.99}, "standard"),  # errore overconfident
    ] * 10
    ts = fit_temperature_scalar(overconfident)
    assert ts["t_opt"] > 1.2
    assert ts["nll_after"] < ts["nll_before"]

    # 3. Verifica valutazione Laya vs Baseline Regole + Gate Go/No-Go su DB sintetico
    db_path = tmp_path / "cal.db"
    db = TelemetryDB(str(db_path))
    with db._lock:
        for idx in range(20):
            gold = ("trivial", "standard", "deep")[idx % 3]
            laya_pred = gold  # 100% accuracy
            rule_pred = "standard"  # ~33% accuracy
            scores = json.dumps(
                {
                    "head": "effort_level",
                    "raw_probabilities": {
                        "trivial": 0.9 if gold == "trivial" else 0.05,
                        "standard": 0.9 if gold == "standard" else 0.05,
                        "deep": 0.9 if gold == "deep" else 0.05,
                    },
                }
            )
            db._conn.execute(
                """
                INSERT INTO routing_events (
                    request_id, ts, session_key, decided_tier, executed_tier, mode, source,
                    shadow_active, complexity, baseline_effort, shadow_effort, gold_label,
                    is_manual_override, system1_backend, system1_latency_ms, system1_scores_json,
                    router_latency_ms, consult_latency_ms, prompt_tokens_est, pruned_tokens,
                    vram_switched, had_input_error, reason
                ) VALUES (?, ?, 's', 'worker_fast', 'worker_fast', 'direct', 'unified_rules',
                          1, ?, ?, ?, ?, 1, 'laya', 210.0, ?, 1.0, 0.0, 500, 0, 0, 0, 'test')
                """,
                (f"r-{idx}", time.time(), rule_pred, rule_pred, laya_pred, gold, scores),
            )
        db._conn.commit()
    db.close()

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    res_nogo = evaluate_laya_vs_rules(conn, min_samples=300)
    assert res_nogo["verdict"] == "NO-GO"  # troppo pochi campioni (< 300)
    res_go = evaluate_laya_vs_rules(conn, min_samples=15)
    assert res_go["verdict"] == "GO"
    assert res_go["laya_accuracy"] == 1.0
    assert res_go["accuracy_gain"] > 0.5
    conn.close()


def test_unified_shadow_mode_e2e_preserves_baseline_budget_and_logs_laya(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifica il vero Shadow Mode in UNIFIED tramite app.main: Laya logga ma NON altera il budget inviato."""
    import app.main as main_mod
    from fastapi.testclient import TestClient

    captured_llama: list[dict[str, Any]] = []
    laya_calls = 0

    def transport_handler(request: httpx.Request) -> httpx.Response:
        nonlocal laya_calls
        url = str(request.url)
        body = json.loads(request.content.decode("utf-8"))
        if url.endswith("/predict"):
            laya_calls += 1
            # Laya predice DEEP, mentre la regola Fase 1 predice TRIVIAL -> budget inviato DEVE restare 0!
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "effort_level": {
                            "type": "choice",
                            "choice": "deep",
                            "probabilities": {"trivial": 0.05, "standard": 0.10, "deep": 0.85},
                        }
                    }
                },
            )
        if url.endswith("/chat/completions"):
            captured_llama.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-sh",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "zip combina iterabili"}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 0}},
                    "timings": {"prompt_n": 20, "cache_n": 180, "predicted_per_second": 32.0},
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    cfg = _unified_cfg(system1_enabled=True, shadow_mode=True, laya_endpoint="http://127.0.0.1:8199/predict")
    db_file = tmp_path / "shadow_e2e.db"
    test_db = TelemetryDB(str(db_file))
    test_sessions = SessionStore(cfg.session)

    with TestClient(main_mod.app) as client:
        monkeypatch.setattr(main_mod.cfg_manager, "_config", cfg)
        monkeypatch.setattr(main_mod, "telemetry", test_db)
        monkeypatch.setattr(main_mod, "sessions", test_sessions)
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(transport_handler))
        monkeypatch.setattr(main_mod.system1, "_client", mock_http)
        monkeypatch.setattr(main_mod.proxy, "_client", mock_http)
        monkeypatch.setattr(main_mod.proxy, "_telemetry", test_db)
        monkeypatch.setattr(main_mod.residency, "_client", mock_http)

        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "sysrouter/auto",
                "stream": False,
                "messages": [{"role": "user", "content": "Spiega cosa fa zip in Python"}],
            },
            headers={"X-Session-Id": "shadow-s1"},
        )
        assert resp.status_code == 200
        assert laya_calls == 1
        assert resp.headers["X-SysRouter-Shadow"] == "true"
        assert resp.headers["X-SysRouter-Complexity"] == "trivial"
        assert resp.headers["X-SysRouter-Shadow-Effort"] == "deep"
        assert resp.headers["X-SysRouter-S1-Backend"] == "laya"
        assert resp.headers["X-SysRouter-Thinking-Budget"] == "0"
        assert captured_llama[-1]["thinking_budget_tokens"] == 0
        assert "reasoning_effort" not in captured_llama[-1]

        health = client.get("/health").json()
        assert health["system1_backend"] == "laya"
        assert health["system1_fallback_count"] == 0

    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM routing_events LIMIT 1").fetchone()
    assert row is not None
    assert row["shadow_active"] == 1
    assert row["baseline_effort"] == "trivial"
    assert row["shadow_effort"] == "deep"
    assert row["system1_backend"] == "laya"
    assert row["thinking_budget_tokens"] == 0
    assert row["system1_scores_json"] is not None
    assert "[turn=1 " in (row["probe_snippet"] or "")
    conn.close()


@pytest.mark.asyncio
async def test_audit_hardening_regressions(tmp_path: Path) -> None:
    """Copre tutti i bug individuati nell'audit chirurgico."""
    from app.backends.proxy import StreamMetricsAccumulator
    from app.router.unified_rules import strip_routing_directives
    from scripts.calibrate import analyze, evaluate_holdout_offline
    from scripts.train_laya import split_unique_train_calib

    cfg = _unified_cfg(system1_enabled=False)
    cfg.thinking_budget.trivial_tokens = 256  # simula Fase 0 con trivial > 0
    store = SessionStore(cfg.session)

    # 1. Sidecar forza budget=0 anche se trivial_tokens=256
    req_side = ChatCompletionRequest(messages=[{"role": "user", "content": "Generate a short title for this chat"}], max_tokens=24)
    dec_side = evaluate_tier0(req_side, cfg, store.observe_turn([], "sidecar"))
    assert dec_side is not None and dec_side.thinking_budget_tokens == 0

    # 2. Alias modello IDE non genera Gold Label; direttiva dentro code block viene ignorata
    req_alias = ChatCompletionRequest(model="sysrouter/fast", messages=[{"role": "user", "content": "fai fix"}])
    dec_alias = evaluate_tier0(req_alias, cfg, store.observe_turn(req_alias.messages, explicit_session_id="al-1"))
    assert dec_alias is not None and dec_alias.is_manual_override is False and dec_alias.gold_label is None

    req_code_tag = ChatCompletionRequest(messages=[{"role": "user", "content": "Controlla:\n```python\n@fast\ndef f(): pass\n```"}])
    dec_ct = evaluate_tier0(req_code_tag, cfg, store.observe_turn(req_code_tag.messages, explicit_session_id="ct-1"))
    assert dec_ct is not None and dec_ct.is_manual_override is False

    # 3. Zero target leakage: build_probe strippa @trivial/@deep
    async with httpx.AsyncClient() as _c:
        s1 = System1Classifier(_c)
        probe = s1.build_probe(ChatCompletionRequest(messages=[{"role": "user", "content": "@deep risolvi bug"}]))
        assert "@deep" not in probe
        assert strip_routing_directives("@trivial cosa fa zip?") == "cosa fa zip?"
        assert s1.get_status(enabled=False)["system1_backend"] == "disabled"

    # 4. Regole Fase 1: turni precedenti con 3 file e 2 code block NON mandano in DEEP un successivo "ok rinomina"
    #    e "Cosa fa async in Python?" resta TRIVIAL!
    hist = [
        {"role": "user", "content": "Leggi a.py b.py c.py\n```py\nx=1\n```\n```py\ny=2\n```"},
        {"role": "assistant", "content": "Fatto su a.py b.py c.py"},
        {"role": "user", "content": "ok grazie, procedi"},
    ]
    d_hist = evaluate_tier0(ChatCompletionRequest(messages=hist), cfg, store.observe_turn(hist, explicit_session_id="h-1"))
    assert d_hist is not None and d_hist.complexity == ComplexityClass.TRIVIAL

    q_async = [{"role": "user", "content": "Cosa fa async in Python?"}]
    d_async = evaluate_tier0(ChatCompletionRequest(messages=q_async), cfg, store.observe_turn(q_async, explicit_session_id="h-2"))
    assert d_async is not None and d_async.complexity == ComplexityClass.TRIVIAL

    # 5. StreamMetricsAccumulator: UTF-8 spezzato + usage.completion_tokens senza reasoning_tokens (no falsi overrouted)
    acc = StreamMetricsAccumulator()
    part = f'data: {json.dumps({"choices": [{"delta": {"content": "perché è valido " * 20, "reasoning_content": "r" * 4000}}]}, ensure_ascii=False)}\n\n'.encode("utf-8")
    cut = part.index(b"\xc3\xa9") + 1  # spezza esattamente a metà del carattere 'é'
    acc.feed(part[:cut])
    acc.feed(part[cut:])
    acc.feed(f'data: {json.dumps({"choices": [], "usage": {"completion_tokens": 500}})}\n\n'.encode("utf-8"))
    _, _, _, think_t, out_t, _ = acc.finalize()
    assert think_t is not None and think_t > 1000
    assert out_t is not None and out_t >= 80  # NON 0!

    # 6. TelemetryDB._query_system1_summary: shadow_agreement_rate conta solo shadow_active=1
    db = TelemetryDB(":memory:")
    await db.record_start("r-norm", "s", d_async, 100, False)
    d_sh = d_async.model_copy(update={"shadow_active": True, "baseline_effort": "trivial", "shadow_effort": "trivial"})
    await db.record_start("r-sh", "s", d_sh, 100, False)
    rep = await db.get_calibration_report()
    assert rep["system1_telemetry"]["shadow_turns"] == 1
    assert rep["system1_telemetry"]["shadow_agreement_rate"] == 1.0
    db.close()

    # 7. split_unique_train_calib: zero overlap train/calib anche con gold_weight=3
    raw_ex = [{"state": f"stato {i}", "labels": {"effort_level": ("trivial", "standard", "deep")[i % 3]}, "is_gold": True} for i in range(30)]
    tr, cal, uniq = split_unique_train_calib(raw_ex, calib_frac=0.2, gold_weight=3, seed=7)
    assert uniq == 30
    assert not ({x["state"] for x in tr} & {x["state"] for x in cal})

    # 8. calibrate.py: export su DB legacy senza is_manual_override + evaluate_holdout_offline
    leg_db = tmp_path / "legacy.db"
    c = sqlite3.connect(str(leg_db))
    c.execute(
        "CREATE TABLE routing_events (request_id TEXT, ts REAL, executed_tier TEXT, mode TEXT, complexity TEXT, "
        "router_latency_ms REAL, ttft_ms REAL, next_turn_repeated_error INTEGER, probe_snippet TEXT)"
    )
    c.execute("INSERT INTO routing_events VALUES ('1', 1.0, 'worker_fast', 'direct', 'standard', 1.0, 5.0, 0, 'hello')")
    c.commit()
    c.close()
    out_exp = tmp_path / "exp.jsonl"
    analyze(leg_db, export_jsonl=out_exp)
    assert out_exp.exists() and len(out_exp.read_text(encoding="utf-8").splitlines()) == 1

    class _FakeAgent:
        def predict(self, *, state: str, questions: dict[str, Any]) -> dict[str, Any]:
            if "error_severity" in questions:
                return {"answers": {"error_severity": {"type": "noul", "noul": 0.9}}}
            return {"answers": {"effort_level": {"type": "choice", "choice": "deep", "probabilities": {"trivial": 0.05, "standard": 0.05, "deep": 0.9}}}}

    off = evaluate_holdout_offline(
        [
            {"state": "[human_user] Ristruttura tutto", "labels": {"effort_level": "deep"}},
            {"state": "[tool_output] Deadlock", "labels": {"error_severity": True}},
        ],
        _FakeAgent(),
        min_samples=1,
    )
    assert off["eval_gold_samples"] == 1
    assert off["laya_accuracy"] == 1.0
    assert off["temperature_scaling_error_severity"]["n"] == 1


