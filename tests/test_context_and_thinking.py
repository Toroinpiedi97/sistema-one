from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.backends.proxy import InferenceProxy, _ThinkSSEFilter, _strip_think_tags_text
from app.config import ConfigManager, ThinkingOverrideMode, ThinkingParamMode
from app.router.heuristics import evaluate_tier0
from app.router.consult import ArchitectConsultant
from app.router.pruner import MonotonicContextPruner
from app.schemas import ChatCompletionRequest, ComplexityClass, RouteDecision, RoutingSource, TierName
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB
from scripts.control import create_control_app

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_live_ring_context_meter_thresholds_and_sidecar_exclusion() -> None:
    ring = LiveTelemetryRing(maxlen=16, context_limit=32768, thinking_override="auto")
    snap0 = ring.snapshot()
    assert snap0["context_status"] == "unknown"
    assert snap0["context_used_tokens"] is None
    assert snap0["thinking_override"] == "auto"

    # Turno normale al 50% -> ok
    ring.request_started()
    ring.request_finished(
        request_id="req10001",
        outcome="ok",
        tier="worker_fast",
        decode_tps=45.0,
        ttft_ms=120.0,
        cache_hit_ratio=0.8,
        prompt_tokens=3276,
        cache_tokens=13108,
        is_sidecar=False,
        thinking_enabled=False,
        complexity="standard",
    )
    snap1 = ring.snapshot()
    assert snap1["context_used_tokens"] == 16384
    assert snap1["context_pct"] == 50.0
    assert snap1["context_status"] == "ok"
    assert snap1["last_thinking_enabled"] is False
    assert snap1["thinking_on_ratio"] == 0.0

    # Turno al 75% (prompt + cache + predicted_tokens) -> warn (soglia 70%)
    ring.request_started()
    ring.request_finished(
        request_id="req10002",
        outcome="ok",
        tier="worker_fast",
        decode_tps=40.0,
        prompt_tokens=3576,
        cache_tokens=20000,
        predicted_tokens=1000,
        is_sidecar=False,
        thinking_enabled=True,
        complexity="worker_think",
    )
    snap2 = ring.snapshot()
    assert snap2["context_used_tokens"] == 24576
    assert snap2["context_pct"] == 75.0
    assert snap2["context_status"] == "warn"
    assert snap2["thinking_on_ratio"] == 0.5

    # Turno sidecar piccolo NON deve sovrascrivere il contatore contesto della chat reale
    ring.request_started()
    ring.request_finished(
        request_id="sidecar1",
        outcome="ok",
        tier="worker_fast",
        decode_tps=60.0,
        prompt_tokens=40,
        cache_tokens=0,
        is_sidecar=True,
        thinking_enabled=False,
    )
    snap3 = ring.snapshot()
    assert snap3["context_used_tokens"] == 24576
    assert snap3["context_status"] == "warn"

    # Turno al 88% -> critical (soglia 85%)
    ring.request_started()
    ring.request_finished(
        request_id="req10003",
        outcome="ok",
        tier="worker_fast",
        decode_tps=38.0,
        prompt_tokens=2836,
        cache_tokens=26000,
        is_sidecar=False,
        thinking_enabled=True,
    )
    snap4 = ring.snapshot()
    assert snap4["context_pct"] == 88.0
    assert snap4["context_status"] == "critical"


def test_adaptive_thinking_decisions_and_live_override() -> None:
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    sessions = SessionStore(cfg.session)

    # 1a. Domanda triviale breve -> TRIVIAL, thinking_budget_tokens=0 (OFF), nessun troncamento max_tokens
    req_trivial = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "Spiega cosa fa zip in Python"}],
    )
    obs_triv = sessions.observe_turn(req_trivial.messages, explicit_session_id="s-triv")
    dec_triv = evaluate_tier0(req_trivial, cfg, obs_triv, thinking_override=ThinkingOverrideMode.AUTO)
    assert dec_triv is not None
    assert dec_triv.complexity == ComplexityClass.TRIVIAL
    assert dec_triv.thinking_enabled is False
    assert dec_triv.thinking_budget_tokens == 0
    assert dec_triv.max_tokens_cap is None

    # 1b. Domanda coding standard -> STANDARD, budget finito (1024), nessun troncamento max_tokens
    req_simple = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "Aggiungi un print nella funzione foo"}],
    )
    obs = sessions.observe_turn(req_simple.messages, explicit_session_id="s-simple")
    dec = evaluate_tier0(req_simple, cfg, obs, thinking_override=ThinkingOverrideMode.AUTO)
    assert dec is not None
    assert dec.complexity == ComplexityClass.STANDARD
    assert dec.thinking_enabled is True
    assert dec.thinking_budget_tokens == 1024
    assert dec.max_tokens_cap is None

    # 2. Keyword architettura/debug -> DEEP, budget illimitato (-1)
    req_kw = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "Analizza la race condition nel worker"}],
    )
    obs_kw = sessions.observe_turn(req_kw.messages, explicit_session_id="s-kw")
    dec_kw = evaluate_tier0(req_kw, cfg, obs_kw, thinking_override=ThinkingOverrideMode.AUTO)
    assert dec_kw is not None
    assert dec_kw.complexity == ComplexityClass.DEEP
    assert dec_kw.thinking_enabled is True
    assert dec_kw.thinking_budget_tokens == -1

    # 3. Primo errore in tool output -> budget attivo (STANDARD o DEEP)
    req_err = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[
            {"role": "user", "content": "Esegui pytest"},
            {"role": "tool", "content": "Traceback (most recent call last):\nAssertionError: boom\nExit code: 1"},
        ],
    )
    obs_err = sessions.observe_turn(req_err.messages, explicit_session_id="s-err")
    assert obs_err.latest_error_sig is not None
    dec_err = evaluate_tier0(req_err, cfg, obs_err, thinking_override=ThinkingOverrideMode.AUTO)
    assert dec_err is not None
    assert dec_err.complexity in (ComplexityClass.STANDARD, ComplexityClass.DEEP)
    assert dec_err.thinking_enabled is True

    # 4. Tool output pulito -> STANDARD, budget finito (1024)
    req_clean = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[
            {"role": "user", "content": "Leggi main.py"},
            {"role": "tool", "content": "File letto correttamente: 42 righe"},
        ],
    )
    obs_clean = sessions.observe_turn(req_clean.messages, explicit_session_id="s-clean")
    dec_clean = evaluate_tier0(req_clean, cfg, obs_clean, thinking_override=ThinkingOverrideMode.AUTO)
    assert dec_clean is not None
    assert dec_clean.complexity == ComplexityClass.STANDARD
    assert dec_clean.thinking_budget_tokens == 1024

    # 5. Override per-messaggio @deep e @fast in AUTO
    req_deep = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "@deep controlla questo"}],
    )
    dec_deep = evaluate_tier0(req_deep, cfg, sessions.observe_turn(req_deep.messages, "s-deep"))
    assert dec_deep is not None and dec_deep.thinking_enabled is True and dec_deep.thinking_budget_tokens == -1

    req_fast = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "@fast fai il refactor"}],
    )
    dec_fast = evaluate_tier0(req_fast, cfg, sessions.observe_turn(req_fast.messages, "s-fast"))
    assert dec_fast is not None and dec_fast.thinking_enabled is False and dec_fast.thinking_budget_tokens == 0

    # 6. Toggle utente manuale: ON forza True e budget != 0 anche su domanda triviale (ma MAI sui sidecar!)
    dec_forced_on = evaluate_tier0(req_trivial, cfg, obs_triv, thinking_override=ThinkingOverrideMode.ON)
    assert dec_forced_on is not None and dec_forced_on.thinking_enabled is True
    assert dec_forced_on.thinking_budget_tokens != 0

    req_sidecar = ChatCompletionRequest(
        model="sysrouter/auto",
        messages=[{"role": "user", "content": "Generate a concise 3-word title for this chat"}],
        max_tokens=20,
    )
    dec_sidecar = evaluate_tier0(
        req_sidecar,
        cfg,
        sessions.observe_turn([], "sidecar"),
        thinking_override=ThinkingOverrideMode.ON,
    )
    assert dec_sidecar is not None
    assert dec_sidecar.source == RoutingSource.SIDECAR_BYPASS
    assert dec_sidecar.thinking_enabled is False
    assert dec_sidecar.thinking_budget_tokens == 0

    # 7. Toggle utente manuale: OFF forza False e budget=0 sui turni normali/keyword/errori,
    # mentre i comandi per-messaggio (@deep/@fast o alias) hanno precedenza sul toggle globale
    dec_forced_off_kw = evaluate_tier0(req_kw, cfg, obs_kw, thinking_override=ThinkingOverrideMode.OFF)
    assert dec_forced_off_kw is not None and dec_forced_off_kw.thinking_enabled is False
    assert dec_forced_off_kw.thinking_budget_tokens == 0

    dec_deep_in_off = evaluate_tier0(req_deep, cfg, obs, thinking_override=ThinkingOverrideMode.OFF)
    assert dec_deep_in_off is not None and dec_deep_in_off.thinking_enabled is True
    assert dec_deep_in_off.thinking_budget_tokens == -1

    dec_fast_in_on = evaluate_tier0(req_fast, cfg, obs, thinking_override=ThinkingOverrideMode.ON)
    assert dec_fast_in_on is not None and dec_fast_in_on.thinking_enabled is False
    assert dec_fast_in_on.thinking_budget_tokens == 0


def test_strip_think_text_and_sse_split_chunks() -> None:
    assert _strip_think_tags_text("<think>bozza interna\n123</think>\nRisposta pulita") == "Risposta pulita"
    assert _strip_think_tags_text("if a < b and c > d: ok") == "if a < b and c > d: ok"

    flt = _ThinkSSEFilter()
    chunks = [
        b'data: {"id":"1","choices":[{"index":0,"delta":{"reasoning_content":"ragionamento segreto"},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"<th"},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"ink>segreto interno</thi"},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"nk>  Ciao "},"finish_reason":null}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"mondo <3"},"finish_reason":"stop"}],"timings":{"prompt_n":100,"cache_n":900,"predicted_n":42,"predicted_per_second":55.0}}\n\n',
        b"data: [DONE]\n\n",
    ]
    out = b"".join(flt.process_chunk(c) for c in chunks) + flt.finalize()
    text = out.decode("utf-8")
    assert "ragionamento segreto" not in text
    assert "reasoning_content" not in text
    assert "segreto interno" not in text
    assert "<think>" not in text
    assert "Ciao " in text
    assert "mondo <3" in text
    assert '"predicted_per_second": 55.0' in text or '"predicted_per_second":55.0' in text
    assert "data: [DONE]" in text


@pytest.mark.asyncio
async def test_proxy_chat_template_kwargs_fallback_and_strip_think(tmp_path: Path) -> None:
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    cfg.tiers[TierName.WORKER_FAST].thinking_param_mode = ThinkingParamMode.LLAMA_CHAT_TEMPLATE_KWARGS
    seen_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, text="unsupported chat_template_kwargs")
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "ragionamento nascosto",
                            "content": "<think>spurio</think>OK!",
                        },
                    }
                ],
                "timings": {"prompt_n": 1000, "cache_n": 26500, "predicted_n": 500, "predicted_per_second": 48.5},
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        ring = LiveTelemetryRing(maxlen=8, context_limit=32768)
        tel = TelemetryDB(str(tmp_path / "tel.db"))
        proxy = InferenceProxy(
            client,
            ResidencyManager(client),
            MonotonicContextPruner(),
            ArchitectConsultant(client),
            tel,
            live_ring=ring,
        )
        req = ChatCompletionRequest(
            model="sysrouter/auto",
            messages=[{"role": "user", "content": "Ciao"}],
            stream=False,
        )
        dec = RouteDecision(
            decided_tier=TierName.WORKER_FAST,
            executed_tier=TierName.WORKER_FAST,
            source=RoutingSource.HEURISTIC_FASTPATH,
            reason="test",
            router_latency_ms=0.2,
            thinking_enabled=False,
            complexity=ComplexityClass.STANDARD,
        )
        resp = await proxy.execute("req-abc123", "sess1", req, dec, cfg, 1000, False)
        assert resp.status_code == 200
        # 1a chiamata aveva chat_template_kwargs -> 400 -> retry senza chat_template_kwargs
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert "chat_template_kwargs" not in seen_payloads[1]
        assert proxy._chat_template_kwargs_supported is False
        # <think> spurio + reasoning_content ripuliti quando thinking=False
        parsed = json.loads(resp.body.decode("utf-8"))
        assert parsed["choices"][0]["message"]["content"] == "OK!"
        assert "reasoning_content" not in parsed["choices"][0]["message"]
        # Header contesto reale (prompt_n + cache_n + predicted_n = 28000) + anello aggiornato (>85% critical)
        assert resp.headers["X-SysRouter-Context-Used"] == "28000"
        assert float(resp.headers["X-SysRouter-Context-Pct"]) == 85.4
        snap = ring.snapshot()
        assert snap["context_status"] == "critical"
        assert snap["last_thinking_enabled"] is False
        tel.close()


def test_control_webui_thinking_toggle_endpoint_and_csrf() -> None:
    calls: list[str] = []
    fake_state = {
        "engine_running": True,
        "router_base_url": "http://127.0.0.1:4000",
        "runtime_dir": "/tmp/rt",
        "active_variant": "iq4_xs",
        "active_variant_installed": True,
        "installed_variants": ["iq4_xs"],
        "variants": [],
        "ram_free_gib": 20.0,
        "ram_total_gib": 32.0,
        "engine_url": "http://127.0.0.1:4000/v1",
        "model_name": "sysrouter/auto",
        "live_telemetry": {"thinking_override": "auto", "context_used_tokens": 12000, "context_limit_tokens": 32768},
    }

    def fake_setter(mode: str, _state: dict[str, Any]) -> dict[str, Any]:
        calls.append(mode)
        fake_state["live_telemetry"]["thinking_override"] = mode
        return {"mode": mode}

    app = create_control_app(
        state_provider=lambda: fake_state,
        thinking_setter=fake_setter,
        ui_token="tok-test-123",
    )
    client = TestClient(app, base_url="http://127.0.0.1:4040")

    # Senza token -> 403
    r_unauth = client.post("/api/thinking", json={"mode": "off"})
    assert r_unauth.status_code == 403

    # Con token valido -> 200
    r_ok = client.post(
        "/api/thinking",
        json={"mode": "on"},
        headers={"X-Omen-Token": "tok-test-123", "Origin": "http://127.0.0.1:4040"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["mode"] == "on"
    assert calls == ["on"]

    # Valore invalido -> 400
    r_bad = client.post(
        "/api/thinking",
        json={"mode": "turbo"},
        headers={"X-Omen-Token": "tok-test-123", "Origin": "http://127.0.0.1:4040"},
    )
    assert r_bad.status_code == 400


def test_router_admin_thinking_endpoint_and_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    import app.main as main_mod

    monkeypatch.setenv("SYSROUTER_ADMIN_TOKEN", "adm-secret-xyz")
    prev_mode = main_mod.live_ring.get_thinking_override()
    try:
        client = TestClient(main_mod.app)
        # Protetto da require_admin_auth
        assert client.get("/v1/admin/thinking").status_code == 401
        assert client.post("/v1/admin/thinking", json={"mode": "on"}).status_code == 401

        hdr = {"Authorization": "Bearer adm-secret-xyz"}
        r_on = client.post("/v1/admin/thinking", json={"mode": "on"}, headers=hdr)
        assert r_on.status_code == 200
        assert r_on.json()["mode"] == "on"

        r_get = client.get("/v1/admin/thinking", headers=hdr)
        assert r_get.status_code == 200
        assert r_get.json()["mode"] == "on"

        r_off = client.post("/v1/admin/thinking", json={"mode": "off"}, headers=hdr)
        assert r_off.status_code == 200
        assert r_off.json()["mode"] == "off"

        r_auto = client.post("/v1/admin/thinking", json={"mode": "auto"}, headers=hdr)
        assert r_auto.status_code == 200
        assert r_auto.json()["mode"] == "auto"
    finally:
        main_mod.live_ring.set_thinking_override(prev_mode)

