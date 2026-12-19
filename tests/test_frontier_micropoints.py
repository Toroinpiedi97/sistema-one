from __future__ import annotations

import asyncio
import copy
import json
import sqlite3
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.backends.disconnect_guard import (
    iter_bytes_with_disconnect_guard,
    send_with_disconnect_guard,
)
from app.backends.proxy import InferenceProxy
from app.backends.registry import load_backend_spec
from app.backends.spec import (
    BackendSpec,
    ReasoningIntent,
    ReasoningMode,
    ReasoningSpec,
    apply_effective_reasoning,
    resolve_effective_reasoning,
    sanitize_history_thinking,
)
from app.backends.sse_normalizer import (
    ThinkSSEFilter,
    ThinkTextFilter,
    strip_think_tags_text,
)
from app.config import ConfigManager
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.pruner import MonotonicContextPruner
from app.schemas import (
    ChatCompletionRequest,
    ComplexityClass,
    ExecutionMode,
    RouteDecision,
    RoutingSource,
    TierName,
)
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS_DIR = _REPO_ROOT / "backends"


def _extract_sse_visible_and_events(raw_sse: bytes) -> tuple[str, list[dict[str, Any]], bool]:
    text = raw_sse.decode("utf-8")
    parts: list[str] = []
    frames: list[dict[str, Any]] = []
    saw_done = False
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if payload == "[DONE]":
            saw_done = True
            continue
        assert not saw_done, "Nessun frame JSON può essere emesso dopo data: [DONE]"
        obj = json.loads(payload)
        frames.append(obj)
        ch0 = obj["choices"][0]
        content = (ch0.get("delta") or {}).get("content")
        if isinstance(content, str) and content:
            parts.append(content)
    # Verifica invariante: nessun content dopo un frame con finish_reason != None
    seen_finish = False
    for frame in frames:
        ch0 = frame["choices"][0]
        content = (ch0.get("delta") or {}).get("content")
        if seen_finish:
            assert not content, f"Content emesso dopo finish_reason: {frame}"
        if ch0.get("finish_reason") is not None:
            seen_finish = True
    return "".join(parts), frames, saw_done


# ---------------------------------------------------------------------------
# Micro-Punto A: Automa di Mealy <think> & Invariante Homomorphism su Chunk Split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_text", "implicit_open", "expected"),
    [
        # 1. Blocchi multipli concatenati + UTF-8 multi-byte
        (
            "  <think>primo pensiero 🚀</think>\n  <think>secondo è qui</think>\n\nRisposta visibile!",
            False,
            "Risposta visibile!",
        ),
        # 2. Menzione letterale di `</think>`, "</think>", '</think>' e \"</think>\" DENTRO <think>
        (
            '<think>Controllo `</think>`, "</think>", \'</think>\' e \\"</think>\\" nel parser</think>\nEcco la patch',
            False,
            "Ecco la patch",
        ),
        # 3. Fence ```python rimasto aperto in <think> per taglio budget + </think> forzato dal sampler
        (
            "<think>Provo codice:\n```python\ndef f():\n    pass\nOK, enough.\n</think>\nFunzione pronta",
            False,
            "Funzione pronta",
        ),
        # 4. Tag </think> orfano iniziale (prompt template con <think>\n prefillato + budget=0)
        (
            "\n  </think>\n\nRisposta immediata",
            False,
            "Risposta immediata",
        ),
        # 5. Modalità implicit_open_think=True (pensiero iniziale senza <think> esplicito)
        (
            "Ragionamento implicito con `</think>` citato</think>\nRisultato 42",
            True,
            "Risultato 42",
        ),
        # 6. Indentazione iniziale + tag HTML `<div` che condivide il prefisso `<` con `<think>`
        (
            "    <div>Ciao</div>",
            False,
            "    <div>Ciao</div>",
        ),
        # 7. Risposta visibile brevissima con `<` o `<3` (flush prima di finish_reason / EOF)
        (
            "<",
            False,
            "<",
        ),
        (
            "<think>breve</think><3",
            False,
            "<3",
        ),
        # 8. Codice visibile contenente <think>...</think> dopo testo visibile
        (
            "Esempio:\n```xml\n<think>demo</think>\n```",
            False,
            "Esempio:\n```xml\n<think>demo</think>\n```",
        ),
    ],
)
def test_think_mealy_automaton_chunk_split_homomorphism(
    raw_text: str,
    implicit_open: bool,
    expected: str,
) -> None:
    # 1. Verifica testo diretto su tutti gli stride (1 char, 2, 3, 5, 11, intero)
    for step in (1, 2, 3, 5, 11, max(1, len(raw_text))):
        flt = ThinkTextFilter(
            preserve_horizontal_indent=(raw_text.startswith("    <div")),
            implicit_open_think=implicit_open,
        )
        pieces = [flt.feed(raw_text[i : i + step]) for i in range(0, len(raw_text), step)]
        pieces.append(flt.flush())
        assert "".join(pieces) == expected, f"Mismatch text filter con step={step}"

    if not raw_text.startswith("    <div"):
        assert strip_think_tags_text(raw_text, implicit_open_think=implicit_open) == expected

    # 2. Verifica stream SSE frammentato a livello di singoli byte UTF-8 (stride 1, 3, 7, 19 byte)
    if not raw_text.startswith("    <div"):
        sse_events = [
            {"id": "c1", "choices": [{"index": 0, "delta": {"role": "assistant", "content": raw_text[:4]}}]},
            {"id": "c1", "choices": [{"index": 0, "delta": {"content": raw_text[4:]}}]},
            {"id": "c1", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        sse_bytes = (
            "".join(f"data: {json.dumps(ev, ensure_ascii=False)}\r\n\r\n" for ev in sse_events)
            + "data: [DONE]\r\n\r\n"
        ).encode("utf-8")

        for byte_stride in (1, 3, 7, 19, len(sse_bytes)):
            sse_flt = ThinkSSEFilter(implicit_open_think=implicit_open)
            out = bytearray()
            for pos in range(0, len(sse_bytes), byte_stride):
                out.extend(sse_flt.process_chunk(sse_bytes[pos : pos + byte_stride]))
            out.extend(sse_flt.finalize())
            visible, frames, saw_done = _extract_sse_visible_and_events(bytes(out))
            assert saw_done is True
            assert visible == expected, f"Mismatch SSE byte_stride={byte_stride}"
            assert frames[0]["choices"][0]["delta"].get("role") == "assistant"


def test_history_sanitizer_qwen4_template_parity_with_inline_close_and_double_newlines() -> None:
    history = [
        {"role": "user", "content": "Fix parser"},
        {
            "role": "assistant",
            "content": "<think>Il bug è su `</think>` e \"</think>\"</think>\r\n\r\n    def parse():\n        return True",
            "reasoning_content": "trace",
        },
        {"role": "user", "content": "Ora testa il tool"},
        {
            "role": "assistant",
            "content": "<think>Loop tool attivo con `</think>`</think>\nChiamo pytest",
            "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "run", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "t1", "content": "88 passed"},
    ]
    frozen_copy = copy.deepcopy(history)
    cleaned = sanitize_history_thinking(history)

    assert history == frozen_copy
    # Entrambi i \r\n rimossi (come .lstrip('\n') del template Qwen4), indentazione '    def' intatta
    assert cleaned[1]["content"] == "    def parse():\n        return True"
    assert "reasoning_content" not in cleaned[1]
    # Loop tool post-ultimo user preservato intatto
    assert cleaned[3]["content"] == history[3]["content"]


# ---------------------------------------------------------------------------
# Micro-Punto B: Full-Duplex Ownership-Safe Disconnect Guard & Concurrency Races
# ---------------------------------------------------------------------------


def test_duplex_stream_stalled_upstream_cancels_and_closes_in_owner_task() -> None:
    disconnected = False
    aclose_owner_task: str | None = None
    producer_task_name: str | None = None

    class _StallingAiter:
        def __aiter__(self) -> _StallingAiter:
            return self

        async def __anext__(self) -> bytes:
            nonlocal producer_task_name
            curr = asyncio.current_task()
            if producer_task_name is None:
                producer_task_name = curr.get_name() if curr else "unknown"
                return b'data: {"choices":[{"index":0,"delta":{"content":"ciao"}}]}\n\n'
            await asyncio.sleep(10.0)
            return b"never"

        async def aclose(self) -> None:
            nonlocal aclose_owner_task
            curr = asyncio.current_task()
            aclose_owner_task = curr.get_name() if curr else "unknown"

    async def _is_disc() -> bool:
        return disconnected

    async def _run() -> None:
        nonlocal disconnected
        received: list[bytes] = []

        async def _flip() -> None:
            nonlocal disconnected
            await asyncio.sleep(0.06)
            disconnected = True

        t0 = time.perf_counter()
        flipper = asyncio.create_task(_flip())
        try:
            with pytest.raises(asyncio.CancelledError):
                async for chunk in iter_bytes_with_disconnect_guard(
                    _StallingAiter(), _is_disc, poll_interval_s=0.02
                ):
                    received.append(chunk)
        finally:
            await flipper
        elapsed = time.perf_counter() - t0
        assert elapsed < 0.6
        assert len(received) == 1
        assert producer_task_name is not None
        assert aclose_owner_task == producer_task_name

    asyncio.run(_run())


def test_duplex_stream_full_queue_backpressure_disconnect_no_deadlock() -> None:
    disconnected = False
    closed = False

    async def _fast_infinite_source() -> AsyncIterator[bytes]:
        nonlocal closed
        try:
            idx = 0
            while True:
                idx += 1
                yield f"chunk-{idx}".encode()
        finally:
            closed = True

    async def _is_disc() -> bool:
        return disconnected

    async def _run() -> None:
        nonlocal disconnected
        gen = iter_bytes_with_disconnect_guard(
            _fast_infinite_source(),
            _is_disc,
            poll_interval_s=0.02,
            queue_maxsize=2,
        )
        first = await gen.__anext__()
        assert first == b"chunk-1"
        # Lascia riempire la coda limitata (producer bloccato su queue.put) e poi disconnetti il client
        await asyncio.sleep(0.03)
        disconnected = True
        await asyncio.sleep(0.05)
        with pytest.raises(asyncio.CancelledError):
            while True:
                await gen.__anext__()
        assert closed is True

    asyncio.run(_run())


def test_prefill_simultaneous_completion_and_ctk_400_disconnect_races(tmp_path: Path) -> None:
    # 1. Completamento simultaneo alla cancellazione -> Response chiusa (zero socket leak)
    resp_closed = False

    class _TrackedStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b"{}"

        async def aclose(self) -> None:
            nonlocal resp_closed
            resp_closed = True

    async def _handler(_req: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.04)
        return httpx.Response(200, stream=_TrackedStream())

    async def _run_prefill_race() -> None:
        calls = 0

        async def _disc_on_second_poll() -> bool:
            nonlocal calls
            calls += 1
            if calls >= 2:
                await asyncio.sleep(0.03)  # lascia completare send_task nello stesso tick
                return True
            return False

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            req = client.build_request("POST", "http://127.0.0.1:8081/v1/chat/completions", json={})
            with pytest.raises(asyncio.CancelledError):
                await send_with_disconnect_guard(
                    client,
                    req,
                    stream=True,
                    is_disconnected=_disc_on_second_poll,
                    poll_interval_s=0.02,
                )
        assert resp_closed is True

    asyncio.run(_run_prefill_race())

    # 2. #33743 HTTP 400 + disconnect prima del retry -> nessun secondo POST inviato
    # 3. StreamingResponse mai iterata -> BackgroundTask(_ensure_closed) rilascia tutte le risorse
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current

    class _FakeKeepAwake:
        def __init__(self) -> None:
            self.active = 0

        def acquire(self) -> None:
            self.active += 1

        def release(self) -> None:
            self.active -= 1

    async def _run_ctk_and_unconsumed() -> None:
        post_calls = 0
        disc_now = False

        def _ctk_400_handler(request: httpx.Request) -> httpx.Response:
            nonlocal post_calls, disc_now
            post_calls += 1
            body = json.loads(request.content.decode("utf-8"))
            if "chat_template_kwargs" in body:
                disc_now = True
                return httpx.Response(400, text="unsupported chat_template_kwargs")
            return httpx.Response(200, text='data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')

        async def _is_disc() -> bool:
            return disc_now

        tel = TelemetryDB(str(tmp_path / "race_tel.db"))
        ka = _FakeKeepAwake()
        ring = LiveTelemetryRing()
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ctk_400_handler)) as client:
            residency = ResidencyManager(client)
            proxy = InferenceProxy(
                client,
                residency,
                MonotonicContextPruner(),
                ArchitectConsultant(client),
                tel,
                live_ring=ring,
                keep_awake=ka,  # type: ignore[arg-type]
            )
            ctk_spec = BackendSpec(
                name="ctk_eng",
                binary_name="ctk",
                reasoning=ReasoningSpec(mode=ReasoningMode.CHAT_TEMPLATE_KWARGS),
            )
            dec = RouteDecision(
                decided_tier=TierName.WORKER_FAST,
                executed_tier=TierName.WORKER_FAST,
                mode=ExecutionMode.DIRECT,
                source=RoutingSource.UNIFIED_RULES,
                complexity=ComplexityClass.TRIVIAL,
                thinking_enabled=False,
                router_latency_ms=0.1,
                reason="ctk-race",
            )
            req = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], stream=False)
            with pytest.raises(asyncio.CancelledError):
                await proxy.execute(
                    "req-ctk-race",
                    "s1",
                    req,
                    dec,
                    cfg,
                    10,
                    False,
                    backend_spec=ctk_spec,
                    is_disconnected=_is_disc,
                )
            assert post_calls == 1
            assert ka.active == 0
            assert ring.snapshot()["active_requests"] == 0

            # Ora testa StreamingResponse creata ma MAI iterata (chiusa solo via BackgroundTask)
            disc_now = False
            dual_cfg = cfg.model_copy(update={"routing_mode": ConfigManager(_REPO_ROOT / "profiles/config.local.yaml").current.routing_mode})
            basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)
            req_stream = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], stream=True)
            stream_resp = await proxy.execute(
                "req-unstarted",
                "s1",
                req_stream,
                dec,
                dual_cfg,
                10,
                False,
                backend_spec=basalt,
            )
            assert ka.active == 1
            assert residency._active_users == 1
            assert ring.snapshot()["active_requests"] == 1
            assert stream_resp.background is not None
            await stream_resp.background()
            assert ka.active == 0
            assert residency._active_users == 0
            assert ring.snapshot()["active_requests"] == 0

        with sqlite3.connect(tmp_path / "race_tel.db") as conn:
            st1 = conn.execute(
                "SELECT outcome_status FROM routing_events WHERE request_id='req-ctk-race'"
            ).fetchone()
            st2 = conn.execute(
                "SELECT outcome_status FROM routing_events WHERE request_id='req-unstarted'"
            ).fetchone()
        assert st1 == ("client_cancelled",)
        assert st2 == ("client_cancelled",)
        tel.close()

    asyncio.run(_run_ctk_and_unconsumed())


# ---------------------------------------------------------------------------
# Micro-Punto C: Algebra Unificata EffectiveReasoning (Reticolo 360 Stati + Coerenza E2E)
# ---------------------------------------------------------------------------


def test_effective_reasoning_full_lattice_dominance_and_idempotence() -> None:
    basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)
    llamacpp = load_backend_spec("llamacpp", backends_dir=_BACKENDS_DIR)
    effort_spec = BackendSpec(
        name="eff_eng",
        binary_name="eff",
        reasoning=ReasoningSpec(
            mode=ReasoningMode.REASONING_EFFORT,
            levels={"trivial": "none", "standard": "low", "worker_think": "medium", "deep": "high"},
            unlimited_value="high",
            disabled_value="none",
            sidecar={"reasoning_effort": "none"},
        ),
    )
    ollama_spec = BackendSpec(
        name="oll_eng",
        binary_name="ollama",
        reasoning=ReasoningSpec(mode=ReasoningMode.OLLAMA_THINK, sidecar={"think": False}),
    )
    ctk_spec = BackendSpec(
        name="ctk_eng",
        binary_name="llama-server",
        reasoning=ReasoningSpec(
            mode=ReasoningMode.CHAT_TEMPLATE_KWARGS,
            sidecar={"chat_template_kwargs": {"enable_thinking": False}},
        ),
    )
    none_spec = BackendSpec(name="none_eng", binary_name="raw", reasoning=ReasoningSpec(mode=ReasoningMode.NONE))
    specs = (basalt, llamacpp, effort_spec, ollama_spec, ctk_spec, none_spec)

    sources = (
        RoutingSource.SIDECAR_BYPASS,
        RoutingSource.MANUAL_OVERRIDE,
        RoutingSource.UNIFIED_RULES,
        RoutingSource.SYSTEM1_LAYA,
        RoutingSource.HEURISTIC_FASTPATH,
    )
    overrides = ("auto", "on", "off")

    for spec in specs:
        for src in sources:
            for comp in ComplexityClass:
                base_think = comp in (ComplexityClass.WORKER_THINK, ComplexityClass.DEEP)
                dec = RouteDecision(
                    decided_tier=TierName.WORKER_FAST,
                    executed_tier=TierName.WORKER_FAST,
                    mode=ExecutionMode.DIRECT,
                    source=src,
                    complexity=comp,
                    thinking_enabled=base_think,
                    router_latency_ms=0.1,
                    reason="lattice",
                )
                by_override = {
                    ov: resolve_effective_reasoning(dec, spec, thinking_override=ov) for ov in overrides
                }

                # Invariante P1: SIDECAR domina sempre qualunque complexity e qualunque live override
                if src == RoutingSource.SIDECAR_BYPASS:
                    assert by_override["auto"] == by_override["on"] == by_override["off"]
                    assert by_override["auto"].intent == ReasoningIntent.SIDECAR
                    assert by_override["auto"].thinking_enabled is False

                # Invariante P2: MANUAL_OVERRIDE (@deep/@std/@fast) domina sempre il toggle live ON/OFF
                elif src == RoutingSource.MANUAL_OVERRIDE:
                    assert by_override["auto"] == by_override["on"] == by_override["off"]
                    assert by_override["auto"].intent == ReasoningIntent.MANUAL_DIRECTIVE

                # Invariante P3: sui turni di policy normale, ON -> True e OFF -> False
                else:
                    assert by_override["off"].intent == ReasoningIntent.LIVE_FORCE_OFF
                    assert by_override["off"].thinking_enabled is False
                    assert by_override["on"].intent == ReasoningIntent.LIVE_FORCE_ON
                    assert by_override["on"].thinking_enabled is True

                # Invariante di Idempotenza e Pulizia Chiavi Conflittuali
                for eff in by_override.values():
                    dirty_payload: dict[str, Any] = {
                        "messages": [],
                        "reasoning_effort": "bogus",
                        "reasoning_budget_tokens": 99999,
                        "thinking_budget_tokens": 99999,
                        "think": True,
                        "chat_template_kwargs": {"custom": 1, "enable_thinking": True},
                    }
                    apply_effective_reasoning(dirty_payload, eff, spec)
                    snap_once = copy.deepcopy(dirty_payload)
                    apply_effective_reasoning(dirty_payload, eff, spec)
                    assert dirty_payload == snap_once

                    if spec.reasoning.mode == ReasoningMode.REASONING_BUDGET_TOKENS and eff.intent != ReasoningIntent.SIDECAR:
                        assert "thinking_budget_tokens" not in dirty_payload
                        assert "think" not in dirty_payload
                    if spec.reasoning.mode == ReasoningMode.THINKING_BUDGET_TOKENS:
                        assert "reasoning_budget_tokens" not in dirty_payload
                        assert "reasoning_effort" not in dirty_payload


def test_e2e_basalt_directive_dominance_and_telemetry_coherence(tmp_path: Path) -> None:
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)
    store = SessionStore(cfg.session)
    ring = LiveTelemetryRing(thinking_override="off")  # Toggle globale su OFF!
    tel = TelemetryDB(str(tmp_path / "coherence.db"))
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "<think>t</think>OK"}}]},
        )

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
            proxy = InferenceProxy(
                client,
                ResidencyManager(client),
                MonotonicContextPruner(),
                ArchitectConsultant(client),
                tel,
                live_ring=ring,
            )
            # 1. @deep deve VINCERE anche con live_ring impostato su "off"!
            req_deep = ChatCompletionRequest(messages=[{"role": "user", "content": "@deep analizza deadlock"}])
            dec_deep = evaluate_tier0(req_deep, cfg, store.observe_turn(req_deep.messages, "s-b"), thinking_override="off")
            assert dec_deep is not None
            resp_deep = await proxy.execute("req-basalt-deep", "s-b", req_deep, dec_deep, cfg, 50, False, backend_spec=basalt)

            assert captured[-1]["reasoning_effort"] == "high"
            assert captured[-1]["reasoning_budget_tokens"] == 0
            assert resp_deep.headers["X-SysRouter-Thinking"] == "true"
            assert resp_deep.headers["X-SysRouter-Thinking-Budget"] == "0"
            # Con thinking=true il blocco <think> NON viene strippato
            assert json.loads(resp_deep.body.decode())["choices"][0]["message"]["content"] == "<think>t</think>OK"

            # 2. Domanda normale con live_ring="off" -> budget Basalt=64, thinking=false, <think> strippato
            req_norm = ChatCompletionRequest(messages=[{"role": "user", "content": "Scrivi una funzione Python"}])
            dec_norm = evaluate_tier0(req_norm, cfg, store.observe_turn(req_norm.messages, "s-b2"), thinking_override="off")
            assert dec_norm is not None
            resp_norm = await proxy.execute("req-basalt-off", "s-b2", req_norm, dec_norm, cfg, 50, False, backend_spec=basalt)

            assert captured[-1]["reasoning_effort"] == "high"
            assert captured[-1]["reasoning_budget_tokens"] == 64
            assert resp_norm.headers["X-SysRouter-Thinking"] == "false"
            assert resp_norm.headers["X-SysRouter-Thinking-Budget"] == "64"
            assert json.loads(resp_norm.body.decode())["choices"][0]["message"]["content"] == "OK"

    asyncio.run(_run())

    with sqlite3.connect(tmp_path / "coherence.db") as conn:
        conn.row_factory = sqlite3.Row
        rows = {
            r["request_id"]: dict(r)
            for r in conn.execute(
                "SELECT request_id, engine, thinking_enabled, thinking_budget_tokens FROM routing_events"
            ).fetchall()
        }
    assert rows["req-basalt-deep"] == {
        "request_id": "req-basalt-deep",
        "engine": "basalt",
        "thinking_enabled": 1,
        "thinking_budget_tokens": 0,
    }
    assert rows["req-basalt-off"] == {
        "request_id": "req-basalt-off",
        "engine": "basalt",
        "thinking_enabled": 0,
        "thinking_budget_tokens": 64,
    }
    tel.close()
