from __future__ import annotations

import asyncio
import copy
import json
import socket
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient

from app.backends.proxy import InferenceProxy
from app.backends.registry import (
    collect_all_backend_process_names,
    discover_backends,
    load_backend_profile_file,
    load_backend_spec,
    scaffold_backend,
)
from app.backends.spec import (
    BackendSpec,
    ReasoningMode,
    ReasoningSpec,
    apply_backend_reasoning,
    sanitize_history_thinking,
    strip_unsupported_params,
)
from app.backends.sse_normalizer import (
    StreamMetricsAccumulator,
    ThinkSSEFilter,
    extract_completion_diagnostics,
)
from app.config import ConfigManager
from app.router.consult import ArchitectConsultant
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
from app.storage.live_ring import LiveTelemetryRing
from app.storage.telemetry import TelemetryDB
from app.system.backend_preflight import run_backend_preflight, run_backend_stop_command
from app.system.control_recipes import DEFAULT_PRESET, build_recipes_for_state
from scripts import ai_focus, control, engine, test_backend_contract

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS_DIR = _REPO_ROOT / "backends"


def _make_decision(
    complexity: ComplexityClass = ComplexityClass.STANDARD,
    *,
    source: RoutingSource = RoutingSource.UNIFIED_RULES,
    thinking_enabled: bool = True,
) -> RouteDecision:
    return RouteDecision(
        decided_tier=TierName.WORKER_FAST,
        executed_tier=TierName.WORKER_FAST,
        mode=ExecutionMode.DIRECT,
        source=source,
        complexity=complexity,
        thinking_enabled=thinking_enabled,
        router_latency_ms=0.5,
        reason="test",
    )


def test_discover_and_scaffold_backends_and_security_guards(tmp_path: Path) -> None:
    discovered = discover_backends(_BACKENDS_DIR)
    assert {"basalt", "strata", "llamacpp"} <= set(discovered.keys())
    assert "_template" not in discovered
    assert discovered["strata"].stop_command == ("strata", "launch", "--stop")

    # Copia _template in una directory temporanea e testa scaffolding
    tmp_backends = tmp_path / "backends"
    tpl_dst = tmp_backends / "_template"
    tpl_dst.mkdir(parents=True)
    for fname in ("profile.yaml", "start.sh", "start.ps1"):
        (tpl_dst / fname).write_text((_BACKENDS_DIR / "_template" / fname).read_text(encoding="utf-8"), encoding="utf-8")

    created_dir = scaffold_backend("vllm", backends_dir=tmp_backends)
    assert (created_dir / "profile.yaml").is_file()
    assert (created_dir / "start.sh").is_file()
    assert (created_dir / "start.ps1").is_file()

    tmp_discovered = discover_backends(tmp_backends)
    assert "vllm" in tmp_discovered
    assert tmp_discovered["vllm"].name == "vllm"
    assert tmp_discovered["vllm"].binary_name == "vllm"

    # Path traversal e slug non validi rifiutati
    for bad_name in ("../escape", "bad name", "_private", "UPPER/bad", ""):
        with pytest.raises(ValueError):
            scaffold_backend(bad_name, backends_dir=tmp_backends)

    # Mismatch tra nome cartella e campo name rifiutato quando enforce_dir_match=True
    mismatch_dir = tmp_backends / "alpha"
    mismatch_dir.mkdir()
    (mismatch_dir / "profile.yaml").write_text(
        yaml.safe_dump({"name": "beta", "binary_name": "beta", "base_url": "http://127.0.0.1:8081/v1"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Mismatch nome backend"):
        load_backend_profile_file(mismatch_dir / "profile.yaml", enforce_dir_match=True)

    # Host non loopback con is_local=True rifiutato
    with pytest.raises(ValueError, match="loopback"):
        BackendSpec(name="remote_bad", binary_name="foo", base_url="http://192.168.1.50:8081/v1", is_local=True)


def test_apply_backend_reasoning_and_sidecar_precedence() -> None:
    basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)
    strata = load_backend_spec("strata", backends_dir=_BACKENDS_DIR)
    llamacpp = load_backend_spec("llamacpp", backends_dir=_BACKENDS_DIR)

    # Basalt e Strata: prefix-cache safe (fixed_effort="high" + budget variabile, deep=0 illimitato)
    for spec in (basalt, strata):
        for comp, expected_budget in (
            (ComplexityClass.TRIVIAL, 64),
            (ComplexityClass.STANDARD, 1024),
            (ComplexityClass.WORKER_THINK, 2048),
            (ComplexityClass.DEEP, 0),
        ):
            payload: dict[str, Any] = {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "cache_prompt": True,
                "slot_id": 0,
                "n_predict": 256,
            }
            apply_backend_reasoning(payload, _make_decision(comp), spec)
            strip_unsupported_params(payload, spec)
            assert payload["reasoning_effort"] == "high"
            assert payload["reasoning_budget_tokens"] == expected_budget
            assert "cache_prompt" not in payload
            assert "slot_id" not in payload
            assert "n_predict" not in payload

        # Override live OFF e ON
        p_off: dict[str, Any] = {"messages": []}
        apply_backend_reasoning(p_off, _make_decision(ComplexityClass.DEEP), spec, thinking_override="off")
        assert p_off["reasoning_effort"] == "high"
        assert p_off["reasoning_budget_tokens"] == 64

        p_on: dict[str, Any] = {"messages": []}
        apply_backend_reasoning(p_on, _make_decision(ComplexityClass.TRIVIAL), spec, thinking_override="on")
        assert p_on["reasoning_effort"] == "high"
        assert p_on["reasoning_budget_tokens"] == 0

        # Precedenza stretta sidecar: NO fixed_effort="high" e NO reasoning_budget_tokens in conflitto
        p_sidecar: dict[str, Any] = {
            "messages": [],
            "reasoning_effort": "high",
            "reasoning_budget_tokens": 2048,
        }
        sidecar_dec = _make_decision(ComplexityClass.DEEP, source=RoutingSource.SIDECAR_BYPASS, thinking_enabled=False)
        apply_backend_reasoning(p_sidecar, sidecar_dec, spec)
        assert p_sidecar["reasoning_effort"] == "none"
        assert "reasoning_budget_tokens" not in p_sidecar

    # llama.cpp: mode=none per default, preserva cache_prompt e applica sidecar_extra_params
    p_llama: dict[str, Any] = {"messages": [], "cache_prompt": True}
    sidecar_dec = _make_decision(ComplexityClass.TRIVIAL, source=RoutingSource.SIDECAR_BYPASS, thinking_enabled=False)
    apply_backend_reasoning(p_llama, sidecar_dec, llamacpp)
    strip_unsupported_params(p_llama, llamacpp)
    assert p_llama["cache_prompt"] is False

    # Modalità dichiarativa reasoning_effort via YAML custom
    effort_spec = BackendSpec(
        name="effort_engine",
        binary_name="eff",
        reasoning=ReasoningSpec(
            mode=ReasoningMode.REASONING_EFFORT,
            levels={"trivial": "none", "standard": "low", "worker_think": "medium", "deep": "high"},
            sidecar={"reasoning_effort": "none"},
        ),
    )
    p_eff: dict[str, Any] = {"messages": []}
    apply_backend_reasoning(p_eff, _make_decision(ComplexityClass.STANDARD), effort_spec)
    assert p_eff["reasoning_effort"] == "low"
    assert "reasoning_budget_tokens" not in p_eff


def test_sanitize_history_thinking_tool_loop_safe_and_immutable() -> None:
    original: list[dict[str, Any]] = [
        {"role": "system", "content": "Sei un assistente."},
        {"role": "user", "content": "Turno 1"},
        {
            "role": "assistant",
            "content": "<think>ragionamento vecchio</think>\n    def foo():\n        return 1",
            "reasoning_content": "vecchio trace",
        },
        {"role": "user", "content": "Turno 2 (corrente con loop tool)"},
        {
            "role": "assistant",
            "content": "<think>piano tool corrente</think>\nChiamo read_file",
            "reasoning_content": "trace corrente",
            "tool_calls": [{"id": "tc_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "tc_1", "content": "contenuto file"},
        {
            "role": "assistant",
            "content": "<think>secondo passo tool</think>\nChiamo write_file",
            "reasoning_content": "secondo trace",
        },
        {"role": "tool", "tool_call_id": "tc_2", "content": "ok"},
    ]
    snapshot = copy.deepcopy(original)

    cleaned = sanitize_history_thinking(original)

    # Nessuna mutazione in-place dell'input originale
    assert original == snapshot

    # Turno assistant PRIMA dell'ultimo user -> ripulito, preservando indentazione visibile
    assert cleaned[2]["content"] == "    def foo():\n        return 1"
    assert "reasoning_content" not in cleaned[2]

    # Turni assistant DOPO l'ultimo user (loop multi-tool in corso) -> preservati intatti
    assert cleaned[4]["content"] == original[4]["content"]
    assert cleaned[4]["reasoning_content"] == "trace corrente"
    assert cleaned[6]["content"] == original[6]["content"]
    assert cleaned[6]["reasoning_content"] == "secondo trace"


def test_sse_normalizer_split_tags_utf8_and_truncation_diagnostics() -> None:
    # 1. Tag <think> spezzato + caratteri UTF-8 multi-byte spezzati tra chunk
    flt = ThinkSSEFilter()
    events = [
        {"choices": [{"index": 0, "delta": {"content": "<thi"}}]},
        {"choices": [{"index": 0, "delta": {"content": "nk>pensiero nascosto</th"}}]},
        {"choices": [{"index": 0, "delta": {"content": "ink>\nPerchè funziona 🚀"}}]},
        {"choices": [{"index": 0, "delta": {"reasoning_content": "extra"}}]},
        {"choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]},
    ]
    raw_stream = "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events) + "data: [DONE]\n\n"
    raw_bytes = raw_stream.encode("utf-8")

    # Spezza esattamente a metà dei byte UTF-8 (step di 3 byte)
    out = bytearray()
    for pos in range(0, len(raw_bytes), 3):
        out.extend(flt.process_chunk(raw_bytes[pos : pos + 3]))
    out.extend(flt.finalize())

    decoded = out.decode("utf-8")
    assert "pensiero nascosto" not in decoded
    assert "reasoning_content" not in decoded
    assert "Perchè funziona 🚀" in decoded
    assert "!" in decoded

    # 2a. StreamMetricsAccumulator: fallback usage.cached_tokens + truncated_tool_call
    acc_tool = StreamMetricsAccumulator()
    sse_tool_lines = [
        'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"read_file","arguments":"{\\"path\\": \\"README"}}]}}]}\n',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":1000,"completion_tokens":50,"prompt_tokens_details":{"cached_tokens":800}}}\n',
        "data: [DONE]\n",
    ]
    for line in sse_tool_lines:
        acc_tool.feed(line.encode("utf-8"))
    acc_tool.finalize()

    assert acc_tool.finish_reason == "length"
    assert acc_tool.prompt_n == 200
    assert acc_tool.cache_n == 800
    assert acc_tool.predicted_n == 50
    assert acc_tool.truncated_tool_call is True

    # 2b. StreamMetricsAccumulator: empty_content_on_length (budget bruciato in thinking)
    acc_empty = StreamMetricsAccumulator()
    sse_empty_lines = [
        'data: {"choices":[{"index":0,"delta":{"reasoning_content":"sto pensando troppo..."}}]}\n',
        'data: {"choices":[{"index":0,"delta":{},"finish_reason":"length"}]}\n',
        "data: [DONE]\n",
    ]
    for line in sse_empty_lines:
        acc_empty.feed(line.encode("utf-8"))
    acc_empty.finalize()
    assert acc_empty.finish_reason == "length"
    assert acc_empty.empty_content_on_length is True

    # 3. Non-streaming diagnostics
    non_stream_tool = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "edit", "arguments": '{"a": 1'}}],
                },
            }
        ]
    }
    diag_tool = extract_completion_diagnostics(non_stream_tool)
    assert diag_tool.finish_reason == "length"
    assert diag_tool.truncated_tool_call is True

    non_stream_empty = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": "", "reasoning_content": "pensiero troncato"},
            }
        ]
    }
    diag_empty = extract_completion_diagnostics(non_stream_empty)
    assert diag_empty.empty_content_on_length is True


def test_disconnect_guard_cancels_slow_prefill_and_releases_resources(tmp_path: Path) -> None:
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    telemetry = TelemetryDB(tmp_path / "telemetry.db")
    live_ring = LiveTelemetryRing()

    class _FakeKeepAwake:
        def __init__(self) -> None:
            self.active = 0

        def acquire(self) -> None:
            self.active += 1

        def release(self) -> None:
            self.active -= 1

    keep_awake = _FakeKeepAwake()
    disconnected = False
    residency_ref: list[ResidencyManager] = []

    async def _slow_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200, json={"choices": [{"message": {"content": "late"}, "finish_reason": "stop"}]})

    async def _is_disconnected() -> bool:
        return disconnected

    async def _run() -> None:
        nonlocal disconnected
        client = httpx.AsyncClient(transport=httpx.MockTransport(_slow_handler))
        residency = ResidencyManager(client)
        residency_ref.append(residency)
        proxy = InferenceProxy(
            client=client,
            residency=residency,
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=telemetry,
            live_ring=live_ring,
            keep_awake=keep_awake,  # type: ignore[arg-type]
        )
        req = ChatCompletionRequest(
            model="sysrouter/auto",
            messages=[{"role": "user", "content": "Prompt pesante"}],
            stream=True,
        )
        decision = _make_decision(ComplexityClass.STANDARD)
        basalt_spec = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)

        async def _flip_disconnect() -> None:
            nonlocal disconnected
            await asyncio.sleep(0.12)
            disconnected = True

        t0 = time.perf_counter()
        flipper = asyncio.create_task(_flip_disconnect())
        try:
            with pytest.raises(asyncio.CancelledError):
                await proxy.execute(
                    request_id="req-cancel-001",
                    session_key="sess-1",
                    req=req,
                    decision=decision,
                    cfg=cfg,
                    prompt_tokens_est=100,
                    had_input_error=False,
                    backend_spec=basalt_spec,
                    is_disconnected=_is_disconnected,
                )
        finally:
            await flipper
            await client.aclose()

        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"Prefill non cancellato tempestivamente ({elapsed:.2f}s)"

    asyncio.run(_run())

    # Risorse rilasciate e telemetria registrata come client_cancelled
    assert keep_awake.active == 0
    assert residency_ref[0]._active_users == 0
    with sqlite3.connect(tmp_path / "telemetry.db") as conn:
        row = conn.execute(
            "SELECT outcome_status, engine FROM routing_events WHERE request_id = ?",
            ("req-cancel-001",),
        ).fetchone()
    assert row == ("client_cancelled", "basalt")


def test_preflight_ram_port_binary_and_stop_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)

    # 1. Binario mancante -> errore fail-fast
    res_missing = run_backend_preflight(
        basalt,
        check_router_port=False,
        check_backend_port=False,
        env={"PATH": ""},
    )
    assert res_missing.ok is False
    assert any("basalt" in e.lower() for e in res_missing.errors)

    # 2. Porta occupata -> errore fail-fast
    fake_bin = tmp_path / "basalt"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        busy_port = sock.getsockname()[1]
        busy_spec = basalt.model_copy(update={"base_url": f"http://127.0.0.1:{busy_port}/v1"})
        res_port = run_backend_preflight(
            busy_spec,
            check_router_port=False,
            check_backend_port=True,
            env={"BASALT_BIN": str(fake_bin)},
        )
    assert res_port.ok is False
    assert any("occupata" in e.lower() for e in res_port.errors)

    # 3. RAM sotto soglia -> warning di default, bloccante con strict=True
    class _FakeVM:
        available = int(8 * (1024**3))

    monkeypatch.setattr("app.system.backend_preflight.psutil.virtual_memory", lambda: _FakeVM())
    monkeypatch.setattr(
        "app.system.backend_preflight.ResourceOptimizer._query_nvidia_smi",
        lambda _self: type("G", (), {"available": False})(),
    )
    res_warn = run_backend_preflight(
        basalt,
        check_router_port=False,
        check_backend_port=False,
        strict=False,
        env={"BASALT_BIN": str(fake_bin)},
    )
    assert res_warn.ok is True
    assert any("RAM libera" in w for w in res_warn.warnings)

    res_strict = run_backend_preflight(
        basalt,
        check_router_port=False,
        check_backend_port=False,
        strict=True,
        env={"BASALT_BIN": str(fake_bin)},
    )
    assert res_strict.ok is False
    assert any("RAM libera" in e for e in res_strict.errors)

    # 4. Strata fallback_runner_env_var (STRATA_SERVER_PY) passa anche senza binario strata in PATH
    strata = load_backend_spec("strata", backends_dir=_BACKENDS_DIR)
    res_strata = run_backend_preflight(
        strata,
        check_router_port=False,
        check_backend_port=False,
        strict=False,
        env={"PATH": "", "STRATA_SERVER_PY": "/opt/strata/server.py"},
    )
    assert res_strata.ok is True

    # 5. run_backend_stop_command esegue stop_command (es. strata launch --stop)
    called_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        called_cmds.append(cmd)
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr("app.system.backend_preflight.subprocess.run", _fake_run)
    fake_strata = tmp_path / "strata"
    fake_strata.write_text("#!/bin/sh\n", encoding="utf-8")
    ok_stop = run_backend_stop_command(
        strata.stop_command,
        binary_env_var=strata.binary_env_var,
        env={"STRATA_BIN": str(fake_strata)},
    )
    assert ok_stop is True
    assert called_cmds == [[str(fake_strata), "launch", "--stop"]]
    assert run_backend_stop_command((), env={}) is False


def test_ai_focus_dynamic_backend_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = collect_all_backend_process_names(_BACKENDS_DIR)
    assert {"basalt", "strata", "strata-engine", "llama-server"} <= set(names)

    # Verifica che _resolve_optimizer_config con --engine basalt protegga basalt e alzi min_free_ram_mb
    monkeypatch.delenv("SYSROUTER_ENGINE", raising=False)
    opt_cfg, active_name = ai_focus._resolve_optimizer_config(_REPO_ROOT / "config.yaml", "basalt")
    assert active_name == "basalt"
    assert "basalt" in opt_cfg.protected_processes
    assert "basalt" in opt_cfg.boost_processes
    assert opt_cfg.min_free_ram_mb >= 16384

    # Aggiunge un backend custom temporaneo e verifica scoperta dinamica
    tmp_backends = tmp_path / "backends"
    tpl_dst = tmp_backends / "_template"
    tpl_dst.mkdir(parents=True)
    for fname in ("profile.yaml", "start.sh", "start.ps1"):
        (tpl_dst / fname).write_text((_BACKENDS_DIR / "_template" / fname).read_text(encoding="utf-8"), encoding="utf-8")
    scaffold_backend("sglang", backends_dir=tmp_backends)
    assert "sglang" in collect_all_backend_process_names(tmp_backends)


def test_telemetry_ab_migration_and_summary_by_engine(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_telemetry.db"
    # Crea schema legacy privo delle colonne A/B (engine, model, finish_reason, ecc.)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE routing_events (
                request_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                session_key TEXT NOT NULL,
                decided_tier TEXT NOT NULL,
                executed_tier TEXT NOT NULL,
                mode TEXT NOT NULL,
                source TEXT NOT NULL,
                shadow_active INTEGER NOT NULL,
                p_architect REAL,
                router_latency_ms REAL NOT NULL,
                consult_latency_ms REAL NOT NULL,
                ttft_ms REAL,
                total_latency_ms REAL,
                prompt_tokens_est INTEGER NOT NULL,
                pruned_tokens INTEGER NOT NULL,
                vram_switched INTEGER NOT NULL,
                had_input_error INTEGER NOT NULL,
                next_turn_had_error INTEGER,
                next_turn_repeated_error INTEGER,
                fallback_used INTEGER NOT NULL DEFAULT 0,
                outcome_status TEXT NOT NULL DEFAULT 'in_progress',
                reason TEXT NOT NULL
            )
            """
        )

    db = TelemetryDB(db_path)
    dec = _make_decision(ComplexityClass.STANDARD)

    async def _seed() -> None:
        for idx, (eng, mdl, ttft, tps, hit, empty_len, trunc_tc) in enumerate(
            [
                ("basalt", "qwen4-35b-a3b", 120.0, 52.0, 0.85, False, False),
                ("basalt", "qwen4-35b-a3b", 140.0, 48.0, 0.75, True, False),
                ("strata", "qwen4-35b-a3b", 160.0, 44.0, 0.70, False, True),
                ("llamacpp", "Qwen4-35B-A3B", 200.0, 40.0, 0.90, False, False),
            ]
        ):
            req_id = f"ab-{idx}"
            await db.record_start(
                request_id=req_id,
                session_key="s1",
                decision=dec,
                prompt_tokens_est=500,
                had_input_error=False,
                engine=eng,
                model=mdl,
            )
            prompt_real = int(round(1000 * (1.0 - hit)))
            cache_tok = int(round(1000 * hit))
            await db.record_finish(
                req_id,
                "ok",
                ttft,
                1000.0,
                False,
                "worker_fast",
                prompt_tokens_real=prompt_real,
                cache_tokens=cache_tok,
                decode_tps=tps,
                finish_reason="length" if empty_len else "stop",
                empty_content_on_length=empty_len,
                truncated_tool_call=trunc_tc,
                engine=eng,
                model=mdl,
            )

        return await db.get_calibration_report()

    report = asyncio.run(_seed())
    by_engine = {row["engine"]: row for row in report["summary_by_engine"]}
    assert set(by_engine.keys()) == {"basalt", "strata", "llamacpp"}
    assert by_engine["basalt"]["n"] == 2
    assert by_engine["basalt"]["avg_decode_tps"] == pytest.approx(50.0)
    assert by_engine["basalt"]["empty_on_length_turns"] == 1
    assert by_engine["strata"]["truncated_tool_turns"] == 1
    assert by_engine["llamacpp"]["avg_cache_hit_ratio"] == pytest.approx(0.9)


def test_control_center_engine_api_recipes_and_contract_script() -> None:
    running_box = {"running": False}

    def _state() -> dict[str, Any]:
        return {
            "preset_path": str(DEFAULT_PRESET),
            "preset_name": "qwen4-35b-a3b",
            "runtime_dir": "/tmp/fake-runtime",
            "runtime_artifacts_present": [],
            "engine_running": running_box["running"],
            "pid_alive": running_box["running"],
            "router_port_busy": running_box["running"],
            "llama_port_busy": running_box["running"],
            "router_base_url": "http://127.0.0.1:4000",
            "engine_url": "http://127.0.0.1:4000/v1",
            "llama_url": "http://127.0.0.1:8081/v1",
            "model_name": "sysrouter/auto",
            "active_engine": "llamacpp",
            "active_engine_launch_mode": "preset_gguf",
            "available_engines": [
                {"name": "basalt", "display_name": "Basalt", "launch_mode": "script", "binary_name": "basalt", "binary_found": True, "reasoning_mode": "reasoning_budget_tokens", "min_free_ram_gb": 16.0},
                {"name": "llamacpp", "display_name": "llama.cpp", "launch_mode": "preset_gguf", "binary_name": "llama-server", "binary_found": True, "reasoning_mode": "none", "min_free_ram_gb": 12.0},
                {"name": "strata", "display_name": "Strata", "launch_mode": "script", "binary_name": "strata", "binary_found": False, "reasoning_mode": "reasoning_budget_tokens", "min_free_ram_gb": 16.0},
            ],
            "ram_free_gib": 22.0,
            "ram_total_gib": 32.0,
            "gpu": None,
            "on_battery": False,
            "default_variant": "iq4_xs",
            "active_variant": "iq4_xs",
            "active_variant_installed": True,
            "installed_variants": ["iq4_xs"],
            "variants": [{"name": "iq4_xs", "expected_size_gb": 32.3, "installed": True, "guided_allowed": True}],
            "suggested_recipe_id": "start_coding",
        }

    app = control.create_control_app(DEFAULT_PRESET, state_provider=_state, ui_token="tok-123")
    client = TestClient(app, base_url="http://127.0.0.1:4040")

    # HTML contiene selettore motore
    html = client.get("/").text
    assert 'id="engine-selector"' in html
    assert "/api/engine" in html

    # CSRF check
    assert client.post("/api/engine", json={"engine": "basalt"}).status_code == 403

    hdrs = {"X-Omen-Token": "tok-123", "Origin": "http://127.0.0.1:4040"}
    # Motore sconosciuto -> 400
    assert client.post("/api/engine", json={"engine": "nonexistent"}, headers=hdrs).status_code == 400

    # Selezione valida -> 200 e propagazione --engine basalt nelle ricette
    resp = client.post("/api/engine", json={"engine": "basalt"}, headers=hdrs)
    assert resp.status_code == 200
    assert resp.json()["active_engine"] == "basalt"

    st_payload = client.get("/api/state").json()
    assert st_payload["state"]["active_engine"] == "basalt"
    recipes_by_id = {r["id"]: r for r in st_payload["recipes"]}
    assert "verify_contract" in recipes_by_id

    built = build_recipes_for_state(st_payload["state"])
    up_args = built["start_coding"].steps[1].args
    assert "--engine" in up_args
    assert up_args[up_args.index("--engine") + 1] == "basalt"

    # Switch rifiutato con 409 se motore in esecuzione
    running_box["running"] = True
    assert client.post("/api/engine", json={"engine": "llamacpp"}, headers=hdrs).status_code == 409

    # Test CLI parser di engine.py per nuovi sottocomandi e --engine
    parser = engine.build_parser()
    assert parser.parse_args(["engines"]).cmd == "engines"
    ns_new = parser.parse_args(["new-backend", "myengine"])
    assert ns_new.cmd == "new-backend" and ns_new.name == "myengine"
    assert parser.parse_args(["contract", "--url", "http://127.0.0.1:4000"]).cmd == "contract"
    ns_up = parser.parse_args(["--engine", "basalt", "up"])
    assert ns_up.engine == "basalt" and ns_up.cmd == "up"

    # Test scripts/test_backend_contract.py (PASS e FAIL)
    def _mock_ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = (
                'data: {"choices":[{"index":0,"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream", "x-sysrouter-engine": "basalt"})
        if body.get("tools"):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {"id": "1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"README.md"}'}}
                                ],
                            },
                        }
                    ]
                },
                headers={"x-sysrouter-engine": "basalt"},
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "Risposta OK"}}]},
            headers={"x-sysrouter-engine": "basalt"},
        )

    ok_results = test_backend_contract.run_contract_suite(
        "http://127.0.0.1:4000",
        transport=httpx.MockTransport(_mock_ok),
    )
    assert len(ok_results) == 6
    assert all(r.passed for r in ok_results)

    def _mock_bad(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse = 'data: {"choices":[{"index":0,"delta":{"content":"<think>leak</think>"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=sse)
        if body.get("tools"):
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "length", "message": {"content": "", "tool_calls": [{"function": {"name": "read_file", "arguments": '{"path":'}}]}}]},
            )
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
        )

    bad_results = test_backend_contract.run_contract_suite(
        "http://127.0.0.1:4000",
        transport=httpx.MockTransport(_mock_bad),
    )
    assert all(not r.passed for r in bad_results)


def test_review_fixes_regression(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from app.backends.registry import apply_backend_to_router_config

    # 1. cmd_status --engine basalt --print-cmd non deve andare in TypeError
    ns = engine.build_parser().parse_args(["--engine", "basalt", "status", "--print-cmd"])
    assert engine.cmd_status(ns) == 0
    assert "basalt" in capsys.readouterr().out

    # 2. thinking_override='on' / 'off' ha precedenza su decision.thinking_budget_tokens e su REASONING_EFFORT
    llamacpp = load_backend_spec("llamacpp", backends_dir=_BACKENDS_DIR)
    dec_with_budget = _make_decision(ComplexityClass.TRIVIAL, thinking_enabled=False).model_copy(
        update={"thinking_budget_tokens": 0}
    )
    p_on: dict[str, Any] = {}
    apply_backend_reasoning(p_on, dec_with_budget, llamacpp, thinking_override="on")
    assert p_on["thinking_budget_tokens"] == -1

    effort_spec = BackendSpec(
        name="eff_test",
        binary_name="eff",
        reasoning=ReasoningSpec(
            mode=ReasoningMode.REASONING_EFFORT,
            levels={"trivial": "none", "deep": "high"},
            unlimited_value="high",
            disabled_value="none",
        ),
    )
    p_eff_on: dict[str, Any] = {}
    apply_backend_reasoning(p_eff_on, dec_with_budget, effort_spec, thinking_override="on")
    assert p_eff_on["reasoning_effort"] == "high"

    # 3. <think> letterale nel codice NON viene distrutto né in streaming né nello storico
    hist = [
        {"role": "user", "content": "Mostrami un esempio"},
        {"role": "assistant", "content": "Ecco il tag HTML: ```xml\n<think>esempio</think>\n```"},
        {"role": "user", "content": "Grazie"},
    ]
    cleaned_hist = sanitize_history_thinking(hist)
    assert cleaned_hist[1]["content"] == hist[1]["content"]

    flt = ThinkSSEFilter()
    chunks = [
        b'data: {"id":"1","choices":[{"index":0,"delta":{"role":"assistant","content":"<think>segreto</think>"}}]}\n\n',
        b'data: {"id":"1","choices":[{"index":0,"delta":{"content":"Codice: <think>letterale</think> fine"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    out = (b"".join(flt.process_chunk(c) for c in chunks) + flt.finalize()).decode("utf-8")
    assert "segreto" not in out
    assert '"role": "assistant"' in out or '"role":"assistant"' in out
    assert "<think>letterale</think>" in out
    assert out.rstrip().endswith("data: [DONE]")

    # 4. LLAMA_SERVER_URL in env non deve dirottare Basalt (launch_mode=script)
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://127.0.0.1:9999/v1")
    monkeypatch.setenv("LLAMA_MODEL_NAME", "wrong-llama-model")
    monkeypatch.delenv("BACKEND_BASE_URL", raising=False)
    monkeypatch.delenv("BACKEND_MODEL_ID", raising=False)
    cfg = ConfigManager(_REPO_ROOT / "profiles/config.omen_qwen4.yaml").current
    basalt = load_backend_spec("basalt", backends_dir=_BACKENDS_DIR)
    updated = apply_backend_to_router_config(cfg, basalt)
    assert updated.tiers[TierName.WORKER_FAST].base_url == basalt.base_url
    assert updated.tiers[TierName.WORKER_FAST].model == basalt.model_id

    # 5. run_backend_stop_command salta stop_command se fallback_runner_env_var (STRATA_SERVER_PY) è impostato
    called = False

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Non doveva eseguire strata launch --stop")

    monkeypatch.setattr("app.system.backend_preflight.subprocess.run", _boom)
    strata = load_backend_spec("strata", backends_dir=_BACKENDS_DIR)
    assert (
        run_backend_stop_command(
            strata.stop_command,
            binary_env_var=strata.binary_env_var,
            fallback_runner_env_var=strata.fallback_runner_env_var,
            env={"STRATA_SERVER_PY": "/opt/strata/server.py"},
        )
        is True
    )
    assert called is False



def test_rebase_backend_endpoints_follows_env_override_for_health_probe() -> None:
    from app.backends.registry import load_backend_spec, rebase_backend_endpoints

    spec = load_backend_spec("llamacpp")
    moved = rebase_backend_endpoints(spec, "http://127.0.0.1:59999/v1")
    assert moved.health_url.startswith("http://127.0.0.1:59999/")
    assert moved.health_url.endswith(spec.health_url.split(str(spec.port), 1)[1])
    assert rebase_backend_endpoints(spec, spec.base_url) is spec
