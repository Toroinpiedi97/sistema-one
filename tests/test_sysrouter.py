from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.backends.proxy import InferenceProxy
from app.config import (
    BackendKind,
    ConfigManager,
    OutputBudgetConfig,
    PruningConfig,
    RouterConfig,
    SessionConfig,
    System1Config,
    System1Engine,
    ThinkingParamMode,
    TierConfig,
    ToolTrimmingConfig,
)
from app.router.consult import ArchitectConsultant
from app.router.heuristics import evaluate_tier0
from app.router.inspector import classify_message, is_file_read_message, is_sidecar_request
from app.router.pruner import MonotonicContextPruner
from app.router.system1 import System1Classifier
from app.router.tool_trimmer import CacheSafeToolTrimmer
from app.schemas import (
    ChatCompletionRequest,
    ComplexityClass,
    ExecutionMode,
    PruningLevel,
    RouteDecision,
    RoutingSource,
    TierName,
    ToolProfile,
    TurnKind,
    estimate_message_tokens,
    sanitize_header_value,
)
from app.state.residency import ResidencyManager
from app.state.session_store import SessionStore, TurnObservation
from app.storage.telemetry import TelemetryDB
from scripts.train_laya import load_seed_examples


def _make_config(
    *,
    architect_is_local: bool = True,
    consult_enabled: bool = True,
    shadow_mode: bool = False,
) -> RouterConfig:
    return RouterConfig(
        shadow_mode=shadow_mode,
        sqlite_path=":memory:",
        architect_keywords=["race condition", "deadlock", "architettura"],
        session=SessionConfig(
            failure_threshold=2,
            clean_turns_to_demote=3,
            error_patterns=[
                r"Traceback \(most recent call last\)",
                r"TS\d{4}:",
                r"(?i)exit code:\s*[1-9]\d*",
                r"(?i)assertionerror",
            ],
        ),
        tiers={
            TierName.WORKER_FAST: TierConfig(
                backend=BackendKind.OLLAMA,
                is_local=True,
                base_url="http://127.0.0.1:11434/v1",
                model="gemma4:12b",
                derived_alias="sysrouter-worker:latest",
                num_ctx=32768,
                thinking_param_mode=ThinkingParamMode.OLLAMA_THINK,
            ),
            TierName.ARCHITECT_MOE: TierConfig(
                backend=BackendKind.OPENAI_COMPAT,
                is_local=architect_is_local,
                base_url="http://127.0.0.1:8000/v1" if architect_is_local else "https://openrouter.ai/api/v1",
                model="Qwen3.8-Flash-Next" if architect_is_local else "anthropic/claude-sonnet-5.5",
                api_key="test-key",
                thinking_param_mode=ThinkingParamMode.REASONING_EFFORT,
                extra_headers={"X-Title": "Sistema One"} if not architect_is_local else {},
            ),
        },
        consult={"enabled": consult_enabled, "max_brief_tokens": 3600, "max_advice_tokens": 450},
    )


def _sample_tools() -> list[dict[str, Any]]:
    names = [
        "read_file",
        "replace_in_file",
        "execute_command",
        "browser_action",
        "generate_image",
        "create_github_repository",
        "manage_calendar",
    ]
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"Detailed schema description for {n} " + ("x" * 300),
                "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}},
            },
        }
        for n in names
    ]


# ---------------------------------------------------------------------------
# 1. Schemas & Inspector
# ---------------------------------------------------------------------------


def test_header_sanitization_and_token_estimation() -> None:
    dirty = "Linea 1\r\nSet-Cookie: evil\t\x00éè"
    clean = sanitize_header_value(dirty, max_len=40)
    assert "\r" not in clean and "\n" not in clean and "\t" not in clean
    assert all(32 <= ord(c) <= 126 for c in clean)

    msg = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "1", "function": {"name": "replace_in_file", "arguments": "x" * 360}}],
    }
    assert estimate_message_tokens(msg) > 100


def test_inspector_distinguishes_human_tool_in_user_and_file_reads() -> None:
    human = {"role": "user", "content": "Risolvi questa race condition nel worker"}
    cline_exec = {"role": "user", "content": "[execute_command for 'pytest']\nExit code: 1\nFAILED"}
    cline_read = {"role": "user", "content": "[read_file for 'app/main.py']\n1 | import os\n2 | print(1)"}
    sidecar = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Generate a concise title for this chat"}],
        max_tokens=32,
    )

    assert classify_message(human) == TurnKind.HUMAN_USER
    assert classify_message(cline_exec) == TurnKind.TOOL_OUTPUT
    assert classify_message(cline_read) == TurnKind.TOOL_OUTPUT
    assert is_file_read_message(cline_read) is True
    assert is_file_read_message(cline_exec) is False
    assert is_sidecar_request(sidecar) is True


# ---------------------------------------------------------------------------
# 2. SessionStore: anti-retry, circuit breaker, hysteresis
# ---------------------------------------------------------------------------


def test_session_store_anti_retry_breaker_and_hysteresis() -> None:
    cfg = _make_config()
    store = SessionStore(cfg.session)

    base = [
        {"role": "system", "content": "Sei un agente di coding"},
        {"role": "user", "content": "Aggiungi endpoint /health"},
    ]
    err_msg_1 = {"role": "user", "content": "<command_output>\nAssertionError at 0x7f1234\nExit code: 1"}
    err_msg_2 = {"role": "user", "content": "<command_output>\nAssertionError at 0x7f9999\nExit code: 1"}

    obs1 = store.observe_turn(base + [err_msg_1])
    assert obs1.latest_error_sig is not None
    assert obs1.breaker_tripped is False
    store.record_request_id(obs1.session_key, "req-1")

    obs_retry = store.observe_turn(base + [err_msg_1])
    assert obs_retry.is_retry is True
    assert obs_retry.breaker_tripped is False

    obs2 = store.observe_turn(base + [err_msg_1, {"role": "assistant", "content": "riprovo"}, err_msg_2])
    assert obs2.is_retry is False
    assert obs2.repeated_prev_error is True
    assert obs2.breaker_tripped is True
    assert obs2.prev_request_id == "req-1"

    store.set_sticky_tier(obs2.session_key, TierName.ARCHITECT_MOE)
    msgs = base + [err_msg_1, {"role": "assistant", "content": "fix"}, err_msg_2]
    for i in range(2):
        msgs = msgs + [{"role": "assistant", "content": f"ok {i}"}, {"role": "user", "content": f"avanti {i}"}]
        obs = store.observe_turn(msgs)
        assert obs.sticky_tier == TierName.ARCHITECT_MOE
        assert obs.demoted_now is False

    msgs = msgs + [{"role": "assistant", "content": "ok 2"}, {"role": "user", "content": "grazie"}]
    obs_demote = store.observe_turn(msgs)
    assert obs_demote.sticky_tier == TierName.WORKER_FAST
    assert obs_demote.demoted_now is True


# ---------------------------------------------------------------------------
# 3. MonotonicContextPruner: epoch quantization + Aggressive level + read_file immunity
# ---------------------------------------------------------------------------


def test_monotonic_pruner_preserves_file_reads_even_when_aggressive() -> None:
    pruner = MonotonicContextPruner()
    pcfg = PruningConfig(enabled=True, keep_recent_turns=6, epoch_stride=4, min_tokens_to_prune=50, never_prune_file_reads=True)

    big_log = "\n".join([f"log line {i} " + ("x" * 30) for i in range(60)] + ["TS2322: Type error"])
    big_file = "[read_file for 'foo.ts']\n" + "\n".join([f"{i} | const x = {i};" for i in range(1, 70)])

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "name": "execute_command", "content": big_log},
        {"role": "user", "content": big_file},
        {"role": "assistant", "content": "ok"},
    ]
    for i in range(7):
        messages.append({"role": "user", "content": f"step {i}"})

    pruned_std, saved_std = pruner.apply("sess-1", messages, pcfg, level=PruningLevel.EPOCH_STANDARD)
    pruned_agg, saved_agg = pruner.apply("sess-1", messages, pcfg, level=PruningLevel.AGGRESSIVE)

    assert saved_std > 0
    assert saved_agg >= saved_std
    assert "TS2322: Type error" in pruned_agg[1]["content"]
    # Regola ferrea: read_file NON viene MAI potato nemmeno in AGGRESSIVE
    assert pruned_agg[2]["content"] == big_file

    # Prefix-cache safe: +1 turno dentro la stessa epoca -> prefisso identico
    pruned_std_next, _ = pruner.apply(
        "sess-1", messages + [{"role": "assistant", "content": "done"}], pcfg, level=PruningLevel.EPOCH_STANDARD
    )
    assert pruned_std_next[1]["content"] == pruned_std[1]["content"]


# ---------------------------------------------------------------------------
# 4. CacheSafeToolTrimmer: drop on Q&A, core filtering, session lock
# ---------------------------------------------------------------------------


def test_cache_safe_tool_trimmer_saves_tokens_and_locks_session() -> None:
    trimmer = CacheSafeToolTrimmer()
    tcfg = ToolTrimmingConfig(enabled=True, cache_safe_session_lock=True, allow_drop_on_short_turns=3)
    tools = _sample_tools()

    short_qa = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Cosa fa useMemo?"}]
    eff_none = trimmer.resolve_effective_profile(ToolProfile.NONE, None, short_qa, tcfg)
    assert eff_none == ToolProfile.NONE
    trimmed_none, saved_none = trimmer.apply(tools, eff_none, tcfg)
    assert trimmed_none is None
    assert saved_none > 400

    # Sessione già bloccata su CORE: non scende mai a NONE per preservare la prefix cache
    eff_locked = trimmer.resolve_effective_profile(ToolProfile.NONE, ToolProfile.CORE, short_qa, tcfg)
    assert eff_locked == ToolProfile.CORE
    trimmed_core, saved_core = trimmer.apply(tools, eff_locked, tcfg)
    assert trimmed_core is not None
    assert len(trimmed_core) == 3  # read_file, replace_in_file, execute_command
    assert saved_core > 200


# ---------------------------------------------------------------------------
# 5. Laya 2-Head Multi-Decision Engine (choice/noul) & 3-Zone Anti-Swap Policy
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_laya_3zone_antiswap_and_4head_decisions() -> None:
    scenario = {"mode": "z1_trivial"}
    captured_questions: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert isinstance(body["questions"], dict)
        captured_questions.append(body["questions"])
        if scenario["mode"] == "z1_trivial":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "effort_level": {
                            "type": "choice",
                            "choice": "trivial",
                            "probabilities": {"trivial": 0.88, "standard": 0.08, "deep": 0.04},
                        }
                    }
                },
            )
        if scenario["mode"] == "z2_uncertain":
            return httpx.Response(
                200,
                json={
                    "answers": {
                        "effort_level": {
                            "type": "choice",
                            "choice": "standard",
                            "probabilities": {"trivial": 0.06, "standard": 0.48, "deep": 0.46},
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "answers": {
                    "effort_level": {
                        "type": "choice",
                        "choice": "deep",
                        "probabilities": {"trivial": 0.03, "standard": 0.08, "deep": 0.89},
                    }
                }
            },
        )

    transport = httpx.MockTransport(handler)
    cfg = _make_config()
    cfg.system1 = System1Config(
        engine=System1Engine.LAYA,
        laya_endpoint="http://127.0.0.1:8100/predict",
        worker_direct_max_prob=0.50,
        architect_prob_threshold=0.75,
        abstain_margin=0.12,
        consult_before_escalate=True,
        max_consults_before_escalate=1,
    )
    req = ChatCompletionRequest(messages=[{"role": "user", "content": "domanda"}], tools=_sample_tools())

    async with httpx.AsyncClient(transport=transport) as client:
        s1 = System1Classifier(client)

        # Zona 1: Trivial -> Worker diretto, thinking OFF, cap 768, backend=laya
        d1 = await s1.classify(req, cfg)
        assert d1.source == RoutingSource.SYSTEM1_LAYA
        assert d1.system1_backend == "laya"
        assert d1.executed_tier == TierName.WORKER_FAST
        assert d1.complexity == ComplexityClass.TRIVIAL
        assert d1.thinking_enabled is False
        assert d1.max_tokens_cap == 768
        assert d1.tool_profile == ToolProfile.CORE

        # Zona 2 (incerto/abstain: p1-p2=0.02 <= 0.12): resta su WORKER_FAST (0 VRAM swap!) ma abilita thinking breve
        scenario["mode"] = "z2_uncertain"
        d2 = await s1.classify(req, cfg)
        assert d2.executed_tier == TierName.WORKER_FAST
        assert d2.complexity == ComplexityClass.WORKER_THINK
        assert d2.thinking_enabled is True
        assert d2.max_tokens_cap == 3072
        assert d2.abstained is True

        # Zona 3 (primo turno): Consulto MoE compatto prima di full escalation
        scenario["mode"] = "z3_deep"
        obs0 = TurnObservation("k", False, None, False, False, None, None, TierName.WORKER_FAST, total_consults=0)
        d3_consult = await s1.classify(req, cfg, obs=obs0)
        assert d3_consult.mode == ExecutionMode.CONSULT_THEN_WORKER
        assert d3_consult.executed_tier == TierName.WORKER_FAST
        assert d3_consult.decided_tier == TierName.ARCHITECT_MOE

        # Zona 3 (dopo 1 consulto già usato): promuove a Full ARCHITECT_MOE
        obs1 = TurnObservation("k", False, None, False, False, None, None, TierName.WORKER_FAST, total_consults=1)
        d3_full = await s1.classify(req, cfg, obs=obs1)
        assert d3_full.mode == ExecutionMode.DIRECT
        assert d3_full.executed_tier == TierName.ARCHITECT_MOE
        assert d3_full.complexity == ComplexityClass.DEEP
        assert d3_full.thinking_enabled is True
        assert d3_full.max_tokens_cap == 6144
        assert all("effort_level" in q for q in captured_questions)


# ---------------------------------------------------------------------------
# 6. Heuristics, Residency & Proxy Budget/Thinking/Tool Trimming + Telemetry
# ---------------------------------------------------------------------------


def test_heuristics_ignores_keywords_in_tool_output_and_triggers_consult() -> None:
    cfg = _make_config(consult_enabled=True)
    store = SessionStore(cfg.session)

    req_file = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "Controlla il file"},
            {"role": "user", "content": "[read_file for 'lock.py']\n1 | # Avoid deadlock here"},
        ]
    )
    obs = store.observe_turn(req_file.messages)
    dec = evaluate_tier0(req_file, cfg, obs)
    assert dec is not None
    assert dec.decided_tier == TierName.WORKER_FAST

    obs.breaker_tripped = True
    obs.breaker_reason = "Stesso errore ripetuto 2 volte"
    dec_consult = evaluate_tier0(req_file, cfg, obs)
    assert dec_consult is not None
    assert dec_consult.mode == ExecutionMode.CONSULT_THEN_WORKER


@pytest.mark.asyncio
async def test_residency_remote_architect_never_evicts_worker() -> None:
    evict_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal evict_calls
        if str(request.url).endswith("/api/generate"):
            evict_calls += 1
        return httpx.Response(200, json={"models": []})

    transport = httpx.MockTransport(handler)
    cfg = _make_config(architect_is_local=False)

    async with httpx.AsyncClient(transport=transport) as client:
        res = ResidencyManager(client)
        async with res.acquire_tier(TierName.WORKER_FAST, cfg) as sw_w:
            assert sw_w is False
            async with res.acquire_tier(TierName.ARCHITECT_MOE, cfg, is_consult=True) as sw_a:
                assert sw_a is False
        assert evict_calls == 0


def test_config_env_expansion_and_bootstrap_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_ARCH_KEY", "sk-secret-123")
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text(
        """
tiers:
  worker_fast:
    backend: ollama
    base_url: "http://127.0.0.1:11434/v1"
    model: "gemma4:12b"
  architect_moe:
    backend: openai_compat
    is_local: false
    base_url: "${TEST_URL:-https://openrouter.ai/api/v1}"
    model: "anthropic/claude-sonnet-5.5"
    api_key: "${TEST_ARCH_KEY}"
""",
        encoding="utf-8",
    )
    mgr = ConfigManager(cfg_file)
    arch = mgr.current.tiers[TierName.ARCHITECT_MOE]
    assert arch.api_key == "sk-secret-123"
    assert arch.base_url == "https://openrouter.ai/api/v1"

    seeds = load_seed_examples(Path("seeds/laya_bootstrap_it_en.jsonl"))
    assert len(seeds) >= 25
    assert all("state" in s and "labels" in s for s in seeds)


@pytest.mark.asyncio
async def test_proxy_applies_tool_trim_thinking_cap_fallback_and_telemetry() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        if "openrouter.ai" in str(request.url):
            return httpx.Response(502, text="Bad Gateway")
        return httpx.Response(
            200,
            json={"id": "chatcmpl-1", "choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    transport = httpx.MockTransport(handler)
    cfg = _make_config(architect_is_local=False)
    db = TelemetryDB(":memory:")

    async with httpx.AsyncClient(transport=transport) as client:
        proxy = InferenceProxy(
            client=client,
            residency=ResidencyManager(client),
            pruner=MonotonicContextPruner(),
            consultant=ArchitectConsultant(client),
            telemetry=db,
            tool_trimmer=CacheSafeToolTrimmer(),
        )
        req = ChatCompletionRequest(
            messages=[{"role": "user", "content": "fix veloce"}],
            tools=_sample_tools(),
            max_tokens=8192,
            stream=False,
        )
        decision = RouteDecision(
            decided_tier=TierName.ARCHITECT_MOE,
            executed_tier=TierName.ARCHITECT_MOE,
            source=RoutingSource.SYSTEM1_LAYA,
            p_architect=0.80,
            reason="test escalation",
            router_latency_ms=12.0,
            complexity=ComplexityClass.TRIVIAL,
            tool_profile=ToolProfile.CORE,
            thinking_enabled=False,
            max_tokens_cap=768,
        )
        resp = await proxy.execute("req-fb", "sess-fb", req, decision, cfg, 500, False, probe_snippet="test")
        assert resp.status_code == 200
        assert resp.headers["X-SysRouter-Fallback"] == "true"
        assert resp.headers["X-SysRouter-Executed-Tier"] == "worker_fast"
        assert resp.headers["X-SysRouter-Tool-Profile"] == "core"
        assert int(resp.headers["X-SysRouter-Saved-Tool-Tokens"]) > 200

        # Verifica che sul worker Ollama siano stati applicati max_tokens=768, think=False e solo 3 core tools
        worker_payload = captured_payloads[-1]
        assert worker_payload["max_tokens"] == 768
        assert worker_payload["think"] is False
        assert len(worker_payload["tools"]) == 3

        await db.label_previous_turn("req-fb", had_error=True, repeated_error=True)
        report = await db.get_calibration_report(retrain_min_samples=1)
        assert report["token_savings"]["total_saved_tool_tokens"] > 200
        assert report["token_savings"]["retrain_recommended"] is True

    db.close()


# ---------------------------------------------------------------------------
# 7. ResourceOptimizer (AI Focus Mode): safety allowlist, throttle/terminate/boost/restore
# ---------------------------------------------------------------------------


def test_resource_optimizer_safety_and_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from app.config import OptimizerAction, OptimizerConfig
    from app.system.optimizer import GpuSnapshot, ResourceOptimizer

    opt = ResourceOptimizer()
    cfg = OptimizerConfig(
        # Anche se qualcuno per sbaglio mettesse "explorer" o "code" tra le closable_apps,
        # i hard-guard OS/protected DEVONO impedirne chiusura o sospensione!
        heavy_background_apps=["chrome", "discord", "explorer", "code"],
        closable_apps=["discord", "explorer", "code"],
    )

    fake_gpu = GpuSnapshot(
        available=True,
        name="RTX 5070 Ti Laptop",
        vram_total_mb=12288,
        vram_used_mb=3500,
        vram_free_mb=8788,
        gpu_util_pct=15,
        temp_c=52,
        per_pid_vram_mb={1001: 400, 2001: 950, 2002: 600, 3001: 1200},
    )

    class FakeProc:
        def __init__(self, pid: int, name: str, rss_mb: float) -> None:
            self.pid = pid
            self.info = {
                "pid": pid,
                "name": name,
                "memory_info": SimpleNamespace(rss=int(rss_mb * 1024 * 1024)),
                "cpu_percent": 5.0,
            }
            self._nice = 0
            self.suspended = False
            self.terminated = False

        def nice(self, val: int | None = None) -> int:
            if val is not None:
                self._nice = val
            return self._nice

        def suspend(self) -> None:
            self.suspended = True

        def resume(self) -> None:
            self.suspended = False

        def terminate(self) -> None:
            self.terminated = True

    fake_procs = {
        1001: FakeProc(1001, "explorer.exe", 200),
        1002: FakeProc(1002, "Code.exe", 900),
        2001: FakeProc(2001, "chrome.exe", 2800),     # heavy ma NON closable -> deve scendere a throttle
        2002: FakeProc(2002, "Discord.exe", 650),     # heavy E closable -> terminabile in mode=terminate
        3001: FakeProc(3001, "ollama.exe", 400),      # LLM target -> boosted!
    }

    monkeypatch.setattr(opt, "_query_nvidia_smi", lambda: fake_gpu)
    monkeypatch.setattr("psutil.process_iter", lambda attrs=None: list(fake_procs.values()))
    monkeypatch.setattr("psutil.Process", lambda pid: fake_procs[pid])

    # 1. Dry-run in mode=terminate: explorer e Code mai toccati; Discord -> terminate; Chrome -> throttle; Ollama -> boost
    dry = opt.optimize(cfg, action=OptimizerAction.TERMINATE, dry_run=True)
    affected_by_name = {r["name"]: r for r in dry["affected"]}
    assert "explorer.exe" not in affected_by_name
    assert "Code.exe" not in affected_by_name
    assert affected_by_name["Discord.exe"]["planned_action"] == "terminate"
    assert affected_by_name["chrome.exe"]["planned_action"] == "throttle"
    assert any(b["name"] == "ollama.exe" for b in dry["boosted"])
    assert fake_procs[2002].terminated is False

    # 2. Apply in mode=suspend + restore(): sospende Discord e Chrome, potenzia Ollama, poi ripristina tutto
    applied = opt.optimize(cfg, action=OptimizerAction.SUSPEND, dry_run=False)
    assert applied["affected_count"] == 2
    assert fake_procs[2001].suspended is True
    assert fake_procs[2002].suspended is True
    assert fake_procs[1001].suspended is False
    assert fake_procs[1002].suspended is False

    restored = opt.restore()
    assert restored["restored_count"] >= 2
    assert fake_procs[2001].suspended is False
    assert fake_procs[2002].suspended is False

