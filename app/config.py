from __future__ import annotations

import os
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from app.schemas import TierName

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")


def _expand_env_vars(value: Any) -> Any:
    """Espande ricorsivamente ${VAR} e ${VAR:-default} nei valori stringa della config."""
    if isinstance(value, str):
        def _repl(match: re.Match[str]) -> str:
            var_name, default = match.group(1), match.group(2)
            env_val = os.getenv(var_name)
            if env_val is not None:
                return env_val
            return default if default is not None else ""
        return _ENV_VAR_PATTERN.sub(_repl, value)
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    return value


class BackendKind(StrEnum):
    OLLAMA = "ollama"
    OPENAI_COMPAT = "openai_compat"
    LLAMA_CPP = "llama_cpp"


class RoutingMode(StrEnum):
    DUAL_TIER = "dual_tier"
    UNIFIED = "unified"


class System1Engine(StrEnum):
    LAYA = "laya"
    OLLAMA_LOGPROBS = "ollama_logprobs"


class ThinkingParamMode(StrEnum):
    NONE = "none"
    OLLAMA_THINK = "ollama_think"
    REASONING_EFFORT = "reasoning_effort"
    LLAMA_CHAT_TEMPLATE_KWARGS = "llama_chat_template_kwargs"


class TierConfig(BaseModel):
    backend: BackendKind
    base_url: str
    model: str
    derived_alias: str | None = None
    num_ctx: int | None = None
    api_key: str = "local"
    timeout_s: float = 120.0
    is_local: bool = True
    thinking_param_mode: ThinkingParamMode = ThinkingParamMode.NONE
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @property
    def effective_model(self) -> str:
        return self.derived_alias or self.model


class System1Config(BaseModel):
    enabled: bool = True
    engine: System1Engine = System1Engine.LAYA
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:0.8b"
    laya_endpoint: str | None = None
    laya_model: str = "convaiinnovations/laya"
    laya_variant: str | None = None
    laya_subfolder: str = "multilingual"
    laya_checkpoint_path: str | None = "models/laya_router"
    laya_calibration_path: str | None = "models/laya_calibration.json"
    laya_warmup_on_start: bool = True
    laya_device: str = "cpu"
    laya_cpu_threads: int = 8
    bootstrap_seeds_path: str = "seeds/laya_bootstrap_it_en.jsonl"
    retrain_min_labeled_samples: int = 300
    timeout_s: float = 3.0
    keep_alive: int | str = -1
    num_gpu: int = 0
    num_ctx: int = 2048
    # Policy a 3 zone Anti-Swap VRAM (dual_tier) e Safe Bump (unified):
    worker_direct_max_prob: float = 0.50
    architect_prob_threshold: float = 0.75
    abstain_margin: float = 0.12
    error_severity_threshold: float = 0.65
    temperature_effort: float = 1.0
    temperature_error_severity: float = 1.0
    consult_before_escalate: bool = True
    max_consults_before_escalate: int = 1
    trivial_prob_threshold: float = 0.65
    tool_trim_prob_threshold: float = 0.65
    aggressive_prune_prob_threshold: float = 0.70

    @model_validator(mode="after")
    def _sync_legacy_variant(self) -> System1Config:
        if self.laya_variant and self.laya_subfolder == "multilingual":
            self.laya_subfolder = self.laya_variant
        return self


class ToolTrimmingConfig(BaseModel):
    """Taglio cache-safe degli schemi JSON dei tool per risparmiare 3-8k token in input."""
    enabled: bool = True
    cache_safe_session_lock: bool = True
    allow_drop_on_short_turns: int = 3
    core_tools: list[str] = Field(
        default_factory=lambda: [
            "read_file",
            "view_file",
            "replace_in_file",
            "replace_file_content",
            "edit_file",
            "apply_diff",
            "write_to_file",
            "execute_command",
            "run_command",
            "bash",
            "search_files",
            "grep",
            "list_files",
            "glob",
        ]
    )


class ThinkingOverrideMode(StrEnum):
    AUTO = "auto"
    ON = "on"
    OFF = "off"


class OutputBudgetConfig(BaseModel):
    """Profilo adattivo a 3 livelli (+ worker_think) per max_tokens e thinking budget."""
    enabled: bool = True
    apply_max_tokens_cap: bool = True
    trivial_max_tokens: int | None = 768
    standard_max_tokens: int | None = 2048
    worker_think_max_tokens: int | None = 3072
    deep_max_tokens: int | None = 6144
    trivial_thinking: bool = False
    standard_thinking: bool = False
    worker_think_thinking: bool = True
    deep_thinking: bool = True
    thinking_override: ThinkingOverrideMode = ThinkingOverrideMode.AUTO
    strip_stray_think_when_disabled: bool = True


class ThinkingBudgetConfig(BaseModel):
    """Controllo cache-safe lato sampler per llama-server via thinking_budget_tokens (0 / N / -1)."""
    enabled: bool = False
    trivial_tokens: int = Field(default=0, ge=-1)
    standard_tokens: int = Field(default=1024, ge=-1)
    deep_tokens: int = Field(default=-1, ge=-1)


class UnifiedRulesConfig(BaseModel):
    """Regole deterministiche Fase 1 per routing 3-livelli in RoutingMode.UNIFIED (baseline da battere)."""
    enabled: bool = True
    trivial_max_chars: int = Field(default=180, ge=20)
    deep_min_chars: int = Field(default=700, ge=100)
    deep_min_files: int = Field(default=3, ge=1)
    deep_min_code_blocks: int = Field(default=2, ge=1)
    deep_min_err_streak: int = Field(default=2, ge=1)
    overrouted_min_thinking_tokens: int = Field(default=1000, ge=100)
    overrouted_max_output_tokens: int = Field(default=150, ge=10)


class ResidencyConfig(BaseModel):
    evict_worker_on_architect: bool = True
    evict_worker_on_consult: bool = True
    ollama_url: str = "http://127.0.0.1:11434"
    architect_release_url: str | None = None
    architect_release_cmd: str | None = None
    evict_verify_timeout_s: float = 4.0


class SessionConfig(BaseModel):
    max_sessions: int = 256
    ttl_s: float = 7200.0
    failure_threshold: int = 2
    clean_turns_to_demote: int = 3
    error_patterns: list[str] = Field(default_factory=list)


class ConsultConfig(BaseModel):
    enabled: bool = True
    max_brief_tokens: int = 3600
    max_advice_tokens: int = 450
    timeout_s: float = 180.0


class PruningConfig(BaseModel):
    enabled: bool = True
    keep_recent_turns: int = 6
    epoch_stride: int = 4
    min_tokens_to_prune: int = 350
    never_prune_file_reads: bool = True


class OptimizerAction(StrEnum):
    THROTTLE = "throttle"      # Abbassa priorità CPU/IO (zero perdita stato)
    SUSPEND = "suspend"        # Sospende temporaneamente (reversibile con restore)
    TERMINATE = "terminate"    # Chiude gentilmente i processi nella lista chiudibili


class OptimizerConfig(BaseModel):
    """Ottimizzatore risorse GPU/CPU/RAM ('AI Focus Mode') per dare priorità massima agli LLM."""
    enabled: bool = True
    auto_optimize_on_start: bool = False
    state_file: str = ".runtime/ai_focus_state.json"
    default_action: OptimizerAction = OptimizerAction.THROTTLE
    min_free_vram_mb: int = 9000
    min_free_ram_mb: int = 10000
    boost_llm_priority: bool = True
    # Processi MAI toccabili (safety hard-guard: OS, IDE, terminali, motori LLM)
    protected_processes: list[str] = Field(
        default_factory=lambda: [
            "ollama",
            "ollama_llama_server",
            "llama-server",
            "llama-cli",
            "colibri",
            "coli",
            "uvicorn",
            "python",
            "python3",
            "code",
            "cursor",
            "antigravity",
            "windowsterminal",
            "wt",
            "wezterm-gui",
            "alacritty",
            "kitty",
            "pwsh",
            "powershell",
            "cmd",
            "bash",
            "zsh",
            "tmux",
            "node",
            "git",
            "explorer",
            "dwm",
            "csrss",
            "wininit",
            "services",
            "lsass",
            "svchost",
            "system",
            "systemd",
            "xorg",
            "xwayland",
            "gnome-shell",
            "kwin_wayland",
            "sshd",
        ]
    )
    # Processi LLM/router a cui dare priorità alta
    boost_processes: list[str] = Field(
        default_factory=lambda: [
            "ollama",
            "ollama_llama_server",
            "llama-server",
            "colibri",
            "uvicorn",
        ]
    )
    # App pesanti su GPU/RAM tipiche di laptop Windows/Linux che rubano VRAM/RAM in background
    heavy_background_apps: list[str] = Field(
        default_factory=lambda: [
            "chrome",
            "msedge",
            "brave",
            "firefox",
            "opera",
            "discord",
            "slack",
            "spotify",
            "ms-teams",
            "teams",
            "obs64",
            "obs",
            "steam",
            "steamwebhelper",
            "epicgameslauncher",
            "wallpaper32",
            "wallpaper64",
            "omencommandcenter",
            "omenhub",
            "nvidia broadcast",
            "onedrive",
            "dropbox",
            "telegram",
            "whatsapp",
        ]
    )
    # Processi pesanti che possono essere chiusi con --mode terminate (sottoinsieme sicuro di app chiudibili)
    closable_apps: list[str] = Field(
        default_factory=lambda: [
            "discord",
            "spotify",
            "steam",
            "steamwebhelper",
            "epicgameslauncher",
            "wallpaper32",
            "wallpaper64",
            "omencommandcenter",
            "omenhub",
            "obs64",
            "obs",
            "nvidia broadcast",
        ]
    )


class CloudBrainConfig(BaseModel):
    """Configurazione di un modello di ricerca/compilazione su NVIDIA Build (NIM Free)."""

    model: str
    max_tokens: int = Field(default=2048, ge=128, le=16384)
    timeout_s: float = Field(default=90.0, gt=1.0, le=600.0)
    temperature: float | None = Field(default=0.2, ge=0.0, le=2.0)
    omit_sampling_params: bool = False
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OrchestratorConfig(BaseModel):
    """Orchestratore ibrido: Laya CPU -> NVIDIA Build Free (Nemotron/Kimi) -> Staged Packet -> Qwen4 Locale."""

    enabled: bool = True
    jobs_db_path: str = ".runtime/orchestrator_jobs.db"
    local_model_profile: str = "qwen4-35b-a3b"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    nvidia_api_key: str = ""
    nemotron: CloudBrainConfig = Field(
        default_factory=lambda: CloudBrainConfig(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            max_tokens=2048,
            timeout_s=90.0,
            temperature=0.2,
            omit_sampling_params=False,
        )
    )
    kimi: CloudBrainConfig = Field(
        default_factory=lambda: CloudBrainConfig(
            model="moonshotai/kimi-k3.1-pro",
            max_tokens=2500,
            timeout_s=120.0,
            temperature=None,
            omit_sampling_params=True,
        )
    )
    auto_skip_cloud_on_trivial: bool = True
    redact_local_packets: bool = True
    privacy_force_local_tags: list[str] = Field(
        default_factory=lambda: ["redteam", "pentest", "local-only", "secret-scan"]
    )
    pinned_forbidden_actions: list[str] = Field(
        default_factory=lambda: [
            "Never expose .env files, API keys, tokens, or private credentials.",
            "Never run destructive commands outside the explicit task scope.",
            "Never introduce unrequested external dependencies.",
            "Never silently swallow exceptions or skip required error handling.",
        ]
    )


class RouterConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 4000
    routing_mode: RoutingMode = RoutingMode.DUAL_TIER
    active_backend: str | None = None
    backends_dir: str = "backends"
    virtual_model_name: str = "sysrouter/auto"
    shadow_mode: bool = False
    sqlite_path: str = "sysrouter_telemetry.db"
    store_probe_for_training: bool = True
    tps_alert_threshold: float = 20.0
    system1: System1Config = Field(default_factory=System1Config)
    tool_trimming: ToolTrimmingConfig = Field(default_factory=ToolTrimmingConfig)
    output_budget: OutputBudgetConfig = Field(default_factory=OutputBudgetConfig)
    thinking_budget: ThinkingBudgetConfig = Field(default_factory=ThinkingBudgetConfig)
    unified_rules: UnifiedRulesConfig = Field(default_factory=UnifiedRulesConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    residency: ResidencyConfig = Field(default_factory=ResidencyConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    consult: ConsultConfig = Field(default_factory=ConsultConfig)
    pruning: PruningConfig = Field(default_factory=PruningConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    architect_keywords: list[str] = Field(default_factory=list)
    tiers: dict[TierName, TierConfig]

    @model_validator(mode="after")
    def _validate_tiers_for_mode(self) -> RouterConfig:
        if TierName.WORKER_FAST not in self.tiers:
            raise ValueError("La configurazione richiede sempre il tier 'worker_fast'.")
        return self


class ConfigManager:
    def __init__(self, path: str | Path | None = None) -> None:
        resolved = path or os.getenv("SYSROUTER_CONFIG", "config.yaml")
        self._path = Path(resolved)
        self._active_backend: Any = None
        self._config: RouterConfig = self._load()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def current(self) -> RouterConfig:
        return self._config

    @property
    def active_backend(self) -> Any:
        return self._active_backend

    def _load(self) -> RouterConfig:
        from app.backends.registry import (
            apply_backend_to_router_config,
            rebase_backend_endpoints,
            resolve_active_backend,
        )

        raw = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        expanded = _expand_env_vars(raw)
        cfg = RouterConfig.model_validate(expanded)
        spec = resolve_active_backend(cfg)
        self._active_backend = spec
        if spec is not None:
            cfg = apply_backend_to_router_config(cfg, spec)
            worker_url = cfg.tiers[TierName.WORKER_FAST].base_url
            self._active_backend = rebase_backend_endpoints(spec, worker_url)
        return cfg

    def reload(self) -> tuple[RouterConfig, RouterConfig]:
        old = self._config
        self._config = self._load()
        return old, self._config

