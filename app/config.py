from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from app.schemas import TierName


class BackendKind(StrEnum):
    OLLAMA = "ollama"
    OPENAI_COMPAT = "openai_compat"


class TierConfig(BaseModel):
    backend: BackendKind
    base_url: str
    model: str
    derived_alias: str | None = None
    num_ctx: int | None = None
    api_key: str = "local"
    timeout_s: float = 120.0

    @property
    def effective_model(self) -> str:
        return self.derived_alias or self.model


class System1Config(BaseModel):
    enabled: bool = True
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3:1.7b"
    timeout_s: float = 3.0
    keep_alive: int | str = -1
    num_gpu: int = 0
    num_ctx: int = 2048
    architect_prob_threshold: float = 0.65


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
    max_advice_tokens: int = 550
    timeout_s: float = 180.0


class PruningConfig(BaseModel):
    enabled: bool = True
    keep_recent_turns: int = 6
    epoch_stride: int = 4
    min_tokens_to_prune: int = 350
    never_prune_file_reads: bool = True


class RouterConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 4000
    virtual_model_name: str = "sysrouter/auto"
    shadow_mode: bool = False
    sqlite_path: str = "sysrouter_telemetry.db"
    system1: System1Config = Field(default_factory=System1Config)
    residency: ResidencyConfig = Field(default_factory=ResidencyConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    consult: ConsultConfig = Field(default_factory=ConsultConfig)
    pruning: PruningConfig = Field(default_factory=PruningConfig)
    architect_keywords: list[str] = Field(default_factory=list)
    tiers: dict[TierName, TierConfig]


class ConfigManager:
    def __init__(self, path: str | Path = "config.yaml") -> None:
        self._path = Path(path)
        self._config: RouterConfig = self._load()

    @property
    def current(self) -> RouterConfig:
        return self._config

    def _load(self) -> RouterConfig:
        raw = yaml.safe_load(self._path.read_text(encoding="utf-8"))
        return RouterConfig.model_validate(raw)

    def reload(self) -> tuple[RouterConfig, RouterConfig]:
        old = self._config
        self._config = self._load()
        return old, self._config
