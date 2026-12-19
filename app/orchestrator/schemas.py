from __future__ import annotations

import re
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

JOB_ID_PATTERN = r"^[a-f0-9]{8,32}$"
_JOB_ID_RE = re.compile(JOB_ID_PATTERN)


def validate_job_id(job_id: str) -> str:
    """Validate job_id strictly to prevent HTTP path traversal or header/URL injection."""
    clean = job_id.strip()
    if not _JOB_ID_RE.fullmatch(clean):
        raise ValueError(f"job_id non valido: '{job_id}' (attesi 8-32 caratteri esadecimali minuscoli).")
    return clean


class OrchestratorError(Exception):
    """Base typed exception for hybrid orchestration failures."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class CloudBrainError(OrchestratorError):
    """Raised when NVIDIA Build Free cloud brains fail or are misconfigured."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message, status_code=status_code)


class LocalExecutorError(OrchestratorError):
    """Raised when the local OpenUncensored Qwen4 backend fails or is unreachable."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message, status_code=status_code)


class JobNotFoundError(OrchestratorError):
    """Raised when a requested staged job ID does not exist."""

    def __init__(self, job_id: str) -> None:
        super().__init__(f"Job '{job_id}' non trovato.", status_code=404)


class JobStateError(OrchestratorError):
    """Raised on invalid state transitions (e.g. proceeding a cancelled job)."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=409)


class BrainChoice(StrEnum):
    AUTO = "auto"
    NEMOTRON = "nemotron"
    KIMI = "kimi"
    BOTH = "both"
    LOCAL_ONLY = "local_only"


class JobStatus(StrEnum):
    STAGED = "staged"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AuditSeverity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class StagedRouteInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    brain_requested: BrainChoice
    brain_selected: BrainChoice
    complexity: str
    local_thinking_budget_tokens: int | None
    privacy_local_only: bool
    privacy_triggers: tuple[str, ...] = ()
    router_source: str
    router_latency_ms: float
    reason: str


class LocalExecutionPacket(BaseModel):
    model_config = ConfigDict(frozen=True)

    target_model: str = "qwen4-35b-a3b"
    goal: str = Field(min_length=1)
    constraints: tuple[str, ...] = ()
    steps: tuple[str, ...] = Field(min_length=1)
    acceptance_criteria: tuple[str, ...] = ()
    forbidden_actions: tuple[str, ...] = ()
    context_notes: str = ""
    compiled_system_prompt: str = Field(min_length=1)
    compiled_user_prompt: str = Field(min_length=1)
    estimated_prompt_tokens: int = Field(ge=1)


class AuditFinding(BaseModel):
    model_config = ConfigDict(frozen=True)

    severity: AuditSeverity
    code: str
    message: str


class ExecutionResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    local_model: str
    thinking_budget_tokens: int | None
    local_latency_ms: float
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    output_text: str
    reasoning_excerpt: str = ""
    audit_findings: tuple[AuditFinding, ...] = ()


class StagedJob(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    status: JobStatus
    created_at: float
    updated_at: float
    user_prompt: str
    context_excerpt: str = ""
    route: StagedRouteInfo
    cloud_model_used: str | None = None
    cloud_latency_ms: float = 0.0
    cloud_failover_chain: tuple[str, ...] = ()
    human_summary_it: str
    risks_it: tuple[str, ...] = ()
    packet: LocalExecutionPacket
    result: ExecutionResult | None = None
    error_message: str | None = None


class PlanRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    prompt: str = Field(min_length=1, max_length=32000)
    context: str = Field(default="", max_length=60000)
    brain: BrainChoice = BrainChoice.AUTO
    local_only: bool = False
    thinking_budget_override: int | None = Field(default=None, ge=-1, le=32768)
    extra_constraints: list[str] = Field(default_factory=list, max_length=20)
    session_id: str | None = Field(default=None, max_length=128)


class ReviseJobRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    goal: str | None = Field(default=None, min_length=1, max_length=4000)
    append_steps: list[str] = Field(default_factory=list, max_length=15)
    replace_steps: list[str] | None = Field(default=None, max_length=30)
    add_constraints: list[str] = Field(default_factory=list, max_length=15)
    context_notes: str | None = Field(default=None, max_length=16000)
    thinking_budget_override: int | None = Field(default=None, ge=-1, le=32768)
    cancel: bool = False

    @model_validator(mode="after")
    def _validate_steps_non_empty(self) -> ReviseJobRequest:
        if self.cancel:
            return self
        if self.replace_steps is not None:
            non_empty = [s for s in (*self.replace_steps, *self.append_steps) if s.strip()]
            if not non_empty:
                raise ValueError("replace_steps non può essere vuoto senza append_steps validi.")
        return self


class ProceedRequest(BaseModel):
    thinking_budget_override: int | None = Field(default=None, ge=-1, le=32768)
    max_tokens: int | None = Field(default=None, ge=64, le=16384)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class AuditReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    job_id: str
    status: JobStatus
    brain_selected: BrainChoice
    cloud_model_used: str | None
    local_model: str | None
    thinking_budget_tokens: int | None
    cloud_latency_ms: float
    local_latency_ms: float
    has_errors: bool
    has_warnings: bool
    findings: tuple[AuditFinding, ...]
    output_preview: str
    verdict: Literal["ready_for_approval", "clean", "needs_review", "failed", "cancelled"]
