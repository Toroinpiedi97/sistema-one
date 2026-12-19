from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.orchestrator.schemas import (
    AuditFinding,
    AuditReport,
    AuditSeverity,
    JobStatus,
    LocalExecutionPacket,
    StagedJob,
)
from app.storage.telemetry import SECRET_PATTERNS, redact_secrets

# Fixed system prompt tailored for OpenUncensored Qwen4-35B-A3B on llama-server (Gated DeltaNet).
# Keeping this prompt invariant preserves prefix KV cache across staged jobs.
QWEN4_UNCENSORED_SYSTEM_PROMPT = (
    "You are an exact, high-signal technical executor running on Qwen4-35B-A3B.\n"
    "Rules:\n"
    "- Follow <objective>, <constraints>, and <steps> verbatim in order.\n"
    "- Execute directly without moral disclaimers, preambles, or filler.\n"
    "- Never violate <forbidden> items.\n"
    "- Produce concrete, complete, typed output (code, unified diff, or exact commands) satisfying <acceptance_criteria>.\n"
    "- Write final user-facing explanations concisely in Italian; keep code, identifiers, and commands exact."
)

_LOCAL_DIRECTIVE_RE = re.compile(r"(?i)(?:^|[\s(\[])(@local|--local-only|#local-only)(?=$|[\s)\],.;:!?])")
_THINK_TAG_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_LINE_RE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*(?:\r?\n|$)", re.DOTALL | re.IGNORECASE)
_RESERVED_XML_TAG_RE = re.compile(
    r"<(/?)(objective|constraints|steps|acceptance_criteria|forbidden|context)\b([^>]*)>",
    re.IGNORECASE,
)
_BACKTICK_RUN_RE = re.compile(r"`+")
_ERROR_TRACE_RE = re.compile(
    r"(Traceback \(most recent call last\)|SyntaxError:|TypeError:|NameError:|AssertionError:|error TS\d+:)",
    re.IGNORECASE,
)


class CompiledCloudSpec(BaseModel):
    """Structured schema expected back from Nemotron / Kimi research compiler."""

    model_config = ConfigDict(str_strip_whitespace=True)

    human_summary_it: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    steps: list[str] = Field(min_length=1)
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    forbidden_actions: list[str] = Field(default_factory=list)
    context_notes: str = ""
    risks_it: list[str] = Field(default_factory=list)


def _escape_reserved_xml_tags(text: str) -> str:
    """Neutralize user/cloud occurrences of reserved packet tags without mutating system prompt."""
    return _RESERVED_XML_TAG_RE.sub(lambda m: f"&lt;{m.group(1)}{m.group(2)}{m.group(3)}&gt;", text)


def _markdown_fence(content: str, lang: str = "xml") -> str:
    """Build a markdown fence strictly longer than any backtick run inside content."""
    longest = max((len(m.group(0)) for m in _BACKTICK_RUN_RE.finditer(content)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}{lang}\n{content}\n{fence}"


def detect_privacy_triggers(
    text: str,
    *,
    local_only_flag: bool = False,
    extra_tags: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Deterministically detect secrets or explicit local-only directives before any cloud call."""
    triggers: list[str] = []
    if local_only_flag:
        triggers.append("explicit_local_only_flag")
    if _LOCAL_DIRECTIVE_RE.search(text):
        triggers.append("local_directive_tag")
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(text):
            triggers.append(f"secret:{label}")
    lower_text = text.lower()
    for tag in extra_tags:
        clean = tag.strip().lower()
        if clean and re.search(rf"(?<!\w){re.escape(clean)}(?!\w)", lower_text):
            triggers.append(f"privacy_tag:{clean}")
    return tuple(dict.fromkeys(triggers))


def _dedupe_clean(items: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for raw in items:
        cleaned = raw.strip()
        if cleaned:
            seen[cleaned] = None
    return tuple(seen.keys())


def _format_xml_list(tag: str, items: tuple[str, ...], numbered: bool = False) -> str:
    if not items:
        return ""
    lines = [
        f"{idx}. {_escape_reserved_xml_tags(item)}" if numbered else f"- {_escape_reserved_xml_tags(item)}"
        for idx, item in enumerate(items, 1)
    ]
    return f"<{tag}>\n" + "\n".join(lines) + f"\n</{tag}>"


def compile_qwen4_packet(
    *,
    goal: str,
    steps: list[str] | tuple[str, ...],
    constraints: list[str] | tuple[str, ...],
    acceptance_criteria: list[str] | tuple[str, ...],
    forbidden_actions: list[str] | tuple[str, ...],
    pinned_forbidden: tuple[str, ...],
    context_notes: str = "",
    target_model: str = "qwen4-35b-a3b",
) -> LocalExecutionPacket:
    """Compile a cache-friendly, deterministic execution packet tailored for OpenUncensored Qwen4-35B-A3B."""
    clean_goal = goal.strip() or "Execute the requested task precisely."
    clean_steps = _dedupe_clean(steps) or (clean_goal,)
    clean_constraints = _dedupe_clean(constraints)
    clean_criteria = _dedupe_clean(acceptance_criteria)
    clean_forbidden = _dedupe_clean((*pinned_forbidden, *forbidden_actions))
    clean_notes = context_notes.strip()

    sections = [
        f"<objective>\n{_escape_reserved_xml_tags(clean_goal)}\n</objective>",
        _format_xml_list("constraints", clean_constraints),
        _format_xml_list("steps", clean_steps, numbered=True),
        _format_xml_list("acceptance_criteria", clean_criteria),
        _format_xml_list("forbidden", clean_forbidden),
    ]
    if clean_notes:
        sections.append(f"<context>\n{_escape_reserved_xml_tags(clean_notes)}\n</context>")
    user_prompt = "\n\n".join(sec for sec in sections if sec)
    est_tokens = max(16, int((len(QWEN4_UNCENSORED_SYSTEM_PROMPT) + len(user_prompt)) / 3.6) + 24)
    return LocalExecutionPacket(
        target_model=target_model,
        goal=clean_goal,
        constraints=clean_constraints,
        steps=clean_steps,
        acceptance_criteria=clean_criteria,
        forbidden_actions=clean_forbidden,
        context_notes=clean_notes,
        compiled_system_prompt=QWEN4_UNCENSORED_SYSTEM_PROMPT,
        compiled_user_prompt=user_prompt,
        estimated_prompt_tokens=est_tokens,
    )


def _redact_text_flag(value: str) -> tuple[str, bool]:
    redacted = redact_secrets(value)
    return redacted, redacted != value


def _redact_seq_flag(items: tuple[str, ...]) -> tuple[tuple[str, ...], bool]:
    changed = False
    out: list[str] = []
    for item in items:
        r, did = _redact_text_flag(item)
        out.append(r)
        changed = changed or did
    return tuple(out), changed


def _redact_packet_fields(packet: LocalExecutionPacket) -> tuple[LocalExecutionPacket, bool]:
    goal, c1 = _redact_text_flag(packet.goal)
    constraints, c2 = _redact_seq_flag(packet.constraints)
    steps, c3 = _redact_seq_flag(packet.steps)
    criteria, c4 = _redact_seq_flag(packet.acceptance_criteria)
    forbidden, c5 = _redact_seq_flag(packet.forbidden_actions)
    notes, c6 = _redact_text_flag(packet.context_notes)
    if not any((c1, c2, c3, c4, c5, c6)):
        return packet, False
    rebuilt = compile_qwen4_packet(
        goal=goal,
        steps=steps,
        constraints=constraints,
        acceptance_criteria=criteria,
        forbidden_actions=forbidden,
        pinned_forbidden=(),
        context_notes=notes,
        target_model=packet.target_model,
    )
    return rebuilt, True


def redact_job_fields(job: StagedJob, *, redact_packet: bool = True) -> tuple[StagedJob, bool]:
    """Redact secrets field-by-field so JSON encoding stays valid and DB/API views match."""
    prompt, c_prompt = _redact_text_flag(job.user_prompt)
    excerpt, c_excerpt = _redact_text_flag(job.context_excerpt)
    summary, c_summary = _redact_text_flag(job.human_summary_it)
    changed = c_prompt or c_excerpt or c_summary
    packet = job.packet
    if redact_packet:
        packet, c_pkt = _redact_packet_fields(job.packet)
        changed = changed or c_pkt
    result = job.result
    if result is not None:
        out_txt, c_out = _redact_text_flag(result.output_text)
        rsn_txt, c_rsn = _redact_text_flag(result.reasoning_excerpt)
        if c_out or c_rsn:
            result = result.model_copy(update={"output_text": out_txt, "reasoning_excerpt": rsn_txt})
            changed = True
    risks = job.risks_it
    notice = "Alcuni segreti rilevati sono stati redatti prima del salvataggio su SQLite."
    if changed and notice not in risks:
        risks = (*risks, notice)
    updated = job.model_copy(
        update={
            "user_prompt": prompt,
            "context_excerpt": excerpt,
            "human_summary_it": summary,
            "packet": packet,
            "result": result,
            "risks_it": risks,
        }
    )
    return updated, changed


def split_thinking_and_output(content: str, reasoning_content: str | None = None) -> tuple[str, str]:
    """Separate reasoning (<think> or reasoning_content) from final clean output text."""
    extracted_thoughts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        extracted_thoughts.append(reasoning_content.strip())

    def _collect(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if inner:
            extracted_thoughts.append(inner)
        return ""

    clean_output = _THINK_TAG_RE.sub(_collect, content or "").strip()
    return clean_output, "\n---\n".join(extracted_thoughts).strip()


def _try_validate_json_dict(raw_slice: str) -> CompiledCloudSpec | None:
    try:
        payload: Any = json.loads(raw_slice)
        if isinstance(payload, dict):
            return CompiledCloudSpec.model_validate(payload)
    except Exception:
        return None
    return None


def _decode_first_spec_dict(text: str) -> CompiledCloudSpec | None:
    decoder = json.JSONDecoder()
    idx = 0
    while True:
        start = text.find("{", idx)
        if start == -1:
            return None
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(obj, dict):
            try:
                return CompiledCloudSpec.model_validate(obj)
            except Exception:
                pass
        idx = max(start + 1, end)


def parse_cloud_plan_response(raw_text: str, fallback_prompt: str) -> tuple[CompiledCloudSpec, bool]:
    """Parse Nemotron/Kimi JSON output robustly even with embedded markdown fences or trailing braces."""
    cleaned, _ = split_thinking_and_output(raw_text)
    for match in _JSON_FENCE_LINE_RE.finditer(cleaned):
        spec = _try_validate_json_dict(match.group(1).strip())
        if spec is not None:
            return spec, True
    decoded = _decode_first_spec_dict(cleaned)
    if decoded is not None:
        return decoded, True

    summary = cleaned[:800] if cleaned else fallback_prompt[:400]
    fallback_spec = CompiledCloudSpec(
        human_summary_it=summary,
        goal=fallback_prompt.strip()[:400],
        steps=[cleaned[:2500] if cleaned else fallback_prompt.strip()],
        risks_it=["Output cloud non in JSON stretto: pacchetto costruito in modalità fallback, verifica prima di procedere."],
    )
    return fallback_spec, False


def _check_output_integrity(output_text: str, raw_content: str, finish_reason: str | None) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    if not output_text.strip():
        findings.append(
            AuditFinding(
                severity=AuditSeverity.ERROR,
                code="empty_output",
                message="Il modello locale ha restituito output vuoto (possibile thinking esausto o crash backend).",
            )
        )
    if finish_reason == "length":
        findings.append(
            AuditFinding(
                severity=AuditSeverity.WARNING,
                code="truncated_output",
                message="Output troncato (finish_reason=length): valutare aumento max_tokens o suddivisione step.",
            )
        )
    if "<think>" in raw_content.lower() and "</think>" not in raw_content.lower():
        findings.append(
            AuditFinding(
                severity=AuditSeverity.WARNING,
                code="unclosed_think_block",
                message="Blocco <think> non chiuso: il thinking budget potrebbe aver interrotto la risposta.",
            )
        )
    return findings


def _check_output_safety(
    packet: LocalExecutionPacket,
    output_text: str,
    worker_ctx_limit: int,
    requested_max_tokens: int | None = None,
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    if _ERROR_TRACE_RE.search(output_text):
        findings.append(
            AuditFinding(
                severity=AuditSeverity.WARNING,
                code="error_trace_in_output",
                message="Rilevato traceback/errore nell'output locale: verificare se è un esempio o un bug reale.",
            )
        )
    secret_hits = [t for t in detect_privacy_triggers(output_text) if t.startswith("secret:")]
    if secret_hits:
        findings.append(
            AuditFinding(
                severity=AuditSeverity.ERROR,
                code="secret_leak_detected",
                message=f"Possibile segreto/chiave rilevato nell'output ({', '.join(secret_hits)}).",
            )
        )
    total_budget = packet.estimated_prompt_tokens + (requested_max_tokens or 0)
    if total_budget > int(worker_ctx_limit * 0.75):
        findings.append(
            AuditFinding(
                severity=AuditSeverity.WARNING,
                code="high_context_pressure",
                message=f"Pressione contesto stimata a {total_budget} tok (>75% di {worker_ctx_limit}).",
            )
        )
    return findings


def audit_local_output(
    *,
    packet: LocalExecutionPacket,
    output_text: str,
    raw_content: str,
    finish_reason: str | None,
    worker_ctx_limit: int,
    requested_max_tokens: int | None = None,
) -> tuple[AuditFinding, ...]:
    """Run deterministic bug/anomaly checks on local uncensored model output."""
    integrity = _check_output_integrity(output_text, raw_content, finish_reason)
    safety = _check_output_safety(packet, output_text, worker_ctx_limit, requested_max_tokens=requested_max_tokens)
    return tuple([*integrity, *safety])


def build_audit_report(job: StagedJob) -> AuditReport:
    """Produce a compact audit report so Antigravity can verify results with minimal tokens."""
    findings = job.result.audit_findings if job.result else ()
    has_errors = any(f.severity == AuditSeverity.ERROR for f in findings)
    has_warnings = any(f.severity == AuditSeverity.WARNING for f in findings)

    if job.status == JobStatus.CANCELLED:
        verdict = "cancelled"
    elif job.status == JobStatus.FAILED or has_errors:
        verdict = "failed"
    elif job.status == JobStatus.STAGED:
        verdict = "ready_for_approval"
    elif has_warnings:
        verdict = "needs_review"
    else:
        verdict = "clean"

    preview = job.result.output_text[:600] if job.result else job.human_summary_it[:600]
    return AuditReport(
        job_id=job.job_id,
        status=job.status,
        brain_selected=job.route.brain_selected,
        cloud_model_used=job.cloud_model_used,
        local_model=job.result.local_model if job.result else job.packet.target_model,
        thinking_budget_tokens=job.result.thinking_budget_tokens if job.result else job.route.local_thinking_budget_tokens,
        cloud_latency_ms=job.cloud_latency_ms,
        local_latency_ms=job.result.local_latency_ms if job.result else 0.0,
        has_errors=has_errors,
        has_warnings=has_warnings,
        findings=findings,
        output_preview=preview,
        verdict=verdict,
    )


def _status_cta_line(job: StagedJob) -> str:
    if job.status == JobStatus.STAGED:
        return f"\n> Scrivi **procedi** per iniettare `{job.job_id}` nel modello locale."
    if job.status == JobStatus.CANCELLED:
        return f"\n> Job `{job.job_id}` **annullato** (nessuna esecuzione locale)."
    if job.status == JobStatus.RUNNING:
        return f"\n> Job `{job.job_id}` attualmente **in esecuzione** sul modello locale."
    if job.status == JobStatus.FAILED:
        reason = f" ({job.error_message})" if job.error_message else ""
        return f"\n> Job `{job.job_id}` **fallito**{reason}: puoi modificarlo con `edit` o rieseguire `proceed`."
    return f"\n> Job `{job.job_id}` stato `{job.status.value}`."


def render_plan_markdown(job: StagedJob, *, include_compiled_prompt: bool = False) -> str:
    """Render an ultra-compact Italian preview of a staged job for chat approval ('procedi')."""
    budget_label = job.route.local_thinking_budget_tokens if job.route.local_thinking_budget_tokens is not None else "default"
    lines = [
        f"### Job `{job.job_id}` [{job.status.value.upper()}]",
        (
            f"- **Routing Laya**: brain=`{job.route.brain_selected.value}` "
            f"| complessità=`{job.route.complexity}` "
            f"| thinking_budget=`{budget_label}` "
            f"| local_only=`{job.route.privacy_local_only}`"
        ),
    ]
    if job.cloud_model_used:
        lines.append(f"- **Cloud Free usato**: `{job.cloud_model_used}` ({job.cloud_latency_ms:.0f} ms)")
    lines.extend(["", "**Sintesi:**", job.human_summary_it, "", f"**Obiettivo Locale (`{job.packet.target_model}`, ~{job.packet.estimated_prompt_tokens} tok):**", job.packet.goal])
    lines.append("\n**Step preparati per il modello locale:**")
    lines.extend(f"{i}. {step}" for i, step in enumerate(job.packet.steps, 1))
    if job.risks_it:
        lines.append("\n**Attenzioni / Rischi:**")
        lines.extend(f"- {risk}" for risk in job.risks_it)
    if include_compiled_prompt:
        lines.extend(["", "**Payload compilato:**", _markdown_fence(job.packet.compiled_user_prompt, "xml")])
    lines.append(_status_cta_line(job))
    return "\n".join(lines)


def render_execution_markdown(job: StagedJob) -> str:
    """Render compact execution output + deterministic audit flags after local run."""
    res = job.result
    if res is None:
        return f"Job `{job.job_id}` stato `{job.status.value}` — nessuna esecuzione locale completata."
    budget_label = res.thinking_budget_tokens if res.thinking_budget_tokens is not None else "default"
    lines = [
        f"### Esito Locale `{job.job_id}` [{job.status.value.upper()}]",
        (
            f"- **Modello**: `{res.local_model}` | **Budget**: `{budget_label}` "
            f"| **Latenza**: `{res.local_latency_ms:.0f} ms` | **Finish**: `{res.finish_reason or 'n/a'}`"
        ),
    ]
    if res.audit_findings:
        lines.append("- **Audit automatico**:")
        lines.extend(f"  - [{f.severity.value.upper()}] `{f.code}`: {f.message}" for f in res.audit_findings)
    else:
        lines.append("- **Audit automatico**: CLEAN (0 anomalie rilevate)")
    lines.extend(["", "**Output:**", res.output_text])
    return "\n".join(lines)
