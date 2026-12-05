from __future__ import annotations

import re
from typing import Any

from app.schemas import ChatCompletionRequest, TurnKind, extract_message_text

# Envelope tipici di Cline, Roo Code, Continue, Aider quando inviano output tool come role="user"
_TOOL_IN_USER_PATTERNS = [
    re.compile(r"^\s*\[(read_file|execute_command|write_to_file|replace_in_file|search_files|list_files|browser_action)\b", re.IGNORECASE),
    re.compile(r"<(tool_result|file_content|environment_details|command_output|terminal_output|stdout|stderr)\b", re.IGNORECASE),
    re.compile(r"(?m)^Command executed\b|^Exit code:\s*\d+|^Output:\s*$", re.IGNORECASE),
]

_FILE_READ_PATTERNS = [
    re.compile(r"^\s*\[read_file\b", re.IGNORECASE),
    re.compile(r"<file_content\b", re.IGNORECASE),
    re.compile(r"(?m)^\s*1\s*\|\s*.+\n\s*2\s*\|\s*", re.MULTILINE),  # Output numerato tipico dei file reader
]

_SIDECAR_PATTERNS = [
    re.compile(r"(?i)\b(generate|create|write)\s+(a\s+)?(short|concise|brief)?\s*title\b"),
    re.compile(r"(?i)\b(summarize|condense|compact)\s+(this|the)\s+(conversation|chat|context|history)\b"),
    re.compile(r"(?i)\bconversation\s+summary\b|\btitle\s+for\s+this\s+chat\b"),
    re.compile(r"(?i)\bcommit\s+message\b.*\bdiff\b"),
]


def is_sidecar_request(req: ChatCompletionRequest) -> bool:
    """Identifica richieste collaterali dell'IDE (titoli, condense, riassunti) che non devono toccare stato o MoE."""
    if req.tools:
        return False

    combined = "\n".join(extract_message_text(m) for m in req.messages[-2:])[:1500]
    if any(p.search(combined) for p in _SIDECAR_PATTERNS):
        return True

    if req.max_tokens is not None and req.max_tokens <= 64 and len(req.messages) <= 3:
        total_chars = sum(len(extract_message_text(m)) for m in req.messages)
        if total_chars <= 800:
            return True

    return False


def is_file_read_message(message: dict[str, Any]) -> bool:
    """Riconosce output di lettura file (sia role=tool sia role=user) per proteggerli dalla potatura."""
    name = str(message.get("name", "")).lower()
    if name in {"read_file", "view_file", "get_file", "cat", "read_document", "open_file"}:
        return True
    text = extract_message_text(message)[:600]
    return any(p.search(text) for p in _FILE_READ_PATTERNS)


def classify_message(message: dict[str, Any]) -> TurnKind:
    role = message.get("role", "")
    if role == "system":
        return TurnKind.SYSTEM
    if role == "assistant":
        return TurnKind.ASSISTANT
    if role == "tool":
        return TurnKind.TOOL_OUTPUT
    if role == "user":
        text = extract_message_text(message)
        head = text[:800]
        if any(p.search(head) for p in _TOOL_IN_USER_PATTERNS):
            return TurnKind.TOOL_OUTPUT
        return TurnKind.HUMAN_USER
    return TurnKind.TOOL_OUTPUT
