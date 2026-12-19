from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from app.orchestrator.schemas import validate_job_id
from app.security import resolve_admin_token

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TOKEN_FILE = _REPO_ROOT / ".runtime" / "admin.token"

MCP_PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "sistema-one-orchestrator", "version": "0.4.0"}

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "s1_plan",
        "description": (
            "Delegate research/planning to NVIDIA Build Free (Nemotron/Kimi) routed by Laya CPU "
            "and stage a tailored execution packet for local OpenUncensored Qwen4-35B-A3B. "
            "Does NOT run the local model yet; returns a compact Italian preview for user approval."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["prompt"],
            "properties": {
                "prompt": {"type": "string", "description": "User objective or research request."},
                "context": {"type": "string", "description": "Optional code/log context snippet."},
                "brain": {
                    "type": "string",
                    "enum": ["auto", "nemotron", "kimi", "both", "local_only"],
                    "default": "auto",
                },
                "local_only": {"type": "boolean", "default": False},
                "thinking_budget_override": {"type": "integer", "minimum": -1, "maximum": 32768},
                "extra_constraints": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "s1_show_job",
        "description": "Show a staged or completed job summary and optionally the compiled Qwen4 prompt.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string"},
                "include_compiled": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "s1_edit_job",
        "description": "Edit a staged job (steps, constraints, goal, thinking budget) or cancel it before proceeding.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string"},
                "goal": {"type": "string"},
                "append_steps": {"type": "array", "items": {"type": "string"}},
                "replace_steps": {"type": "array", "items": {"type": "string"}},
                "add_constraints": {"type": "array", "items": {"type": "string"}},
                "context_notes": {"type": "string"},
                "thinking_budget_override": {"type": "integer", "minimum": -1, "maximum": 32768},
                "cancel": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "s1_proceed",
        "description": (
            "Call ONLY after explicit user confirmation ('procedi'). Injects the staged packet into "
            "local OpenUncensored Qwen4-35B-A3B with Laya's thinking budget and returns output + audit flags."
        ),
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["job_id"],
            "properties": {
                "job_id": {"type": "string"},
                "thinking_budget_override": {"type": "integer", "minimum": -1, "maximum": 32768},
                "max_tokens": {"type": "integer", "minimum": 64, "maximum": 16384},
                "temperature": {"type": "number", "minimum": 0.0, "maximum": 2.0},
            },
        },
    },
    {
        "name": "s1_audit_job",
        "description": "Retrieve compact bug/anomaly audit report and latency/token telemetry for a job.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["job_id"],
            "properties": {"job_id": {"type": "string"}},
        },
    },
    {
        "name": "s1_list_jobs",
        "description": "List recent staged/completed orchestrator jobs.",
        "inputSchema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                "status": {
                    "type": "string",
                    "enum": ["staged", "running", "completed", "failed", "cancelled"],
                },
            },
        },
    },
]


class OrchestratorTransport(Protocol):
    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...


class HttpOrchestratorTransport:
    """Synchronous HTTP client talking to local Sistema One /v1/orchestrate endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:4000",
        token: str | None = None,
        timeout_s: float = 310.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._token = token
        self._timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        token = self._token if self._token is not None else resolve_admin_token(token_file=_DEFAULT_TOKEN_FILE)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self._base_url}{path}"
        with httpx.Client(timeout=self._timeout_s) as client:
            resp = client.request(method, url, json=json_body, params=params, headers=self._headers())
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        return resp.json()


def _safe_job_path(raw_job_id: Any, suffix: str = "") -> str:
    safe_id = quote(validate_job_id(str(raw_job_id)), safe="")
    return f"/v1/orchestrate/jobs/{safe_id}{suffix}"


class McpBridge:
    """Zero-dependency JSON-RPC 2.0 MCP protocol handler wrapping Sistema One REST orchestrator."""

    def __init__(self, transport: OrchestratorTransport) -> None:
        self._transport = transport

    def _call_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "s1_plan":
            data = self._transport.request("POST", "/v1/orchestrate/plan", json_body=args)
            return str(data.get("preview_markdown") or json.dumps(data, ensure_ascii=False))
        if name == "s1_show_job":
            params = {"include_compiled": str(bool(args.get("include_compiled", False))).lower()}
            data = self._transport.request("GET", _safe_job_path(args.get("job_id", "")), params=params)
            return str(data.get("preview_markdown") or json.dumps(data, ensure_ascii=False))
        if name == "s1_edit_job":
            payload = {k: v for k, v in args.items() if k != "job_id"}
            data = self._transport.request("PATCH", _safe_job_path(args.get("job_id", "")), json_body=payload)
            return str(data.get("preview_markdown") or json.dumps(data, ensure_ascii=False))
        if name == "s1_proceed":
            payload = {k: v for k, v in args.items() if k != "job_id"}
            data = self._transport.request("POST", _safe_job_path(args.get("job_id", ""), "/proceed"), json_body=payload)
            return str(data.get("result_markdown") or json.dumps(data, ensure_ascii=False))
        if name == "s1_audit_job":
            data = self._transport.request("GET", _safe_job_path(args.get("job_id", ""), "/audit"))
            return json.dumps(data, ensure_ascii=False, indent=2)
        if name == "s1_list_jobs":
            params = {k: v for k, v in args.items() if v is not None}
            data = self._transport.request("GET", "/v1/orchestrate/jobs", params=params)
            return json.dumps(data, ensure_ascii=False, indent=2)
        raise KeyError(f"Tool MCP sconosciuto: {name}")

    def handle_message(self, message: Any) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request; returns None for notifications."""
        if not isinstance(message, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object"}}
        msg_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params")
        if method == "notifications/initialized" or msg_id is None:
            return None
        if params is None:
            params = {}
        if not isinstance(params, dict):
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "Invalid params: expected JSON object"}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOL_DEFINITIONS}}
        if method == "tools/call":
            return self._handle_tool_call(msg_id, params)
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def _handle_tool_call(self, msg_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = str(params.get("name") or "")
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": "Invalid arguments: expected JSON object"}}
        try:
            text = self._call_tool(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": text}], "isError": False},
            }
        except KeyError as exc:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": str(exc)}}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": f"Errore: {exc}"}], "isError": True},
            }
