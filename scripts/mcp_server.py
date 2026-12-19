#!/usr/bin/env python3
"""Server MCP leggero (stdio JSON-RPC 2.0) per comandare Sistema One direttamente da Antigravity.

Non richiede dipendenze esterne oltre a httpx (già incluso in sistema-one).
Configurazione client MCP:
  command: python3
  args: ["scripts/mcp_server.py"]
  env:
    SISTEMA_ONE_URL: "http://127.0.0.1:4000"
    SYSROUTER_ADMIN_TOKEN: "<token>"   # opzionale se esiste .runtime/admin.token
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.orchestrator.mcp_bridge import HttpOrchestratorTransport, McpBridge


def run_stdio_server(base_url: str) -> int:
    bridge = McpBridge(HttpOrchestratorTransport(base_url=base_url))
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue

        response = bridge.handle_message(message)
        if response is not None:
            sys.stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def main() -> int:
    base_url = os.getenv("SISTEMA_ONE_URL", "http://127.0.0.1:4000")
    return run_stdio_server(base_url)


if __name__ == "__main__":
    raise SystemExit(main())
