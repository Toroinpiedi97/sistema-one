#!/usr/bin/env python3
"""
Finto server llama.cpp solo stdlib per test E2E cross-platform (Linux + Windows).
Supporta `--version`, `/health`, `/slots`, `/v1/chat/completions` (JSON + SSE)
e controlli di fault-injection su `/_control/mode` e `/_control/requests`.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Fake llama-server per test E2E")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("-m", "--model", default="fake.gguf")
    args, _unknown = parser.parse_known_args()

    if args.version:
        print("version: 12969 (fake-test)")
        return

    expected_api_key = os.getenv("LLAMA_API_KEY", "").strip()
    lock = threading.Lock()
    state: dict[str, Any] = {
        "mode": "ok",  # ok | hang | crash | slow_stream
        "requests": [],
        "active_slots": 0,
    }

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *msg_args: Any) -> None:
            return

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                with lock:
                    mode = state["mode"]
                if mode == "hang":
                    self._send_json(503, {"status": "hanging"})
                    return
                self._send_json(200, {"status": "ok"})
                return

            if self.path == "/slots":
                with lock:
                    active = state["active_slots"] > 0
                self._send_json(200, [{"id": 0, "is_processing": active}])
                return

            if self.path == "/_control/requests":
                with lock:
                    reqs = list(state["requests"])
                self._send_json(200, {"requests": reqs})
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception:
                body = {}

            if self.path == "/_control/mode":
                new_mode = str(body.get("mode", "ok"))
                with lock:
                    state["mode"] = new_mode
                self._send_json(200, {"mode": new_mode})
                if new_mode == "crash":
                    threading.Timer(0.05, lambda: os._exit(139)).start()
                return

            if self.path == "/v1/chat/completions":
                if expected_api_key:
                    auth = self.headers.get("Authorization", "")
                    if auth != f"Bearer {expected_api_key}":
                        self._send_json(401, {"error": "invalid llama api key"})
                        return

                with lock:
                    state["requests"].append(body)
                    mode = state["mode"]
                    state["active_slots"] += 1
                    prev_effort = state.get("last_reasoning_effort")
                    ctk = body.get("chat_template_kwargs") if isinstance(body.get("chat_template_kwargs"), dict) else {}
                    cur_effort = body.get("reasoning_effort") or ctk.get("reasoning_effort")
                    effort_changed = cur_effort is not None and prev_effort is not None and cur_effort != prev_effort
                    if cur_effort is not None:
                        state["last_reasoning_effort"] = cur_effort

                try:
                    msgs = body.get("messages") or []
                    last_txt = str((msgs[-1] or {}).get("content", "")) if msgs else ""
                    if "SEARCH/REPLACE" in last_txt or "<<<<<<< SEARCH" in last_txt:
                        reply = "<<<<<<< SEARCH\nfoo = 1\n=======\nbar = 1\n>>>>>>> REPLACE"
                    elif "JSON" in last_txt or '"tool"' in last_txt or "tool" in last_txt.lower():
                        reply = json.dumps({"tool": "read_file", "args": {"path": "app/main.py"}})
                    else:
                        reply = "OK"

                    budget = body.get("thinking_budget_tokens")
                    if budget == 0:
                        reasoning_tok = 0
                        reasoning_txt = ""
                    elif isinstance(budget, int) and budget > 0:
                        reasoning_tok = min(budget, 256)
                        reasoning_txt = "thinking " * max(1, reasoning_tok // 4)
                    else:
                        reasoning_tok = 1200 if "overthink" in last_txt.lower() else 128
                        reasoning_txt = "deep thinking " * 20

                    output_tok = max(8, len(reply) // 3)
                    usage = {
                        "prompt_tokens": 1000,
                        "completion_tokens": reasoning_tok + output_tok,
                        "completion_tokens_details": {"reasoning_tokens": reasoning_tok},
                    }
                    cache_n = 0 if (body.get("cache_prompt") is False or effort_changed) else 900
                    timings = {
                        "prompt_n": 100,
                        "cache_n": cache_n,
                        "prompt_ms": 120.0,
                        "predicted_per_second": 28.5,
                    }

                    tool_calls_payload = None
                    if "emit_tool_call" in last_txt.lower():
                        tool_calls_payload = [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "app/main.py"}'},
                            }
                        ]

                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()

                        chunks = 25 if mode == "slow_stream" else 2
                        try:
                            if reasoning_txt:
                                r_frame = {"choices": [{"index": 0, "delta": {"reasoning_content": reasoning_txt}}]}
                                self.wfile.write(f"data: {json.dumps(r_frame)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            for idx in range(chunks):
                                delta: dict[str, Any] = {"content": "chunk " if idx > 0 else reply}
                                if idx == 0 and tool_calls_payload:
                                    delta["tool_calls"] = tool_calls_payload
                                frame = {"choices": [{"index": 0, "delta": delta}]}
                                self.wfile.write(f"data: {json.dumps(frame)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                if mode == "slow_stream":
                                    time.sleep(0.12)
                            final_frame = {"choices": [], "timings": timings, "usage": usage}
                            self.wfile.write(f"data: {json.dumps(final_frame)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                        return

                    msg_payload: dict[str, Any] = {
                        "role": "assistant",
                        "content": reply,
                        "reasoning_content": reasoning_txt,
                    }
                    if tool_calls_payload:
                        msg_payload["tool_calls"] = tool_calls_payload

                    self._send_json(
                        200,
                        {
                            "id": "fake-cmpl-1",
                            "object": "chat.completion",
                            "choices": [{"index": 0, "message": msg_payload, "finish_reason": "stop"}],
                            "usage": usage,
                            "timings": timings,
                        },
                    )
                finally:
                    with lock:
                        state["active_slots"] = max(0, state["active_slots"] - 1)
                return

            self._send_json(404, {"error": "not found"})

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server((args.host, args.port), Handler)
    try:
        srv.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
