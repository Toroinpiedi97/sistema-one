#!/usr/bin/env python3
"""
Sistema One — Control Center Guidato (CLI interattiva + WebUI locale 127.0.0.1).
Stesse ricette precompilate condivise tramite app.system.control_recipes.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import secrets
import socket
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import psutil
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.system.control_recipes import (
    DEFAULT_PRESET,
    Recipe,
    RecipeStep,
    build_recipes_for_state,
    check_recipe_precondition,
    get_system_state,
    recipe_to_dict,
    set_router_thinking_mode,
    step_to_command,
)
from app.system.diagnostics import _is_port_free

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _utf8_subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _kill_proc_tree(pid: int) -> None:
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    try:
        children = parent.children(recursive=True)
    except psutil.Error:
        children = []
    targets = [*children, parent]
    for proc in targets:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(targets, timeout=2.0)
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass


class RunRequest(BaseModel):
    recipe_id: str


class ThinkingToggleRequest(BaseModel):
    mode: str


class EngineSelectRequest(BaseModel):
    engine: str


StepRunner = Callable[[RecipeStep, list[str], Callable[[str], None], threading.Event], int]


class JobRunner:
    """Esecutore thread-safe a singolo job attivo con log limitato e stop-on-fail."""

    def __init__(
        self,
        *,
        step_runner: StepRunner | None = None,
        max_log_lines: int = 1500,
    ) -> None:
        self._lock = threading.Lock()
        self._step_runner = step_runner
        self._max_log_lines = max_log_lines
        self._logs: collections.deque[str] = collections.deque(maxlen=max_log_lines)
        self._status = "idle"
        self._recipe_id: str | None = None
        self._recipe_title: str | None = None
        self._current_step = 0
        self._total_steps = 0
        self._current_step_label: str | None = None
        self._exit_code: int | None = None
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._cancel_event = threading.Event()
        self._active_pid: int | None = None
        self._thread: threading.Thread | None = None

    def is_running(self) -> bool:
        with self._lock:
            return self._status == "running"

    def _append_log(self, line: str) -> None:
        with self._lock:
            self._logs.append(line.rstrip("\r\n"))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "status": self._status,
                "recipe_id": self._recipe_id,
                "recipe_title": self._recipe_title,
                "current_step": self._current_step,
                "total_steps": self._total_steps,
                "current_step_label": self._current_step_label,
                "exit_code": self._exit_code,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "logs": list(self._logs),
            }

    def start(self, recipe: Recipe) -> dict[str, Any]:
        with self._lock:
            if self._status == "running":
                raise RuntimeError("Un altro job è già in esecuzione.")
            self._logs.clear()
            self._status = "running"
            self._recipe_id = recipe.id
            self._recipe_title = recipe.title
            self._current_step = 0
            self._total_steps = len(recipe.steps)
            self._current_step_label = None
            self._exit_code = None
            self._started_at = _now_iso()
            self._finished_at = None
            self._cancel_event.clear()
            self._active_pid = None

            t = threading.Thread(target=self._run_worker, args=(recipe,), daemon=True)
            self._thread = t
            t.start()
            return {
                "status": self._status,
                "recipe_id": self._recipe_id,
                "recipe_title": self._recipe_title,
                "current_step": self._current_step,
                "total_steps": self._total_steps,
                "current_step_label": self._current_step_label,
                "exit_code": self._exit_code,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "logs": list(self._logs),
            }

    def _default_run_step(
        self,
        _step: RecipeStep,
        cmd: list[str],
        log_cb: Callable[[str], None],
        cancel_event: threading.Event,
    ) -> int:
        proc = subprocess.Popen(
            cmd,
            cwd=str(_REPO_ROOT),
            env=_utf8_subprocess_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        with self._lock:
            self._active_pid = proc.pid
        try:
            if proc.stdout is not None:
                for line in iter(proc.stdout.readline, ""):
                    if line:
                        log_cb(line)
                    if cancel_event.is_set():
                        _kill_proc_tree(proc.pid)
                        break
            if cancel_event.is_set():
                _kill_proc_tree(proc.pid)
            rc = proc.wait(timeout=10.0)
            return int(rc)
        except subprocess.TimeoutExpired:
            _kill_proc_tree(proc.pid)
            return 1
        finally:
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            with self._lock:
                self._active_pid = None

    def _run_worker(self, recipe: Recipe) -> None:
        runner = self._step_runner or self._default_run_step
        final_status = "passed"
        last_rc = 0
        try:
            for idx, step in enumerate(recipe.steps, start=1):
                if self._cancel_event.is_set():
                    final_status = "cancelled"
                    last_rc = 130
                    break
                with self._lock:
                    self._current_step = idx
                    self._current_step_label = step.label
                cmd = step_to_command(step, repo_root=_REPO_ROOT)
                self._append_log(f"=== Step {idx}/{len(recipe.steps)}: {step.label} ===")
                self._append_log(f"$ {' '.join(cmd)}")
                rc = runner(step, cmd, self._append_log, self._cancel_event)
                last_rc = int(rc)
                if self._cancel_event.is_set():
                    final_status = "cancelled"
                    self._append_log("[ANNULLATO] Operazione interrotta dall'utente.")
                    break
                if rc != 0:
                    final_status = "failed"
                    self._append_log(f"[ERRORE] Step {idx} fallito (exit code {rc}). Sequenza interrotta.")
                    break
                self._append_log(f"[OK] Step {idx}/{len(recipe.steps)} completato.")
        except Exception as exc:
            final_status = "failed"
            last_rc = 1
            self._append_log(f"[ERRORE INTERNO] {exc}")
        finally:
            with self._lock:
                self._status = final_status
                self._exit_code = last_rc
                self._finished_at = _now_iso()
                self._active_pid = None

    def cancel(self) -> dict[str, Any]:
        with self._lock:
            self._cancel_event.set()
            pid = self._active_pid
        if pid is not None:
            _kill_proc_tree(pid)
        return self.snapshot()


def _extract_hostname(raw_value: str) -> str:
    val = (raw_value or "").strip()
    if not val:
        return ""
    if "://" in val:
        return (urlparse(val).hostname or "").lower()
    return (urlparse(f"http://{val}").hostname or "").lower()


def _assert_loopback_and_csrf(
    request: Request,
    expected_token: str,
    *,
    require_token: bool,
) -> None:
    host_hdr = _extract_hostname(request.headers.get("host", ""))
    if host_hdr not in _LOOPBACK_HOSTS:
        raise HTTPException(status_code=403, detail="Host header non loopback rifiutato.")

    if require_token:
        origin = request.headers.get("origin")
        referer = request.headers.get("referer")
        if origin:
            if _extract_hostname(origin) not in _LOOPBACK_HOSTS:
                raise HTTPException(status_code=403, detail="Origin esterno non consentito.")
        elif referer:
            if _extract_hostname(referer) not in _LOOPBACK_HOSTS:
                raise HTTPException(status_code=403, detail="Referer esterno non consentito.")

        provided = request.headers.get("x-omen-token", "")
        if not provided or not secrets.compare_digest(provided, expected_token):
            raise HTTPException(status_code=403, detail="Token anti-CSRF mancante o non valido.")


def _render_webui_html(token: str) -> str:
    token_json = json.dumps(token)
    return f"""<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Sistema One · Control Center</title>
  <style>
    :root {{
      --bg: #0f172a;
      --panel: #1e293b;
      --card: #162033;
      --border: #334155;
      --text: #f1f5f9;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --ok: #22c55e;
      --warn: #f59e0b;
      --err: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 20px; }}
    header {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px 20px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 18px;
    }}
    .title h1 {{ margin: 0; font-size: 1.25rem; }}
    .title .sub {{ color: var(--muted); font-size: 0.85rem; margin-top: 2px; }}
    .metrics {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
    .pill {{
      background: var(--card);
      border: 1px solid var(--border);
      padding: 6px 10px;
      border-radius: 8px;
      font-size: 0.85rem;
    }}
    .pill.on {{ border-color: var(--ok); color: #86efac; }}
    .pill.off {{ border-color: var(--border); color: var(--muted); }}
    .pill.warn {{ border-color: var(--warn); color: #fde68a; }}
    .btn {{
      appearance: none;
      border: 1px solid var(--border);
      background: #2563eb;
      color: #fff;
      padding: 8px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-weight: 600;
      font-size: 0.88rem;
    }}
    .btn:hover:not(:disabled) {{ filter: brightness(1.1); }}
    .btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
    .btn.secondary {{ background: var(--card); color: var(--text); }}
    .btn.danger {{ background: #b91c1c; border-color: #ef4444; }}
    section {{ margin-bottom: 20px; }}
    h2 {{
      font-size: 1rem;
      color: var(--accent);
      margin: 0 0 10px 0;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 12px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      gap: 10px;
    }}
    .card.recommended {{ border-color: var(--accent); box-shadow: 0 0 0 1px rgba(56,189,248,0.25); }}
    .card h3 {{ margin: 0; font-size: 1rem; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
    .badge {{
      font-size: 0.72rem;
      padding: 2px 7px;
      border-radius: 999px;
      background: rgba(56,189,248,0.18);
      color: #7dd3fc;
      border: 1px solid rgba(56,189,248,0.4);
    }}
    .card p {{ margin: 0; color: var(--muted); font-size: 0.86rem; }}
    .reason {{ color: #fbbf24; font-size: 0.8rem; }}
    .console {{
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .console-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    .status-tag {{ font-weight: 700; font-size: 0.88rem; }}
    .status-tag.running {{ color: var(--accent); }}
    .status-tag.passed {{ color: var(--ok); }}
    .status-tag.failed, .status-tag.cancelled {{ color: var(--err); }}
    pre {{
      margin: 0;
      max-height: 300px;
      overflow: auto;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.8rem;
      color: #e2e8f0;
      white-space: pre-wrap;
      word-break: break-word;
    }}
    .ctx-row {{
      display: flex;
      align-items: center;
      gap: 12px;
      margin: 8px 0 10px 0;
      flex-wrap: wrap;
    }}
    .ctx-track {{
      flex: 1 1 240px;
      height: 10px;
      border-radius: 999px;
      background: #0f172a;
      border: 1px solid var(--border);
      overflow: hidden;
    }}
    .ctx-fill {{
      height: 100%;
      width: 0%;
      transition: width 0.25s ease;
      background: var(--ok);
    }}
    .ctx-fill.warn {{ background: #fbbf24; }}
    .ctx-fill.critical {{ background: var(--err); }}
    .ctx-warn-banner {{
      display: none;
      margin-bottom: 8px;
      padding: 6px 10px;
      border-radius: 8px;
      font-size: 0.82rem;
      border: 1px solid rgba(251,191,36,0.45);
      background: rgba(251,191,36,0.12);
      color: #fde68a;
    }}
    .ctx-warn-banner.critical {{
      border-color: rgba(248,113,113,0.55);
      background: rgba(248,113,113,0.15);
      color: #fecaca;
    }}
    .think-controls {{
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
      margin-bottom: 8px;
    }}
    .think-controls .label {{
      font-size: 0.82rem;
      color: var(--muted);
      margin-right: 4px;
    }}
    .btn.seg {{
      padding: 4px 10px;
      font-size: 0.78rem;
      background: #1e293b;
      color: #cbd5e1;
      border: 1px solid var(--border);
    }}
    .btn.seg.active {{
      background: var(--accent);
      color: #082f49;
      border-color: var(--accent);
      font-weight: 700;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div class="title">
        <h1>Sistema One · Control Center</h1>
        <div class="sub">Scelte guidate sicure su 127.0.0.1 · nessuna interpretazione manuale</div>
      </div>
      <div class="metrics" id="metrics">Caricamento stato...</div>
    </header>

    <section id="sec-engine-wrap">
      <h2>0. Motore di inferenza (backends/)</h2>
      <div class="console" style="padding:12px 14px;">
        <div class="think-controls" id="engine-selector" style="margin-top:0;"></div>
        <div id="engine-hint" style="font-size:0.8rem; color: var(--muted); margin-top:6px;"></div>
      </div>
    </section>

    <section>
      <h2>1. Cosa vuoi fare adesso?</h2>
      <div class="grid" id="sec-now"></div>
    </section>

    <section>
      <h2>2. Vuoi controllare salute o prestazioni?</h2>
      <div class="grid" id="sec-verify"></div>
    </section>

    <section>
      <h2>3. Gestione modello GGUF</h2>
      <div class="grid" id="sec-model"></div>
    </section>

    <section id="sec-live-wrap" style="display:none;">
      <h2>Inferenza Live (Anello In-Memory)</h2>
      <div class="console">
        <div class="metrics" id="live-metrics" style="margin-bottom:8px;"></div>
        <div class="ctx-row">
          <div style="font-size:0.82rem; color: var(--muted);" id="ctx-label">Contesto: n/d</div>
          <div class="ctx-track"><div class="ctx-fill" id="ctx-fill"></div></div>
        </div>
        <div class="ctx-warn-banner" id="ctx-warn-banner"></div>
        <div class="think-controls">
          <span class="label">Thinking Qwen4 (a caldo):</span>
          <button class="btn seg" id="btn-think-auto" type="button">Auto</button>
          <button class="btn seg" id="btn-think-on" type="button">Sempre ON</button>
          <button class="btn seg" id="btn-think-off" type="button">Sempre OFF</button>
        </div>
        <pre id="live-recent" style="max-height:140px;">Nessun turno completato ancora.</pre>
      </div>
    </section>

    <section>
      <h2>Console Operazioni Live</h2>
      <div class="console">
        <div class="console-head">
          <div>
            <span class="status-tag" id="job-status">In attesa</span>
            <span id="job-step" style="color: var(--muted); font-size: 0.85rem; margin-left: 8px;"></span>
          </div>
          <div style="display:flex; gap:8px;">
            <button class="btn secondary" id="btn-status" type="button">Stato GPU / RAM</button>
            <button class="btn danger" id="btn-cancel" type="button" disabled>Interrompi</button>
          </div>
        </div>
        <pre id="job-logs">Seleziona un'azione sopra per vedere i log in tempo reale.</pre>
      </div>
    </section>
  </div>

  <script>
    const OMEN_TOKEN = {token_json};
    let currentState = null;

    function el(tag, attrs, text) {{
      const node = document.createElement(tag);
      if (attrs) {{
        for (const [k, v] of Object.entries(attrs)) {{
          if (k === "class") node.className = v;
          else node.setAttribute(k, v);
        }}
      }}
      if (text !== undefined) node.textContent = text;
      return node;
    }}

    function renderMetrics(state) {{
      const box = document.getElementById("metrics");
      box.innerHTML = "";
      const activeEngine = state.active_engine || "llamacpp";
      const enginePill = el("div", {{class: state.engine_running ? "pill on" : "pill off"}},
        state.engine_running ? `Motore ATTIVO (:4000 · ${{activeEngine}})` : `Motore FERMO (${{activeEngine}})`);
      const modelPill = el("div", {{class: state.active_variant_installed ? "pill on" : "pill warn"}},
        `Modello: ${{state.active_variant}} (${{state.active_variant_installed ? "pronto" : "non installato"}})`);
      const ramPill = el("div", {{class: "pill"}}, `RAM libera: ${{state.ram_free_gib}}/${{state.ram_total_gib}} GiB`);
      box.append(enginePill, modelPill, ramPill);

      if (state.model_fit) {{
        const fitCls = state.model_fit.fit_label === "fits" ? "pill on" : "pill warn";
        box.append(el("div", {{class: fitCls}},
          `Fit: ${{state.model_fit.fit_text}} (KV ${{state.model_fit.kv_cache_gib}} GiB)`));
      }}
      if (state.gpu) {{
        const gpuText = `GPU: ${{state.gpu.temp_c ?? "?"}}°C · VRAM ${{state.gpu.vram_used_mib ?? "?"}}/${{state.gpu.vram_total_mib ?? "?"}} MiB`;
        box.append(el("div", {{class: "pill"}}, gpuText));
      }}
      if (state.commit) {{
        box.append(el("div", {{class: "pill"}},
          `Commit Win: ${{state.commit.commit_avail_gib}}/${{state.commit.commit_limit_gib}} GiB`));
      }}
      if (state.on_battery === true) {{
        box.append(el("div", {{class: "pill warn"}}, "A batteria"));
      }}
      const copyBtn = el("button", {{class: "btn secondary", type: "button"}}, "Copia URL IDE");
      copyBtn.onclick = async () => {{
        try {{
          await navigator.clipboard.writeText(state.engine_url);
          copyBtn.textContent = "Copiato: " + state.engine_url;
          setTimeout(() => copyBtn.textContent = "Copia URL IDE", 1800);
        }} catch {{
          copyBtn.textContent = state.engine_url;
        }}
      }};
      box.append(copyBtn);
    }}

    function renderEngineSelector(state, job) {{
      const wrap = document.getElementById("sec-engine-wrap");
      const box = document.getElementById("engine-selector");
      const hint = document.getElementById("engine-hint");
      const engines = state.available_engines || [];
      if (engines.length === 0) {{
        wrap.style.display = "none";
        return;
      }}
      wrap.style.display = "block";
      box.innerHTML = "";
      box.append(el("span", {{class: "label"}}, "Backend selezionato:"));
      const active = state.active_engine || "llamacpp";
      const busy = Boolean(state.engine_running) || Boolean(job && job.status === "running");
      for (const eng of engines) {{
        const isSelected = eng.name === active;
        const statusDot = eng.binary_found ? "●" : "○";
        const label = `${{statusDot}} ${{eng.display_name || eng.name}}`;
        const btn = el("button", {{
          class: "btn seg" + (isSelected ? " active" : ""),
          type: "button",
          title: `${{eng.binary_name}} · mode=${{eng.reasoning_mode}} · RAM>=${{eng.min_free_ram_gb}}GB`
        }}, label);
        btn.disabled = busy;
        btn.onclick = () => selectEngine(eng.name);
        box.append(btn);
      }}
      if (state.engine_running) {{
        hint.textContent = `Motore "${{active}}" in esecuzione: arrestalo prima di cambiare backend (niente hot-swap VRAM).`;
      }} else {{
        const cur = engines.find(e => e.name === active);
        const binMsg = cur && !cur.binary_found
          ? ` Attenzione: binario "${{cur.binary_name}}" non trovato in PATH (imposta la relativa variabile env o installalo).`
          : "";
        hint.textContent = `Selezionato "${{active}}" (endpoint IDE invariato: ${{state.engine_url}}).${{binMsg}}`;
      }}
    }}

    function renderLiveTelemetry(state) {{
      const wrap = document.getElementById("sec-live-wrap");
      const live = state.live_telemetry;
      if (!state.engine_running || !live) {{
        wrap.style.display = "none";
        return;
      }}
      wrap.style.display = "block";
      const m = document.getElementById("live-metrics");
      m.innerHTML = "";
      const thinkMode = (live.thinking_override || "auto").toUpperCase();
      const thinkRatio = live.thinking_on_ratio !== null && live.thinking_on_ratio !== undefined
        ? ` (${{(live.thinking_on_ratio * 100).toFixed(0)}}% ON)`
        : "";
      if (live.active_engine) {{
        m.append(el("div", {{class: "pill on"}}, `Engine: ${{live.active_engine}}${{live.active_model ? " · " + live.active_model : ""}}`));
      }}
      m.append(
        el("div", {{class: live.active_requests > 0 ? "pill on" : "pill"}}, `Richieste attive: ${{live.active_requests}}`),
        el("div", {{class: "pill"}}, `Ultimo TPS: ${{live.last_decode_tps ?? "n/d"}} tok/s`),
        el("div", {{class: "pill"}}, `Media TPS: ${{live.avg_decode_tps ?? "n/d"}} tok/s`),
        el("div", {{class: "pill"}}, `Cache Hit: ${{live.avg_cache_hit_ratio !== null ? (live.avg_cache_hit_ratio * 100).toFixed(1) + "%" : "n/d"}}`),
        el("div", {{class: "pill"}}, `Thinking: ${{thinkMode}}${{thinkRatio}}`),
        el("div", {{class: "pill"}}, `Turni completati: ${{live.total_completed}}`)
      );

      // Context-Window Meter (soglie 70% giallo / 85% rosso)
      const ctxLabel = document.getElementById("ctx-label");
      const ctxFill = document.getElementById("ctx-fill");
      const ctxBanner = document.getElementById("ctx-warn-banner");
      const ctxLimit = live.context_limit_tokens || 32768;
      if (live.context_used_tokens !== null && live.context_used_tokens !== undefined) {{
        const pct = live.context_pct ?? 0;
        ctxLabel.textContent = `Contesto: ${{live.context_used_tokens}} / ${{ctxLimit}} tok (${{pct.toFixed(1)}}%)`;
        ctxFill.style.width = `${{Math.min(100, Math.max(0, pct))}}%`;
        ctxFill.className = "ctx-fill" + (live.context_status === "critical" ? " critical" : (live.context_status === "warn" ? " warn" : ""));
        if (live.context_status === "critical") {{
          ctxBanner.style.display = "block";
          ctxBanner.className = "ctx-warn-banner critical";
          ctxBanner.textContent = `Contesto al ${{pct.toFixed(1)}}% (>= 85%): apri una nuova chat nell'IDE per evitare context-shift e azzeramento della KV cache.`;
        }} else if (live.context_status === "warn") {{
          ctxBanner.style.display = "block";
          ctxBanner.className = "ctx-warn-banner";
          ctxBanner.textContent = `Contesto al ${{pct.toFixed(1)}}% (>= 70%): finestra quasi piena, preparati ad aprire una nuova chat IDE.`;
        }} else {{
          ctxBanner.style.display = "none";
        }}
      }} else {{
        ctxLabel.textContent = `Contesto: 0 / ${{ctxLimit}} tok (0.0%)`;
        ctxFill.style.width = "0%";
        ctxFill.className = "ctx-fill";
        ctxBanner.style.display = "none";
      }}

      // Evidenzia bottone Thinking attivo
      const activeMode = (live.thinking_override || "auto").toLowerCase();
      for (const mode of ["auto", "on", "off"]) {{
        const btn = document.getElementById("btn-think-" + mode);
        if (btn) btn.className = "btn seg" + (activeMode === mode ? " active" : "");
      }}

      const recentEl = document.getElementById("live-recent");
      if (!live.recent || live.recent.length === 0) {{
        recentEl.textContent = "Nessun turno completato ancora.";
      }} else {{
        recentEl.textContent = live.recent.slice(0, 6).map(r => {{
          const tps = r.decode_tps !== null ? `${{r.decode_tps}} tok/s` : "n/d";
          const hit = r.cache_hit_ratio !== null ? `${{(r.cache_hit_ratio * 100).toFixed(0)}}%` : "n/d";
          const ttft = r.ttft_ms !== null ? `${{Math.round(r.ttft_ms)}}ms` : "n/d";
          const ctx = r.context_tokens !== null && r.context_tokens !== undefined ? ` | ctx=${{r.context_tokens}}` : "";
          const thinkTag = r.thinking === true ? " [think]" : (r.thinking === false ? " [fast]" : "");
          const tag = r.sidecar ? " [sidecar]" : thinkTag;
          return `${{r.req_id}} | ${{r.outcome}} | TPS=${{tps}} | cache=${{hit}} | TTFT=${{ttft}}${{ctx}}${{tag}}`;
        }}).join("\\n");
      }}
    }}

    function renderRecipes(recipes, job) {{
      const buckets = {{ now: "sec-now", verify: "sec-verify", model: "sec-model" }};
      for (const id of Object.values(buckets)) {{
        document.getElementById(id).innerHTML = "";
      }}
      const busy = job && job.status === "running";
      for (const r of recipes) {{
        const targetId = buckets[r.section];
        if (!targetId) continue;
        const card = el("div", {{class: r.recommended ? "card recommended" : "card"}});
        const top = el("div");
        const h3 = el("h3", null, r.title);
        if (r.recommended) h3.append(el("span", {{class: "badge"}}, "Consigliato"));
        top.append(h3, el("p", {{style: "margin-top:6px;"}}, r.description));
        if (!r.available && r.unavailable_reason) {{
          top.append(el("div", {{class: "reason", style: "margin-top:6px;"}}, r.unavailable_reason));
        }}
        const btn = el("button", {{class: "btn", type: "button"}}, busy ? "Job in corso..." : "Esegui");
        btn.disabled = busy || !r.available;
        btn.onclick = () => runRecipe(r);
        card.append(top, btn);
        document.getElementById(targetId).append(card);
      }}
    }}

    function renderJob(job) {{
      const st = document.getElementById("job-status");
      const step = document.getElementById("job-step");
      const logs = document.getElementById("job-logs");
      const cancelBtn = document.getElementById("btn-cancel");
      st.className = "status-tag " + (job.status || "");
      const labels = {{
        idle: "In attesa",
        running: "In esecuzione...",
        passed: "COMPLETATO (PASS)",
        failed: "FALLITO",
        cancelled: "ANNULLATO"
      }};
      st.textContent = (labels[job.status] || job.status) + (job.recipe_title ? ` · ${{job.recipe_title}}` : "");
      step.textContent = job.total_steps > 0 && job.current_step > 0
        ? `Step ${{job.current_step}}/${{job.total_steps}}: ${{job.current_step_label || ""}}`
        : "";
      cancelBtn.disabled = job.status !== "running";
      if (job.logs && job.logs.length > 0) {{
        logs.textContent = job.logs.join("\\n");
        logs.scrollTop = logs.scrollHeight;
      }}
    }}

    async function refresh() {{
      const resp = await fetch("/api/state");
      if (!resp.ok) return;
      const data = await resp.json();
      currentState = data.state;
      renderMetrics(data.state);
      renderEngineSelector(data.state, data.job);
      renderLiveTelemetry(data.state);
      renderRecipes(data.recipes, data.job);
      renderJob(data.job);
    }}

    async function selectEngine(engineName) {{
      const resp = await fetch("/api/engine", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "X-Omen-Token": OMEN_TOKEN
        }},
        body: JSON.stringify({{ engine: engineName }})
      }});
      if (!resp.ok) {{
        const err = await resp.json().catch(() => ({{ detail: "Errore HTTP " + resp.status }}));
        alert(err.detail || "Impossibile cambiare motore");
      }}
      await refresh();
    }}

    async function runRecipe(recipe) {{
      if (recipe.confirm_message && !window.confirm(recipe.confirm_message)) return;
      const resp = await fetch("/api/run", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "X-Omen-Token": OMEN_TOKEN
        }},
        body: JSON.stringify({{ recipe_id: recipe.id }})
      }});
      if (!resp.ok) {{
        const err = await resp.json().catch(() => ({{ detail: "Errore HTTP " + resp.status }}));
        alert(err.detail || "Richiesta rifiutata");
      }}
      await refresh();
    }}

    async function setThinkingMode(mode) {{
      const resp = await fetch("/api/thinking", {{
        method: "POST",
        headers: {{
          "Content-Type": "application/json",
          "X-Omen-Token": OMEN_TOKEN
        }},
        body: JSON.stringify({{ mode }})
      }});
      if (!resp.ok) {{
        const err = await resp.json().catch(() => ({{ detail: "Errore HTTP " + resp.status }}));
        alert(err.detail || "Impossibile cambiare modalità Thinking");
      }}
      await refresh();
    }}

    for (const mode of ["auto", "on", "off"]) {{
      document.getElementById("btn-think-" + mode).onclick = () => setThinkingMode(mode);
    }}

    document.getElementById("btn-cancel").onclick = async () => {{
      await fetch("/api/cancel", {{
        method: "POST",
        headers: {{ "X-Omen-Token": OMEN_TOKEN }}
      }});
      await refresh();
    }};

    document.getElementById("btn-status").onclick = () => {{
      runRecipe({{ id: "status_detail" }});
    }};

    refresh();
    setInterval(refresh, 1500);
  </script>
</body>
</html>
"""


def create_control_app(
    preset_path: Path = DEFAULT_PRESET,
    *,
    runner: JobRunner | None = None,
    state_provider: Callable[[], dict[str, Any]] | None = None,
    thinking_setter: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
    ui_token: str | None = None,
    models_dir_override: Path | None = None,
) -> FastAPI:
    token = ui_token or secrets.token_urlsafe(32)
    job_runner = runner or JobRunner()
    selected_engine_box: dict[str, str | None] = {"engine": None}

    def _get_state() -> dict[str, Any]:
        if state_provider is not None:
            st = dict(state_provider())
            if selected_engine_box["engine"] and not st.get("engine_running"):
                st["active_engine"] = selected_engine_box["engine"]
                for e in st.get("available_engines") or []:
                    if e.get("name") == selected_engine_box["engine"]:
                        st["active_engine_launch_mode"] = e.get("launch_mode", "script")
            return st
        return get_system_state(
            preset_path,
            models_dir_override=models_dir_override,
            selected_engine=selected_engine_box["engine"],
        )

    def _default_set_thinking(mode: str, state: dict[str, Any]) -> dict[str, Any]:
        return set_router_thinking_mode(
            str(state.get("router_base_url") or "http://127.0.0.1:4000"),
            Path(str(state.get("runtime_dir") or (_REPO_ROOT / ".runtime"))),
            mode,
        )

    apply_thinking = thinking_setter or _default_set_thinking

    app = FastAPI(title="Sistema One Control Center", docs_url=None, redoc_url=None)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        _assert_loopback_and_csrf(request, token, require_token=False)
        return HTMLResponse(content=_render_webui_html(token))

    @app.get("/api/state")
    def api_state(request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=False)
        state = _get_state()
        recipe_map = build_recipes_for_state(
            state,
            preset_path=preset_path,
            models_dir_override=models_dir_override,
        )
        return JSONResponse(
            {
                "state": state,
                "recipes": [recipe_to_dict(r, state) for r in recipe_map.values()],
                "job": job_runner.snapshot(),
            }
        )

    @app.get("/api/job")
    def api_job(request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=False)
        return JSONResponse(job_runner.snapshot())

    @app.post("/api/engine")
    def api_engine(body: EngineSelectRequest, request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=True)
        state = _get_state()
        if state.get("engine_running"):
            raise HTTPException(
                status_code=409,
                detail="Impossibile cambiare motore mentre è attivo: esegui prima 'Spegni tutto'.",
            )
        chosen = str(body.engine or "").strip().lower()
        available = {str(e["name"]) for e in (state.get("available_engines") or [])}
        if not available:
            from app.backends.registry import discover_backends

            available = set(discover_backends().keys())
        if chosen not in available:
            raise HTTPException(
                status_code=400,
                detail=f"Motore sconosciuto '{chosen}'. Disponibili: {', '.join(sorted(available))}",
            )
        selected_engine_box["engine"] = chosen
        return JSONResponse({"active_engine": chosen})

    @app.post("/api/run")
    def api_run(body: RunRequest, request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=True)
        state = _get_state()
        recipe_map = build_recipes_for_state(
            state,
            preset_path=preset_path,
            models_dir_override=models_dir_override,
        )
        if body.recipe_id not in recipe_map:
            raise HTTPException(status_code=400, detail=f"recipe_id sconosciuto: {body.recipe_id}")

        recipe = recipe_map[body.recipe_id]
        ok, reason = check_recipe_precondition(recipe, state)
        if not ok:
            raise HTTPException(status_code=409, detail=reason or "Precondizione non soddisfatta.")

        try:
            snap = job_runner.start(recipe)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(status_code=202, content=snap)

    @app.post("/api/thinking")
    def api_thinking(body: ThinkingToggleRequest, request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=True)
        mode = str(body.mode or "").strip().lower()
        if mode not in {"auto", "on", "off"}:
            raise HTTPException(status_code=400, detail=f"Modalità thinking non valida: '{body.mode}' (auto | on | off)")
        state = _get_state()
        if not state.get("engine_running"):
            raise HTTPException(status_code=409, detail="Il motore non è attivo. Avvialo prima di cambiare Thinking.")
        try:
            res = apply_thinking(mode, state)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return JSONResponse(res)

    @app.post("/api/cancel")
    def api_cancel(request: Request) -> JSONResponse:
        _assert_loopback_and_csrf(request, token, require_token=True)
        return JSONResponse(job_runner.cancel())

    return app


def check_port_bindable(host: str, port: int) -> bool:
    if host not in _LOOPBACK_HOSTS:
        return False
    probe_host = "127.0.0.1" if host == "localhost" else host
    if not _is_port_free(probe_host, port):
        return False
    family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((probe_host, port))
            return True
        except OSError:
            return False


def run_web_server(
    preset_path: Path = DEFAULT_PRESET,
    *,
    host: str = "127.0.0.1",
    port: int = 4040,
    open_browser: bool = True,
) -> int:
    if host not in _LOOPBACK_HOSTS:
        print(
            f"ERRORE: la WebUI può fare bind solo su loopback (127.0.0.1/localhost/::1), ricevuto '{host}'.",
            file=sys.stderr,
        )
        return 1

    if not check_port_bindable(host, port):
        print(
            f"ERRORE: la porta http://{host}:{port} è già occupata (Control Center già aperto o altra app).",
            file=sys.stderr,
        )
        return 1

    app = create_control_app(preset_path=preset_path)
    url = f"http://{host}:{port}"
    print(f"[Control Center] WebUI locale attiva su {url} (Ctrl+C per chiudere; il motore resta attivo)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def _default_cli_step_executor(_step: RecipeStep, cmd: list[str]) -> int:
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=_utf8_subprocess_env())
    return int(proc.returncode)


def _execute_cli_recipe(
    recipe: Recipe,
    state: dict[str, Any],
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    step_executor: Callable[[RecipeStep, list[str]], int],
) -> int:
    ok, reason = check_recipe_precondition(recipe, state)
    if not ok:
        output_fn(f"\n[BLOCCATO] {reason}")
        return 1

    if recipe.confirm_message:
        ans = input_fn(f"\n{recipe.confirm_message} [s/N]: ").strip().lower()
        if ans not in ("s", "si", "sì", "y", "yes"):
            output_fn("Operazione annullata.")
            return 0

    for idx, step in enumerate(recipe.steps, start=1):
        cmd = step_to_command(step, repo_root=_REPO_ROOT)
        output_fn(f"\n--- Step {idx}/{len(recipe.steps)}: {step.label} ---")
        output_fn(f"$ {' '.join(cmd)}")
        rc = int(step_executor(step, cmd))
        if rc != 0:
            output_fn(f"\nESITO: FAIL (step {idx}/{len(recipe.steps)}, exit={rc}). Sequenza interrotta.")
            return rc

    output_fn(f"\nESITO: PASS — {recipe.title}")
    if recipe.id.startswith("start_"):
        output_fn(f"Endpoint IDE: {state['engine_url']} | Modello: {state['model_name']}")
    return 0


def run_cli_wizard(
    preset_path: Path = DEFAULT_PRESET,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    step_executor: Callable[[RecipeStep, list[str]], int] | None = None,
    state_provider: Callable[[], dict[str, Any]] | None = None,
    web_launcher: Callable[[], int] | None = None,
) -> int:
    executor = step_executor or _default_cli_step_executor
    selected_engine: str | None = None
    launch_web = web_launcher or (lambda: run_web_server(preset_path))

    def _read_state() -> dict[str, Any]:
        if state_provider is not None:
            st = dict(state_provider())
            if selected_engine and not st.get("engine_running"):
                st["active_engine"] = selected_engine
            return st
        return get_system_state(preset_path, selected_engine=selected_engine)

    while True:
        state = _read_state()
        recipe_map = build_recipes_for_state(state, preset_path=preset_path)
        running = bool(state.get("engine_running"))
        installed = bool(state.get("active_variant_installed"))
        active_eng = str(state.get("active_engine") or "llamacpp")

        output_fn("\n==========================================")
        output_fn("   SISTEMA ONE · CONTROL CENTER GUIDATO")
        output_fn("==========================================")
        if running:
            output_fn(f"Motore : ATTIVO [{active_eng}] -> URL IDE: {state['engine_url']} (model: {state['model_name']})")
        else:
            output_fn(f"Motore : FERMO  [selezionato: {active_eng}]")
        fit = state.get("model_fit")
        fit_str = f" · Fit: {fit.get('fit_text')} (KV {fit.get('kv_cache_gib')} GiB)" if isinstance(fit, dict) else ""
        output_fn(
            f"Modello: {state['active_variant']} "
            f"({'pronto su disco' if installed else 'non scaricato'}){fit_str}"
        )
        gpu = state.get("gpu")
        gpu_str = (
            f" | GPU: {gpu.get('temp_c')}°C {gpu.get('vram_used_mib')}/{gpu.get('vram_total_mib')} MiB"
            if isinstance(gpu, dict)
            else ""
        )
        batt_str = " | [A BATTERIA]" if state.get("on_battery") is True else ""
        output_fn(f"Risorse: RAM libera {state['ram_free_gib']}/{state['ram_total_gib']} GiB{gpu_str}{batt_str}")
        live = state.get("live_telemetry")
        if running and isinstance(live, dict):
            tps_s = f"{live['avg_decode_tps']} tok/s" if live.get("avg_decode_tps") is not None else "n/d"
            hit_s = f"{live['avg_cache_hit_ratio'] * 100:.1f}%" if live.get("avg_cache_hit_ratio") is not None else "n/d"
            think_mode = str(live.get("thinking_override") or "auto").upper()
            output_fn(
                f"Live   : attive={live.get('active_requests', 0)} | TPS medio={tps_s} | "
                f"cache_hit={hit_s} | thinking={think_mode} | turni={live.get('total_completed', 0)}"
            )
            ctx_used = live.get("context_used_tokens")
            ctx_limit = live.get("context_limit_tokens") or 32768
            ctx_pct = live.get("context_pct")
            ctx_status = live.get("context_status")
            if ctx_used is not None and ctx_pct is not None:
                warn_tag = ""
                if ctx_status == "critical":
                    warn_tag = " [CRITICO: apri una nuova chat IDE per evitare context-shift!]"
                elif ctx_status == "warn":
                    warn_tag = " [ATTENZIONE: finestra quasi piena]"
                output_fn(f"Contesto: {ctx_used}/{ctx_limit} tok ({ctx_pct:.1f}%){warn_tag}")

        rec_coding = " (Consigliato)" if (installed and not running) else ""
        rec_stop = " (Consigliato)" if running else ""
        rec_model = " (Consigliato ora)" if not installed else ""

        output_fn("\nCosa vuoi fare adesso?")
        output_fn(f"  [1] Avvia per Coding quotidiano ({active_eng} · {state['active_variant']}){rec_coding}")
        output_fn("  [2] Avvia con altro profilo (Prestazioni / Silenzioso)")
        output_fn(f"  [3] Spegni tutto e controlla che sia pulito{rec_stop}")
        output_fn("  [4] Controllo pre-volo completo (doctor)")
        if running:
            output_fn("  [5] Verifica velocità, contratto e stabilità (Bench / Contract / Soak) (Consigliato)")
        else:
            output_fn("  [5] Trova impostazioni più veloci per questo PC (Auto-Tune)")
        output_fn(f"  [6] Installa o cambia modello GGUF{rec_model}")
        if not running:
            output_fn(f"  [E] Cambia motore di inferenza (attuale: {active_eng})")
        if running:
            output_fn("  [T] Cambia Thinking Qwen4 a caldo (Auto / Sempre ON / Sempre OFF)")
        output_fn("  [S] Stato dettagliato GPU / RAM / processi")
        output_fn("  [W] Apri WebUI locale (http://127.0.0.1:4040)")
        output_fn("  [0] Esci")

        try:
            choice = input_fn("\nScelta: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nUscita.")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("Uscita.")
            return 0

        if choice == "w":
            launch_web()
            continue

        if choice == "e":
            if running:
                output_fn("Spegni prima il motore ([3]) per cambiare backend.")
                continue
            engines = state.get("available_engines") or []
            if not engines:
                output_fn("Nessun backend trovato in backends/.")
                continue
            output_fn("\nMotori disponibili in backends/:")
            for idx, eng in enumerate(engines, start=1):
                mark = " *" if eng["name"] == active_eng else ""
                output_fn(f"  [{idx}] {eng['name']:12s} — {eng['display_name']}{mark}")
            output_fn("  [0] Indietro")
            try:
                sub = input_fn("Motore: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return 0
            if sub.isdigit():
                i_sel = int(sub)
                if 1 <= i_sel <= len(engines):
                    selected_engine = str(engines[i_sel - 1]["name"])
                    output_fn(f"[OK] Motore selezionato: {selected_engine}")
            elif any(e["name"] == sub for e in engines):
                selected_engine = sub
                output_fn(f"[OK] Motore selezionato: {selected_engine}")
            continue

        if choice == "t":
            if not running:
                output_fn("Il motore non è attivo. Avvialo prima di cambiare Thinking.")
                continue
            output_fn("\nModalità Thinking Qwen4 (cambio istantaneo senza riavvio):")
            output_fn("  [1] AUTO (adattivo: ON su errori/debug/@deep, OFF su step meccanici/@fast)")
            output_fn("  [2] ON   (sempre attivo sui turni reali)")
            output_fn("  [3] OFF  (sempre spento, massima velocità)")
            output_fn("  [0] Indietro")
            try:
                sub = input_fn("Scelta [1/2/3/0]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return 0
            mode_map = {"1": "auto", "2": "on", "3": "off", "auto": "auto", "on": "on", "off": "off"}
            if sub in mode_map:
                try:
                    res = set_router_thinking_mode(
                        str(state.get("router_base_url") or "http://127.0.0.1:4000"),
                        Path(str(state.get("runtime_dir") or (_REPO_ROOT / ".runtime"))),
                        mode_map[sub],
                    )
                    output_fn(f"[OK] Thinking impostato a caldo -> {str(res.get('mode', mode_map[sub])).upper()}")
                except Exception as exc:
                    output_fn(f"[ERRORE] Impossibile aggiornare Thinking: {exc}")
            continue

        if choice == "s":
            _execute_cli_recipe(
                recipe_map["status_detail"],
                state,
                input_fn=input_fn,
                output_fn=output_fn,
                step_executor=executor,
            )
            continue

        if choice == "1":
            _execute_cli_recipe(
                recipe_map["start_coding"],
                state,
                input_fn=input_fn,
                output_fn=output_fn,
                step_executor=executor,
            )
            continue

        if choice == "2":
            output_fn("\nScegli profilo di avvio:")
            output_fn("  [1] Massime prestazioni (Focus suspend + GPU performance · a corrente)")
            output_fn("  [2] Silenzioso / ventole basse (GPU quiet + battery guard)")
            output_fn("  [0] Indietro")
            try:
                sub = input_fn("Profilo [1/2/0]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return 0
            if sub == "1":
                _execute_cli_recipe(
                    recipe_map["start_performance"],
                    state,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    step_executor=executor,
                )
            elif sub == "2":
                _execute_cli_recipe(
                    recipe_map["start_quiet"],
                    state,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    step_executor=executor,
                )
            continue

        if choice == "3":
            _execute_cli_recipe(
                recipe_map["stop_and_audit"],
                state,
                input_fn=input_fn,
                output_fn=output_fn,
                step_executor=executor,
            )
            continue

        if choice == "4":
            _execute_cli_recipe(
                recipe_map["doctor_full"],
                state,
                input_fn=input_fn,
                output_fn=output_fn,
                step_executor=executor,
            )
            continue

        if choice == "5":
            if running:
                output_fn("\nQuale test live vuoi eseguire?")
                output_fn("  [1] Test rapido (Benchmark + Soak 10 turni) (Consigliato)")
                output_fn("  [2] Verifica contratto 4-tier + SSE + tool_calls")
                output_fn("  [3] Soak completo (60 turni)")
                output_fn("  [0] Indietro")
                try:
                    sub = input_fn("Test [1/2/3/0]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    return 0
                if sub == "1":
                    _execute_cli_recipe(
                        recipe_map["verify_quick"],
                        state,
                        input_fn=input_fn,
                        output_fn=output_fn,
                        step_executor=executor,
                    )
                elif sub == "2":
                    _execute_cli_recipe(
                        recipe_map["verify_contract"],
                        state,
                        input_fn=input_fn,
                        output_fn=output_fn,
                        step_executor=executor,
                    )
                elif sub == "3":
                    _execute_cli_recipe(
                        recipe_map["soak_full"],
                        state,
                        input_fn=input_fn,
                        output_fn=output_fn,
                        step_executor=executor,
                    )
            else:
                _execute_cli_recipe(
                    recipe_map["auto_tune"],
                    state,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    step_executor=executor,
                )
            continue

        if choice == "6":
            output_fn("\nVarianti GGUF supportate su 32 GB RAM:")
            for v in state.get("variants", []):
                if not v.get("guided_allowed"):
                    continue
                mark = "INSTALLATO" if v.get("installed") else "assente"
                output_fn(f"  - {v['name']} ({v['expected_size_gb']} GB): {mark}")
            output_fn("  [1] iq4_xs (Consigliato · 32.3 GB con mmap/Engram)")
            output_fn("  [2] q4_k_m (Qualità alta · 37.4 GB · sostituisce file precedente)")
            output_fn("  [3] base_iq4_xs (Modello ufficiale Qwen4 · 32.3 GB · sostituisce)")
            output_fn("  [0] Indietro")
            try:
                sub = input_fn("Modello [1/2/3/0]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                return 0
            model_map = {
                "1": "model_iq4_xs",
                "2": "model_q4_k_m",
                "3": "model_base_iq4_xs",
            }
            if sub in model_map:
                _execute_cli_recipe(
                    recipe_map[model_map[sub]],
                    state,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    step_executor=executor,
                )
            continue

        output_fn("Scelta non riconosciuta. Usa 1-6, E, S, W oppure 0.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sistema One — Control Center Guidato (CLI + WebUI locale)")
    parser.add_argument(
        "--mode",
        choices=["cli", "web"],
        default="cli",
        help="Modalità di esecuzione: cli (menu interattivo) oppure web (WebUI locale)",
    )
    parser.add_argument("--preset", type=Path, default=DEFAULT_PRESET, help="Preset modello YAML")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host loopback WebUI (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=4040, help="Porta WebUI locale (default 4040)")
    parser.add_argument("--no-browser", action="store_true", help="Non aprire automaticamente il browser in --mode web")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "web":
        sys.exit(
            run_web_server(
                args.preset,
                host=args.host,
                port=args.port,
                open_browser=not args.no_browser,
            )
        )
    sys.exit(run_cli_wizard(args.preset))


if __name__ == "__main__":
    main()
