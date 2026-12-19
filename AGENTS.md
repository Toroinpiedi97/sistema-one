# AGENTS.md — Istruzioni Interne di Progetto (Sistema One)

Questo file definisce le **regole architetturali non negoziabili**, la mappa dei moduli e le verifiche obbligatorie per qualsiasi sviluppo umano o assistito da agenti AI su **Sistema One**.

---

## 1. Architettura in Breve

Sistema One è un proxy/router OpenAI-compatibile locale (`127.0.0.1:4000/v1`) con **Selettore Dinamico di Motori** guidato da cartelle isolate in `backends/`:

- **`app/backends/spec.py`**: contratto immutabile `BackendSpec` (`ConfigDict(frozen=True)`), `ReasoningSpec`, algebra unificata `EffectiveReasoning` (`resolve_effective_reasoning()`, `apply_effective_reasoning()`, `apply_backend_reasoning()`), `strip_unsupported_params()`, `sanitize_history_thinking()`.
- **`app/backends/registry.py`**: discovery dinamica di `backends/*/profile.yaml` (ignora cartelle con prefisso `_` o `.`), `load_backend_spec()`, `resolve_active_backend()`, `apply_backend_to_router_config()`, `collect_all_backend_process_names()`, `scaffold_backend()`.
- **`app/backends/sse_normalizer.py`**: automa di Mealy context-aware `ThinkTextFilter`, `ThinkSSEFilter` (decoder UTF-8 incrementale, flush pre-`finish_reason`/`[DONE]`), `StreamMetricsAccumulator` (metriche `timings` + fallback OpenAI `usage.prompt_tokens_details.cached_tokens`, `empty_content_on_length`, `truncated_tool_call`), `extract_completion_diagnostics()`.
- **`app/backends/disconnect_guard.py`**: cancellazione full-duplex ownership-safe (`send_with_disconnect_guard()`, `iter_bytes_with_disconnect_guard()`) con coda limitata e singolo task lettore di `request.is_disconnected()`.
- **`app/backends/proxy.py`**: percorso unico guidato da `BackendSpec` ed `EffectiveReasoning`, fallback `chat_template_kwargs` (`#33743`), TPS Guard e `KeepAwake`.
- **`app/state/residency.py`**: coordinamento VRAM e healthcheck unificato basato su `BackendSpec` (`health_url` + `fallback_health_url`).
- **`app/storage/telemetry.py`**: SQLite WAL (`sysrouter_telemetry.db`) con migrazioni automatiche idempotenti, redazione segreti e report A/B `summary_by_engine`.
- **`app/system/backend_preflight.py`**: controlli fail-fast pre-avvio (binario, launcher, porte, RAM, VRAM), `build_launcher_command()`, `run_backend_stop_command()`.
- **`scripts/`**:
  - `start.sh`: dispatcher Linux/macOS (`--engine`, PID file, `setsid`, `trap` process-group + `stop_command`).
  - `engine.py`: supervisore cross-platform Linux/Windows (`up`, `down`, `status`, `doctor`, `engines`, `new-backend`, `contract`, `bench`, `tune`, `soak`, `audit`).
  - `control.py` + `app/system/control_recipes.py`: Control Center WebUI (`127.0.0.1:4040`) e CLI guidata.
  - `ai_focus.py`: ottimizzatore VRAM/RAM/CPU con protezione dinamica di tutti i processi in `backends/`.
  - `test_backend_contract.py`: validatore contratto 4-tier + SSE + `tool_calls` JSON.

---

## 2. Invarianti Non Negoziabili (Hard Guardrails)

1. **Zero `if engine == ...` nel core `app/`:**
   - Nessun nome di motore (`basalt`, `strata`, `llamacpp`, ecc.) deve apparire in rami condizionali dentro `app/`.
   - Tutte le differenze tra motori (flag CLI, env var di binario/modello/fallback, modalità reasoning, chiavi da rimuovere, `stop_command`, `launch_mode`) vanno dichiarate esclusivamente in `backends/<nome>/profile.yaml` e nei rispettivi `start.sh` / `start.ps1`.
   - Anche il backend default (`llamacpp`) passa dallo stesso identico contratto `BackendSpec` degli altri backend.

2. **Semantica `reasoning_budget_tokens` (Trappola critica):**
   - In **Basalt** e **Strata**, `reasoning_budget_tokens: 0` significa **illimitato (nessun cap)**, NON disabilitato (`disabled_value: 64`, `unlimited_value: 0`).
   - In **llama.cpp**, `thinking_budget_tokens: 0` significa **disabilitato** e `-1` significa **illimitato**.
   - Non mescolare mai le due semantiche: usa sempre `ReasoningSpec` in `profile.yaml`.

3. **Invarianti Prefix Cache (Qwen4 / Gated DeltaNet):**
   - Su Basalt e Strata mantenere `reasoning.fixed_effort: "high"` costante durante la sessione variando solo `reasoning_budget_tokens`, per non alterare il system prefix.
   - Su turni `SIDECAR_BYPASS`, `apply_backend_reasoning()` deve rimuovere tutte le chiavi di ragionamento in conflitto (`reasoning_effort`, `reasoning_budget_tokens`, `thinking_budget_tokens`, `think`, `chat_template_kwargs`) prima di applicare `spec.reasoning.sidecar` e `sidecar_extra_params`.
   - `sanitize_history_thinking()` ripulisce `<think>` / `reasoning_content` **esclusivamente** dai turni `assistant` strettamente precedenti all'ultimo messaggio umano `user`, preservando i loop multi-tool correnti e senza mai mutare le liste/dict di input in-place.
   - Su `profiles/config.omen_qwen4.yaml` e `config.yaml` (Qwen4 Unified): mantenere `pruning.enabled: false`, `tool_trimming.enabled: false`, `output_budget.apply_max_tokens_cap: false`.

4. **Guardrail `llama.cpp` #33673 (MTP):**
   - Non impostare **mai** `--spec-draft-n-max >= 2` nei preset (`profiles/models/*.yaml`), `tune_grid` o script di avvio finché `ggml-org/llama.cpp#33673` è aperto.
   - Mantenere `--no-mmproj` nei preset per non sprecare VRAM.

5. **Shutdown sicuro cross-platform & Niente hot-swap VRAM:**
   - La selezione motore avviene all'avvio (`--engine`). Il Control Center rifiuta `POST /api/engine` con HTTP `409` se un motore è in esecuzione.
   - Motori che avviano demoni in background (es. `strata launch --no-tui --yes`) devono dichiarare `stop_command` in `profile.yaml`: `engine.py` e `start.sh` lo invocano direttamente allo spegnimento senza affidarsi a `trap`/`finally` sotto `WindowsJobController`.
   - Soglia VRAM di default sui profili 12 GB: `min_free_vram_gb: 8.5` (warning di default, bloccante solo con `--strict-preflight`).

6. **Sicurezza Locale (Fail-Closed):**
   - Ogni backend con `is_local: true`, il router (`:4000`) e la Control Center WebUI (`:4040`) devono fare bind solo su loopback (`127.0.0.1`, `localhost`, `::1`).
   - Tutti gli endpoint `/v1/admin/*` sono protetti da token Bearer (`SYSROUTER_ADMIN_TOKEN` o `.runtime/admin.token` con permessi `0600`). Se assente, rifiutano con fail-closed.
   - Le API key dei backend passano via env o file `0600` (`BACKEND_API_KEY_FILE`, `--api-key-file`), **mai** come argomento CLI visibile in `ps`/Task Manager.
   - `optimizer.auto_optimize_on_start` deve restare `false` in tutti i profili YAML.
   - Ogni `POST` sul Control Center richiede header `X-Omen-Token`, verifica `Host` loopback e `Origin` loopback.

---

## 3. Standard di Codice & Gate di Verifica Obbligatori

- **Nessun dead code, nessun placeholder:** zero `TODO`, `FIXME`, rami legacy duplicati o `except: pass` che nascondano errori critici.
- **Immutabilità e typing esplicito:** preferire Pydantic `frozen=True` / `@dataclass(frozen=True)` e type annotations complete (`from __future__ import annotations`).
- **Prima di considerare completata qualsiasi modifica**, eseguire tutti i gate:

```bash
# 1. Suite completa di test
pytest -v

# 2. Gate anti-dead-code
ruff check --select F401,F841,ERA001,ARG app/ scripts/
ruff check --select F401,F841,ERA001 tests/

# 3. Validazione sintassi script bash e discovery motori
bash -n scripts/start.sh scripts/omen.sh backends/*/start.sh backends/_template/start.sh
./scripts/start.sh --list-engines
./scripts/omen.sh engines

# 4. Verifica assenza di rami engine-specific in app/
rg -n "if .*engine.*==" app/
```
