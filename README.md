# Sistema One — Local Inference Router & Dynamic Backend Selector

**Sistema One** è un router e proxy locale OpenAI-compatibile (`http://127.0.0.1:4000/v1`, modello virtuale `sysrouter/auto`) progettato per agenti di coding (Cline, Roo Code, Continue, Aider, OpenCode) su workstation locali consumer (ottimizzato per **HP Omen Max AI — RTX 5070 Ti 12 GB VRAM, 32 GB RAM, AMD Ryzen AI 9**, compatibile con Linux e Windows 11).

Un unico core Python gestisce routing/budgeting del ragionamento, protezione della prefix cache, normalizzazione SSE, cancellazione immediata su disconnect, **AI Focus Mode** e telemetria A/B su SQLite, mentre lo strato di inferenza sottostante è un **Selettore Dinamico di Motori** guidato da cartelle isolate in [`backends/`](backends/README.md):

- **[Basalt](https://github.com/jesdga95/basalt)** (`backends/basalt/`) — Motore CUDA/Blackwell nativo per pack `.basalt` (`--ple-io direct`, `--kv int8|nvfp4`, `--api-key-file`).
- **[Strata](https://github.com/Niko1221/Strata)** (`backends/strata/`) — Motore locale multi-hardware (NVIDIA, AMD, Intel, Apple) per `.strata` e `.gguf`, con shutdown pulito tramite `stop_command: ["strata", "launch", "--stop"]`.
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** (`backends/llamacpp/`, default) — `llama-server` GGUF con gestione preset, varianti quantizzate, auto-fit VRAM/KV e guardrail runtime.
- **Qualsiasi altro motore OpenAI-compatibile** (`vLLM`, `SGLang`, `TabbyAPI`, `MLX`, ecc.) — aggiungibile in pochi secondi con il template [`backends/_template/`](backends/_template/) e il comando `new-backend`.

---

## Perché un Selettore Integrato (e non un proxy sopra al proxy)

- **Un solo endpoint per l'IDE:** il tuo agente di coding punta sempre a `http://127.0.0.1:4000/v1` con modello `sysrouter/auto`. Tutti i motori usano la porta interna `127.0.0.1:8081` (uno alla volta, **selezione all'avvio**, nessun hot-swap fragile in VRAM).
- **Zero `if engine == ...` nel core:** `app/` parla solo OpenAI HTTP e legge il contratto dichiarativo immutabile `BackendSpec` da `backends/<nome>/profile.yaml`. Tutta la logica specifica del motore (flag CLI, variabili ambiente, parametro reasoning, chiavi da filtrare, comando di stop) vive solo nella sua sottocartella.
- **Benchmark A/B reali a parità di task:** `sysrouter_telemetry.db` registra `engine`, `model`, `ttft_ms`, `decode_tps`, `cache_hit_ratio`, `finish_reason`, `empty_content_on_length` e `truncated_tool_call`, aggregandoli per motore su `GET /v1/admin/calibration` (`summary_by_engine`).

---

## Struttura del Repository

```text
sistema-one/
├── app/                         # Core unico FastAPI + httpx (OpenAI HTTP + BackendSpec)
│   ├── backends/
│   │   ├── spec.py              # Contratto BackendSpec, algebra EffectiveReasoning (precedenze reasoning), sanitize_history_thinking
│   │   ├── registry.py          # Discovery dinamica backends/*, scaffolding da _template
│   │   ├── sse_normalizer.py    # Automa di Mealy ThinkTextFilter, SSE UTF-8 incrementale, diagnostica troncamenti
│   │   ├── disconnect_guard.py  # Cancellazione full-duplex ownership-safe (prefill + streaming)
│   │   └── proxy.py             # Proxy unico guidato da BackendSpec/EffectiveReasoning, TPS guard, KeepAwake
│   ├── router/                  # Unified Rules (Fase 1), Laya CPU (Fase 2/3), ToolTrimmer, Pruner, Consult
│   ├── state/                   # SessionStore (hysteresis/circuit-breaker) e ResidencyManager
│   ├── storage/                 # TelemetryDB (SQLite WAL + A/B) e LiveTelemetryRing (in-memory)
│   └── system/                  # Preflight condiviso, AI Focus optimizer, GPU/Windows runtime, Control recipes
├── backends/                    # Motori isolati (scoperte dinamicamente)
│   ├── basalt/                  # profile.yaml + start.sh + start.ps1
│   ├── strata/                  # profile.yaml + start.sh + start.ps1
│   ├── llamacpp/                # profile.yaml + start.sh + start.ps1 (default)
│   └── _template/               # Template pronto per nuovi motori (ignorato in discovery)
├── profiles/                    # Profili router YAML e preset modelli GGUF (profiles/models/)
├── scripts/
│   ├── start.sh                 # Dispatcher Linux/macOS: ./scripts/start.sh --engine basalt|strata|llamacpp
│   ├── omen.sh / omen.ps1       # Entrypoint unificato Linux/Windows (Control Center, engine, setup, focus)
│   ├── engine.py                # Supervisore cross-platform (up/down/status/doctor/engines/new-backend/contract)
│   ├── control.py               # Control Center WebUI (:4040) + CLI wizard interattivo
│   ├── ai_focus.py              # Ottimizzatore VRAM/RAM/CPU con protezione dinamica di tutti i backend
│   ├── test_backend_contract.py # Validatore contratto 4-tier + SSE + tool_calls JSON
│   └── train_laya.py            # Addestramento e calibrazione Laya su CPU (0 MB VRAM)
└── docs/ARCHITECTURE.md         # Documentazione architetturale completa
```

---

## Avvio Rapido

### 1. Installazione dipendenze

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"            # Aggiungi ",laya" per Fase 2/3 Laya su CPU
```

### 2. Scopri i motori disponibili

```bash
# Linux / macOS
./scripts/start.sh --list-engines
./scripts/omen.sh engines

# Windows (PowerShell)
.\scripts\omen.ps1 engines
```

### 3. Avvia con il motore scelto

#### Opzione A — Control Center (WebUI locale `:4040` o CLI guidata)

```bash
# WebUI locale su http://127.0.0.1:4040 (selettore motore integrato, telemetria live, switch Thinking a caldo)
./scripts/omen.sh ui               # Windows: .\scripts\omen.ps1 ui

# CLI interattiva guidata
./scripts/omen.sh menu             # Windows: .\scripts\omen.ps1 menu
```

#### Opzione B — Dispatcher Linux/macOS (`scripts/start.sh`)

```bash
# llama.cpp (default)
./scripts/start.sh --engine llamacpp

# Basalt (imposta BASALT_MODEL verso il tuo pack .basalt)
BASALT_MODEL=/percorso/qwen4-35b-a3b.basalt ./scripts/start.sh --engine basalt

# Strata (imposta STRATA_MODEL verso .strata/.gguf oppure STRATA_CONFIG / STRATA_PRESET)
STRATA_MODEL=/percorso/qwen4-35b-a3b.strata ./scripts/start.sh --engine strata

# Preflight rigoroso (trasforma warning RAM < 16 GB o VRAM < 8.5 GB in errore bloccante)
./scripts/start.sh --engine basalt --strict-preflight
```

#### Opzione C — Supervisore cross-platform (`scripts/omen.sh` / `scripts/omen.ps1`)

```bash
# Linux / macOS
./scripts/omen.sh --engine basalt doctor
./scripts/omen.sh --engine basalt up --focus
./scripts/omen.sh status
./scripts/omen.sh down

# Windows PowerShell
.\scripts\omen.ps1 --engine strata doctor
.\scripts\omen.ps1 --engine strata up --focus
.\scripts\omen.ps1 status
.\scripts\omen.ps1 down
```

### 4. Collega il tuo agente di coding

Configura Cline, Roo Code, Continue, Aider o OpenCode su:
- **Base URL:** `http://127.0.0.1:4000/v1`
- **Model:** `sysrouter/auto`
- **API Key:** qualsiasi stringa (o la tua `LLAMA_API_KEY` se configurata)

---

## Aggiungere un Nuovo Motore in 3 Comandi

```bash
# 1. Genera la cartella isolata dal template (crea profile.yaml, start.sh, start.ps1)
./scripts/omen.sh new-backend vllm

# 2. Personalizza backends/vllm/profile.yaml e backends/vllm/start.sh (e start.ps1 su Windows)

# 3. Avvia e valida il contratto sui 4 tier + SSE + tool_calls JSON
./scripts/start.sh --engine vllm
./scripts/omen.sh contract --url http://127.0.0.1:4000
```

Il nuovo motore appare automaticamente in `start.sh --list-engines`, `omen.sh engines`, `ai_focus.py` (protezione processo + boost priorità) e nel selettore della Control Center WebUI/CLI. Vedi [`backends/README.md`](backends/README.md) per lo schema completo di `profile.yaml`.

---

## Protezione delle 5 Criticità Reali in Produzione

1. **Prefix Cache preservata (Qwen4 / Gated DeltaNet):**
   - Su Basalt e Strata il profilo default usa `reasoning.mode: reasoning_budget_tokens` con `fixed_effort: "high"` (così il system prefix non cambia al variare del tier) e budget per tier (`trivial: 64`, `standard: 1024`, `worker_think: 2048`, `deep: 0` dove `0` = illimitato in Basalt/Strata).
   - I turni `sidecar` (titoli chat, riassunti IDE) sostituiscono completamente le chiavi di ragionamento con `reasoning_effort: "none"` (nessun parametro in conflitto).
   - `sanitize_history_thinking()` ripulisce `<think>` e `reasoning_content` **solo** dai turni `assistant` precedenti all'ultimo messaggio umano `user`, preservando intatti eventuali loop `tool_calls` in corso e senza mutare i payload originali in-place.
2. **Normalizzazione SSE & Diagnostica Troncamenti:**
   - Decoder UTF-8 incrementale e state-machine `<think>` a prova di chunk spezzati (`<thi` + `nk>`, accenti/emoji multi-byte).
   - Segnala in log e telemetria `empty_content_on_length` (budget bruciato nel thinking) e `truncated_tool_call` (JSON `tool_calls` troncato o malformato).
   - Validatore automatico `scripts/test_backend_contract.py` sui 4 tier (`@trivial`, `@std`, `worker_think`, `@deep`), SSE e `tool_calls`.
3. **Timeout separati & Disconnect Guard anti-zombie GPU:**
   - `connect_timeout_s: 5.0` separato da `read_timeout_s: 300.0` (evita retry duplicati su prefill lunghi a 32K token).
   - Polling di `request.is_disconnected()` ogni `250 ms` sia durante il prefill sia durante lo streaming SSE: se premi "Stop" nell'IDE, la richiesta verso il backend viene interrotta subito liberando GPU e risorse.
4. **Zero processi orfani / collisioni VRAM:**
   - PID file, process-group `trap` su `SIGINT`/`SIGTERM`/`EXIT` in `start.sh`, `WindowsJobController` su Windows e campo dichiarativo `stop_command` (es. `["strata", "launch", "--stop"]`) invocato direttamente allo spegnimento.
   - Preflight fail-fast su binario, porta backend (`:8081`), porta router (`:4000`), RAM libera e VRAM libera.
5. **Soglia RAM 16 GB & AI Focus dinamico:**
   - Warning esplicito pre-avvio se la RAM libera è sotto `min_free_ram_gb` (16 GB per MoE pinnati in RAM, soglia VRAM `8.5 GB` realistica su Windows 11; bloccante con `--strict-preflight`).
   - `scripts/ai_focus.py` legge tutti i binari da `backends/*/profile.yaml` per l'hard-guard di protezione e applica boost priorità al motore attivo.

---

## Routing, Thinking Budget e Apprendimento Continuo (Laya CPU)

- **Modalità Unified (default su `config.yaml` e `profiles/config.omen_qwen4.yaml`):**
  - **Fase 1 (attiva di default):** regole deterministiche (`unified_rules`) + override espliciti inline (`@trivial`, `@std`, `@deep`) + override live a caldo via Control Center o `POST /v1/admin/thinking` (`auto` / `on` / `off`).
  - **Fase 2 / 3 (opzionale):** **Laya su CPU** (`convaiinnovations/laya`, ~1 GB RAM, **0 MB VRAM**), addestrabile dai log reali di `sysrouter_telemetry.db`:
    ```bash
    python3 scripts/train_laya.py --reload-url http://127.0.0.1:4000/v1/admin/reload
    ```
- **Modalità Dual-Tier / Hybrid (opzionali):**
  - `profiles/config.local.yaml`: profilo locale multi-tier con Laya CPU, consulto compatto, `CacheSafeToolTrimmer` e `MonotonicContextPruner`.
  - `profiles/config.hybrid.yaml`: Worker locale + Architect cloud (es. OpenRouter) con `is_local: false` (0 swap VRAM).

---

## Telemetria A/B & Endpoint Amministrativi

Tutti gli endpoint `/v1/admin/*` sono **fail-closed**: richiedono `Authorization: Bearer $SYSROUTER_ADMIN_TOKEN` (o il token auto-generato in `.runtime/admin.token` con permessi `0600`).

| Endpoint | Scopo |
|---|---|
| `GET /health` | Stato router, `active_engine`, `active_model`, `available_engines` e healthcheck backend |
| `GET /v1/admin/calibration` | Report calibrazione, `token_savings`, `llama_timings`, **`summary_by_engine` (confronto A/B)** |
| `GET /v1/admin/live` | Telemetria live in-memory (TPS, cache hit, context meter 70%/85%, motore attivo) |
| `POST /v1/admin/thinking` | Switch a caldo `auto` / `on` / `off` del thinking |
| `POST /v1/admin/reload` | Hot-reload configurazione YAML, profilo backend e Laya |
| `GET /v1/admin/resources` | Snapshot GPU (`nvidia-smi`), RAM, CPU e processi recuperabili |
| `POST /v1/admin/optimize` / `/restore` | Attivazione e ripristino AI Focus Mode |

---

## AI Focus Mode (Ottimizzatore GPU/CPU/RAM)

```bash
# Stato live GPU/RAM/processi (rileva automaticamente il motore attivo o usa --engine)
python3 scripts/ai_focus.py status --engine basalt

# Anteprima dry-run
python3 scripts/ai_focus.py optimize --engine basalt --mode throttle

# Applica (throttle | suspend | terminate) e ripristina
python3 scripts/ai_focus.py optimize --engine basalt --apply --mode throttle
python3 scripts/ai_focus.py restore
```

---

## Profili disponibili

- `config.yaml` / `profiles/config.local.yaml`: 100% locale su HP Omen Max AI (Laya CPU + `OpenUncensored Qwen4-35B-A3B` su `llama-server`).
- `profiles/config.nvidia_hybrid.yaml`: **Orchestratore Ibrido NVIDIA Build Free** (Laya CPU → Nemotron / Kimi gratis su `integrate.api.nvidia.com/v1` → pacchetto staged su misura per `OpenUncensored Qwen4-35B-A3B` → conferma `"procedi"` → esecuzione locale + audit bug).
- `profiles/config.hybrid.yaml`: ibrido classico proxy OpenRouter (`is_local: false`, zero swap VRAM).

## Orchestratore Ibrido (NVIDIA Build Free + Modello Locale Uncensored)

Per scaricare ricerca e progettazione su **Nemotron** e **Kimi** (NVIDIA Build Free) e usare **Antigravity** solo come cabina di regia + controllo bug (consumo minimo di token):

```bash
# 1. Imposta in .env: SYSROUTER_ADMIN_TOKEN e NVIDIA_API_KEY (nvapi-...)
export SYSROUTER_CONFIG=profiles/config.nvidia_hybrid.yaml
./scripts/start.sh

# 2. Delega ricerca cloud e prepara il pacchetto formattato per OpenUncensored Qwen4-35B-A3B
python3 scripts/orchestrate.py plan "Analizza e progetta..." --brain auto

# 3. Leggi il riepilogo (o --full per il payload compilato), eventualmente modifica, poi procedi:
python3 scripts/orchestrate.py show <job_id> --full
python3 scripts/orchestrate.py proceed <job_id>
python3 scripts/orchestrate.py audit <job_id>
```

- **Server MCP locale per Antigravity** (zero dipendenze extra): `python3 scripts/mcp_server.py` (espone `s1_plan`, `s1_show_job`, `s1_edit_job`, `s1_proceed`, `s1_audit_job`, `s1_list_jobs`).
- **Skill Antigravity pronta**: `docs/antigravity-skill/sistema-one-cockpit/SKILL.md`.

## Test e Qualità

```bash
# Suite completa (unit, contratti YAML/backend, sicurezza, E2E lifecycle/faults)
pytest -v

# Gate anti-dead-code
ruff check --select F401,F841,ERA001,ARG app/ scripts/

# Test contratto live contro il router acceso (:4000)
python3 scripts/test_backend_contract.py --url http://127.0.0.1:4000
```

Per l'architettura interna dettagliata e le invarianti di sviluppo consulta [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`AGENTS.md`](AGENTS.md) e [`backends/README.md`](backends/README.md).
