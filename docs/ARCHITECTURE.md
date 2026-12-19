# Architettura di Sistema One

Questo documento descrive l'architettura corrente di **Sistema One** (Unified Qwen4 + Laya CPU + Selettore Dinamico di Motori in `backends/`).

---

## 1. Vista d'Insieme

```mermaid
flowchart LR
    IDE["Agente Coding (Cline / Roo / Aider / Continue)"]
    Proxy["Sistema One Router (:4000/v1)\napp/main.py + app/backends/proxy.py"]
    Decision["Decision Engine\nFase 1: Unified Rules\nFase 2/3: Laya CPU (0 MB VRAM)"]
    Registry["Backend Registry\nbackends/*/profile.yaml -> BackendSpec"]
    Engine["Motore Attivo (:8081/v1)\nBasalt | Strata | llama.cpp | Custom"]
    Telemetry["Telemetria A/B\nsysrouter_telemetry.db + LiveTelemetryRing"]
    Focus["AI Focus Mode\nscripts/ai_focus.py + ResourceOptimizer"]

    IDE -->|"OpenAI HTTP / SSE (sysrouter/auto)"| Proxy
    Proxy --> Decision
    Proxy --> Registry
    Proxy -->|"OpenAI HTTP (connect 5s / read 300s)\n+ DisconnectGuard 250ms"| Engine
    Proxy --> Telemetry
    Registry -.->|"binary_name + min_free_ram_gb"| Focus
```

Il principio cardine è **un solo core Python, molti motori isolati**:
- Il client dell'IDE non cambia mai URL né configurazione quando si passa da `llamacpp` a `basalt`, `strata` o a un backend custom.
- Un solo motore gira alla volta sulla porta locale `127.0.0.1:8081` (selezione all'avvio tramite `--engine <nome>`, senza hot-swap concorrente in VRAM).

---

## 2. Pipeline di una Richiesta (`/v1/chat/completions`)

1. **Classificazione & Sessione (`SessionStore`, `inspector.py`)**:
   - Identifica `session_key` (header `X-Session-Id` o fingerprint deterministico dei primi turni).
   - Distingue turni umani (`HUMAN_USER`), output di tool inviati come `user` (`TOOL_OUTPUT`) e richieste utilità dell'IDE (`SIDECAR_UTILITY` come generazione titoli/riassunti).
   - Aggiorna l'esito retroattivo del turno precedente (`next_turn_repeated_error`) su SQLite.
2. **Routing & Thinking Budget (`app/router/`)**:
   - In modalità `unified` (default): `unified_rules` (Fase 1) o **Laya su CPU** (Fase 2 shadow / Fase 3 attiva) seleziona la classe di complessità (`trivial`, `standard`, `worker_think`, `deep`) rispettando eventuali tag espliciti `@trivial`, `@std`, `@deep` e l'override live `auto|on|off`.
   - In modalità `dual_tier` (opzionale): applica politica a 3 zone anti-swap VRAM (`worker_fast`, `worker_think`, `consult` / `architect_moe`).
3. **Preparazione Payload (`app/backends/spec.py`)**:
   - `sanitize_history_thinking()`: se abilitato nel `BackendSpec`, ripulisce `<think>...</think>` e `reasoning_content` **solo** dai turni `assistant` precedenti all'ultimo messaggio umano `user`, preservando loop multi-tool attivi e senza mutare i dati in-place.
   - `apply_backend_reasoning()`: applica il mapping dichiarativo del profilo attivo (`reasoning_budget_tokens`, `thinking_budget_tokens`, `reasoning_effort`, `chat_template_kwargs`, `ollama_think` o `none`). Su turni `SIDECAR_BYPASS`, rimuove prima tutte le chiavi di ragionamento in conflitto e applica esclusivamente `reasoning.sidecar` + `sidecar_extra_params`.
   - `strip_unsupported_params()`: elimina le chiavi elencate in `strip_extra_params` (es. `cache_prompt`, `slot_id`, `n_predict` su Basalt/Strata) per prevenire HTTP 400.
   - `resolve_effective_reasoning()`: calcola una sola volta per richiesta un `EffectiveReasoning` immutabile secondo l'ordine totale `SIDECAR ≻ MANUAL_DIRECTIVE (@deep/@fast) ≻ LIVE_FORCE_OFF/ON ≻ ROUTER_POLICY`. È l'unica fonte di verità per payload wire, strip `<think>`, header `X-SysRouter-*`, `LiveTelemetryRing` e telemetria SQLite (budget reale del motore, non default `llama.cpp`). `apply_effective_reasoning()` è idempotente.
4. **Inoltro, Streaming & Cancel Guard (`app/backends/proxy.py`, `disconnect_guard.py`, `sse_normalizer.py`)**:
   - Acquisisce `KeepAwake`, `ResidencyManager` e traccia l'inizio su `LiveTelemetryRing` e `TelemetryDB`.
   - Usa `httpx.Timeout(connect=spec.connect_timeout_s, read=spec.read_timeout_s)` e `send_with_disconnect_guard()` che interroga `request.is_disconnected()` ogni `250 ms` durante il prefill e chiude la risposta upstream anche se completamento e cancellazione coincidono. Il retry `#33743` non parte se il client si è già disconnesso.
   - Durante lo streaming SSE `iter_bytes_with_disconnect_guard()` usa una coda limitata (backpressure TCP preservata), un unico task produttore che possiede l'iteratore fino ad `aclose()` e un unico task watcher di `is_disconnected()`: la disconnessione viene rilevata anche con upstream in stallo. `ThinkSSEFilter` (automa di Mealy context-aware, immune a `` `</think>` `` citato dentro il ragionamento) normalizza UTF-8 incrementalmente e `StreamMetricsAccumulator` accumula le metriche.
5. **Chiusura & Telemetria A/B (`TelemetryDB`, `LiveTelemetryRing`)**:
   - Estrae `prompt_n`, `cache_n`, `decode_tps` sia dai `timings` di `llama.cpp` sia dal blocco standard OpenAI `usage.prompt_tokens_details.cached_tokens`.
   - Registra `engine`, `model`, `finish_reason`, `empty_content_on_length`, `truncated_tool_call` ed emette warning dedicati in caso di troncamento o TPS sotto soglia per 2 turni consecutivi (`diagnose_low_tps`).

---

## 3. Contratto `BackendSpec` (`backends/<nome>/profile.yaml`)

Ogni cartella in `backends/` (escluse quelle con prefisso `_` o `.`, come `_template`) deve contenere:
- `profile.yaml`: validato da Pydantic `BackendSpec` (immutabile); il campo `name` deve coincidere esattamente con il nome della cartella; se `is_local: true`, `base_url` deve puntare a loopback.
- `start.sh`: lanciatore POSIX isolato (Linux/macOS).
- `start.ps1`: lanciatore PowerShell isolato (Windows 11).

### Modalità di avvio (`launch_mode`)
- `preset_gguf` (usato da `backends/llamacpp`): `scripts/engine.py` costruisce la riga di comando completa dal preset GGUF (`profiles/models/*.yaml`), gestendo varianti, multi-shard, guardrail `#33673` e `--fit`. `scripts/start.sh` usa comunque `backends/llamacpp/start.sh`.
- `script` (usato da `basalt`, `strata` e nuovi motori): sia `scripts/engine.py` sia `scripts/start.sh` eseguono direttamente `start.sh` (Linux/macOS) o `start.ps1` (Windows), passando eventuali credenziali via file `0600` (`BACKEND_API_KEY_FILE`).

---

## 4. Mitigazione delle 5 Criticità Reali

| Criticità | Causa tipica | Difesa implementata |
|---|---|---|
| **1. Invalidazione silenziosa Prefix Cache** | Cambio `reasoning_effort` mid-session, riordino tool o `<think>` sporchi nello storico | `fixed_effort: "high"` + `reasoning_budget_tokens` variabile; `sanitize_history_thinking()` deterministico pre-ultimo turno umano; tool fissi su Qwen4 |
| **2. SSE spezzato e `<think>` leakage** | Tag `<thi`+`nk>` o UTF-8 divisi tra chunk TCP; `finish_reason=length` con `content=""` | `ThinkSSEFilter` con `codecs.getincrementaldecoder("utf-8")` e state-machine O(1); flag telemetrici `empty_content_on_length` / `truncated_tool_call`; `scripts/test_backend_contract.py` |
| **3. Timeout sbagliati e GPU zombie** | Prefill 32K lento causa timeout+retry; "Stop" sull'IDE non chiude l'upstream | `connect=5s` / `read=300s`; `_send_with_disconnect_guard()` a 250ms durante prefill + check `is_disconnected()` per chunk SSE -> chiusura immediata stream e `outcome_status=client_cancelled` |
| **4. Processi orfani e collisioni VRAM** | Crash del supervisore o demone background (`strata launch`) non ucciso dal Job Object | PID file + `setsid` + `trap cleanup INT TERM EXIT`; `WindowsJobController` + campo esplicito `stop_command` eseguito da `engine.py` e `start.sh`; preflight porte `:8081`/`:4000` |
| **5. Soglia RAM 16 GB (degrado silenzioso 3x)** | RAM libera < 16 GB fa scivolare expert arena MoE su disco | Preflight RAM (`min_free_ram_gb: 16.0`) e VRAM (`min_free_vram_gb: 8.5`, `--strict-preflight` opzionale); `--ple-io direct` su Basalt; protezione dinamica `ai_focus.py` |

---

## 5. Telemetria A/B & Control Center

- **SQLite WAL (`sysrouter_telemetry.db`):** migrazioni automatiche idempotenti aggiungono `engine`, `model`, `finish_reason`, `empty_content_on_length`, `truncated_tool_call` senza perdere i dati storici. `GET /v1/admin/calibration` espone `summary_by_engine` con medie per motore/modello.
- **Control Center (`scripts/control.py` + `app/system/control_recipes.py`):**
  - WebUI offline-first su `127.0.0.1:4040` con selettore motore (`POST /api/engine`, bloccato con `409` se un motore è attivo), ricette guidate parametrizzate con `--engine`, context-window meter (`70%` giallo / `85%` rosso) e switch Thinking a caldo.
  - Protetto da token CSRF (`X-Omen-Token`), controllo `Origin` e `Host` loopback.
