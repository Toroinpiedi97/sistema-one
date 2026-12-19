# Backends di Sistema One (`backends/`)

Ogni sottocartella di `backends/` (tranne quelle che iniziano con `_` o `.`, come `_template/`) definisce un motore di inferenza isolato scoperto automaticamente da Sistema One.

## Motori Inclusi

| Cartella | Motore | Formato modello | Reasoning di default | Shutdown esplicito |
|---|---|---|---|---|
| `backends/llamacpp/` | **llama.cpp** (`llama-server`, default) | `.gguf` (preset + varianti) | `thinking_budget_tokens` (0=OFF, -1=illimitato) | Processo diretto / Job Object |
| `backends/basalt/` | **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt)) | `.basalt` | `reasoning_budget_tokens` + `fixed_effort: "high"` (64/1024/2048/0) | Processo diretto / Job Object |
| `backends/strata/` | **Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata)) | `.strata` / `.gguf` | `reasoning_budget_tokens` + `fixed_effort: "high"` (64/1024/2048/0) | `stop_command: ["strata", "launch", "--stop"]` |

---

## Variabili Ambiente per Motore

### Basalt (`backends/basalt/`)
- `BASALT_BIN`: percorso binario `basalt` (default: `basalt` nel `PATH`)
- `BASALT_MODEL`: percorso al file/directory `.basalt` (obbligatorio se non usi `BASALT_EXTRA_ARGS`)
- `BASALT_KV`: quantizzazione KV cache (`int8` default per accuratezza; imposta `nvfp4` su 12 GB VRAM con 32K contesto se serve più spazio per hot expert cache)
- `BASALT_PLE_IO`: modalità I/O embeddings (`direct` default per non saturare la RAM)
- `BASALT_CTX`: contesto massimo (default `32768`)
- `BASALT_ALIAS`: alias esposto su `/v1/models` (default `qwen4-35b-a3b`)
- `BASALT_EXTRA_ARGS`: flag aggiuntivi opzionali

### Strata (`backends/strata/`)
- `STRATA_BIN`: percorso binario `strata` (default: `strata` nel `PATH`)
- `STRATA_MODEL`: percorso modello `.strata` o `.gguf`
- `STRATA_PRESET`: preset hardware/modello Strata opzionale (es. `qwen4-35b-a3b`)
- `STRATA_CONFIG`: percorso file configurazione Strata opzionale
- `STRATA_SERVER_PY`: fallback opzionale a `terminal/serve/server.py` se usi Strata da sorgenti Python invece del binario `strata`
- `STRATA_ALIAS`: alias modello (default `qwen4-35b-a3b`)
- `STRATA_EXTRA_ARGS`: flag aggiuntivi opzionali

### llama.cpp (`backends/llamacpp/`)
- `LLAMA_SERVER_BIN`: percorso binario `llama-server`
- `LLAMA_MODEL_PATH`: percorso `.gguf` (usato da `backends/llamacpp/start.sh`; con `omen.sh up` il modello viene risolto dal preset `profiles/models/qwen4_35b_a3b.yaml`)
- `LLAMA_API_KEY`: API key locale (se assente, `engine.py` genera un segreto effimero)

---

## Schema `profile.yaml`

```yaml
name: mio_motore                   # Deve coincidere con il nome della cartella (^[a-z0-9][a-z0-9_-]{0,31}$)
display_name: "Mio Motore Locale"
description: "Descrizione breve"
launch_mode: script                # "script" (usa start.sh/start.ps1) oppure "preset_gguf"

binary_name: mio-binario           # Letto da preflight e ai_focus.py (hard-guard + boost priorità)
extra_process_names: []            # Eventuali processi figlio/helper da proteggere in ai_focus.py
binary_env_var: MIO_BIN            # Override percorso binario
fallback_runner_env_var: null      # Env var alternativa (es. script Python runner)
model_env_var: MIO_MODEL
config_env_var: MIO_CONFIG
api_key_env_var: LLAMA_API_KEY

base_url: http://127.0.0.1:8081/v1 # Deve essere loopback se is_local: true
health_url: http://127.0.0.1:8081/v1/models
fallback_health_url: http://127.0.0.1:8081/health
model_id: qwen4-35b-a3b
num_ctx: 32768

min_free_ram_gb: 16.0              # Warning pre-avvio (bloccante con --strict-preflight)
min_free_vram_gb: 8.5              # Soglia realistica per GPU 12 GB su Windows 11
startup_timeout_s: 180
connect_timeout_s: 5.0
read_timeout_s: 300.0

stop_command: []                   # Opzionale: es. ["strata", "launch", "--stop"]
stop_timeout_s: 15.0

reasoning:
  mode: reasoning_budget_tokens    # reasoning_budget_tokens | thinking_budget_tokens | reasoning_effort | chat_template_kwargs | ollama_think | none
  fixed_effort: "high"             # Mantiene invariato il system prefix (prefix-cache safe)
  levels:
    trivial: 64
    standard: 1024
    worker_think: 2048
    deep: 0                        # Attenzione: in Basalt/Strata 0 = illimitato; in llama.cpp -1 = illimitato
  unlimited_value: 0
  disabled_value: 64
  sidecar:
    reasoning_effort: "none"       # Sostituisce del tutto fixed_effort e budget sui turni sidecar

strip_extra_params:                # Chiavi rimosse dal payload prima dell'inoltro per evitare HTTP 400
  - cache_prompt
  - slot_id
  - n_predict

strip_history_think_blocks: true   # Ripulisce <think> solo dai turni assistant precedenti all'ultimo user
forward_session_header: true       # Propaga X-Session-Id
is_local: true
```

---

## Aggiungere un Nuovo Motore

```bash
# 1. Crea backends/<nome>/ copiando da backends/_template/
./scripts/omen.sh new-backend vllm

# 2. Modifica backends/vllm/profile.yaml, start.sh e start.ps1
# 3. Verifica che venga rilevato correttamente
./scripts/omen.sh engines

# 4. Avvia e testa il contratto 4-tier + SSE + tool_calls
./scripts/start.sh --engine vllm
./scripts/omen.sh contract --url http://127.0.0.1:4000
```
