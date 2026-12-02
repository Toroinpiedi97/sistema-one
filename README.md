# Sistema One — SysRouter v2

**Sistema One** è un motore di routing e proxy OpenAI-compatibile progettato per agenti di coding (Cline, Roo Code, Continue, Aider) su hardware con **VRAM limitata (es. GPU 12 GB)**, capace di funzionare sia **100% locale/open-source** sia in **modalità ibrida** (worker locale + architect cloud a basso costo).

## Architettura dei 3 Tier

1. **System 1 (Router ultraveloce, 0 MB VRAM)**:
   - Default: LLM `0.8B–1.7B` su CPU (`num_gpu: 0`) a **1 solo token (`A`/`B`) con logprobs** (`qwen3.5:0.8b` o `qwen3:1.7b`).
   - Pluggable: supporto nativo per **Laya** (`engine: "laya"`, non-autoregressivo, addestrabile sui log reali di `sysrouter_telemetry.db`).
2. **`worker_fast` (80–90% dei turni, 12 GB VRAM)**:
   - Ollama con preflight automatico `num_ctx: 32768` tramite alias dedicato (`sysrouter-worker:latest`).
   - Modelli consigliati: **`gemma4:12b`** (Q4 ~8 GB, multimodale), **`ornith-1.5:9b`** (~5.6 GB, agentic coding) o **`mimo-v2.6:9b-q5_k_m`**.
3. **`architect_moe` (Escalation & Modalità Consulto)**:
   - **Profilo Locale (`profiles/config.local.yaml`)**: `Qwen3.8-Flash-Next` via Colibri/llama.cpp con **eviction bidirezionale della VRAM** (`ResidencyManager`).
   - **Profilo Ibrido (`profiles/config.hybrid.yaml`)**: API OpenAI-compatibile (es. OpenRouter → `Claude Sonnet 5.5` / `GPT-6.2 Sol` / `DeepSeek V4-Pro`). Con `is_local: false`, **il worker resta sempre caldo in VRAM** mentre il consulto gira in cloud (~1 centesimo a consulto).

## Funzionalità chiave

- **Sessioni sticky con isteresi**: evita il ping-pong di VRAM richiedendo `clean_turns_to_demote` turni puliti consecutivi prima di scendere di tier.
- **Modalità Consulto (`ArchitectConsultant`)**: sul trip del circuit-breaker invia al MoE un brief compatto (3.6k token) invece di tutta la conversazione, iniettando la diagnosi solo nell'ultimo messaggio per preservare la prefix cache.
- **Pruner monotono a epoche (`MonotonicContextPruner`)**: pota vecchi output tool a scatti discreti (`epoch_stride: 4`), congelando i risultati in cache e **non toccando mai `read_file`**.
- **Telemetria SQLite WAL + Shadow Mode + Export Laya**: etichettatura retroattiva al turno $t+1$ (`next_turn_repeated_error`) con script di calibrazione automatico.

## Avvio rapido

### 1. Installazione

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### 2. Scegli il profilo e avvia

**Modalità 100% Locale:**
```bash
chmod +x scripts/start.sh
./scripts/start.sh --profile local
```

**Modalità Ibrida (Worker locale + Architect cloud):**
```bash
cp .env.example .env
# Inserisci la tua API key in .env
./scripts/start.sh --profile hybrid
```

Punta il tuo agente di coding (Cline, Roo Code, Continue, Aider) a:
- **Base URL**: `http://127.0.0.1:4000/v1`
- **Model**: `sysrouter/auto` (oppure `sysrouter/fast` / `sysrouter/architect` per forzare manualmente)

### 3. Endpoint di controllo

- `GET /health` — stato backend Ollama, tier residente in VRAM, motore System 1 e sessioni attive.
- `GET /v1/admin/calibration` — metriche aggregate, fasce `p_architect_buckets` e ultime 15 decisioni.
- `GET /v1/admin/export-training` — esporta esempi etichettati retroattivamente per Laya.
- `POST /v1/admin/reload` — ricarica a caldo la configurazione (evicting il vecchio System 1 se cambiato).

### 4. Calibrazione sui dati reali (Shadow Mode)

1. Imposta `shadow_mode: true` (e `store_probe_for_training: true` se vorrai allenare Laya) nel tuo profilo.
2. Usa normalmente l'agente per 50–100 turni.
3. Esegui lo script di calibrazione:
   ```bash
   python3 scripts/calibrate.py --db sysrouter_telemetry.db --export-laya data/laya_train.jsonl
   ```
4. Aggiorna `architect_prob_threshold`, rimetti `shadow_mode: false` e richiama `POST http://127.0.0.1:4000/v1/admin/reload`.

## Test

```bash
pytest -v
```
