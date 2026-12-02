# Sistema One — SysRouter v2

**SysRouter v2** è un proxy/router di inferenza LLM locale OpenAI-compatibile progettato per agenti di coding (Cline, Roo Code, Continue, Aider) su hardware con VRAM limitata (es. GPU da 12 GB + CPU moderna).

## Caratteristiche principali

- **Sessioni sticky con isteresi**: evita il ping-pong di VRAM tra `worker_fast` e `architect_moe` richiedendo `clean_turns_to_demote` turni puliti consecutivi prima di scendere di tier.
- **Gestione bidirezionale della VRAM (`ResidencyManager`)**: lock `asyncio.Condition` tier-aware, preflight `num_ctx` via `/api/create` su Ollama e hook configurabili (HTTP o comando) per rilasciare il backend architect.
- **Modalità Consulto (`ArchitectConsultant`)**: sul trip del circuit-breaker invia al MoE un brief compatto (3–4k token) invece dell'intera conversazione, iniettando la diagnosi solo nell'ultimo turno per preservare la prefix cache.
- **System 1 a 1 token con logprobs (`System1Classifier`)**: classificatore binario `A`/`B` residente su CPU (`num_gpu: 0`) che calcola $P(B)$ direttamente dai logprobs in pochi millisecondi.
- **Pruner monotono a epoche (`MonotonicContextPruner`)**: pota solo output di tool obsoleti a scatti discreti (`epoch_stride`), preservando `read_file` e la prefix cache.
- **Telemetria SQLite WAL + Shadow Mode (`TelemetryDB`)**: etichettatura retroattiva al turno $t+1$ per calibrare `architect_prob_threshold` sui dati reali.

## Setup rapido

### 1. Variabili ambiente Ollama (12 GB VRAM)

```bash
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
export OLLAMA_CONTEXT_LENGTH=32768
```

### 2. Installazione e avvio

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
uvicorn app.main:app --host 127.0.0.1 --port 4000
```

### 3. Calibrazione in 2 giorni (Shadow Mode)

1. Imposta `shadow_mode: true` in `config.yaml` e usa normalmente il tuo agente di coding puntando a `http://127.0.0.1:4000/v1` con modello `sysrouter/auto`.
2. Dopo 50–100 turni interroga `GET http://127.0.0.1:4000/v1/admin/calibration` (o apri `sysrouter_telemetry.db`) e controlla i valori di `p_architect` sui turni con `next_turn_repeated_error = 1`.
3. Regola `architect_prob_threshold` in `config.yaml`, imposta `shadow_mode: false` e richiama `POST http://127.0.0.1:4000/v1/admin/reload`.
