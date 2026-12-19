# Sistema One — Laya Multi-Decision Local Inference Engine

**Sistema One** è un motore di routing e proxy locale OpenAI-compatibile progettato per agenti di coding (Cline, Roo Code, Continue, Aider, OpenCode) su **HP Omen Max AI** (RTX 5070 Ti **12 GB VRAM**, **32 GB RAM**, **AMD Ryzen AI 9**), **100% locale / open-source** (con profilo ibrido cloud opzionale).

## Architettura Multi-Decisione (4 Teste Laya su CPU)

Invece di sprecare VRAM o token su un LLM autoregressivo per fare routing, **System 1** gira su **Laya puro su CPU** (`convaiinnovations/laya` multilingua, ~1 GB RAM, **0 MB VRAM**) valutando **4 decisioni tipizzate in un solo passaggio**:

1. **Routing & Policy a 3 Zone Anti-Swap VRAM**:
   - **Zona 1** ($P < 0.50$): `worker_fast` diretto (`thinking=OFF`), **0 swap VRAM**.
   - **Zona 2** ($0.50 \le P < 0.75$ o astensione Laya): resta su `worker_fast` (**0 swap VRAM!**) abilitando **thinking breve** (`worker_think`, cap `3072` tok).
   - **Zona 3** ($P \ge 0.75$): esegue prima un **Consulto MoE compatto** (brief `3.6k` tok → diagnosi `450` tok iniettata sull'ultimo turno, preservando la prefix cache), passando a Full `architect_moe` sticky (isteresi 3 turni puliti) solo se serve o su `@architect`.
2. **Taglio Cache-Safe degli schemi Tool (`CacheSafeToolTrimmer`)**:
   - Su Q&A / turni brevi rimuove del tutto gli schemi JSON dei tool (`NONE`), risparmiando **3.000–8.000 token in input**.
   - Su sessioni di coding filtra ai soli **Core Tools** (`read_file`, `replace_in_file`, `write_to_file`, `execute_command`, `search_files`, ecc.) bloccando il profilo per sessione così da **non invalidare mai la prefix cache**.
3. **Pruning Monotono a Epoche (`MonotonicContextPruner`)**:
   - Adatta l'aggressività (`minimal` / `epoch_standard` / `aggressive`) a scatti discreti (`epoch_stride: 4`), **non potando mai `read_file`**.
4. **Cap Adattivo di Output & Thinking Budget**:
   - `trivial`: `thinking=OFF`, cap `768` tok.
   - `standard`: `thinking=OFF`, cap `2048` tok.
   - `worker_think`: `thinking=ON`, cap `3072` tok.
   - `deep` (`architect_moe`): `thinking=ON`, cap `6144` tok (`consult`: fisso `450` tok).

## Avvio rapido (HP Omen Max AI — 100% Locale)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,laya]"

# 1. Bootstrap iniziale di Laya su CPU (~30s su Ryzen AI 9) con i seed IT/EN Python/TS/Web
python3 scripts/train_laya.py

# 2. Avvia Sistema One (imposta automaticamente Flash Attention + KV Cache q8_0 + 32K ctx)
./scripts/start.sh
```

Punta il tuo agente di coding a `http://127.0.0.1:4000/v1` con modello `sysrouter/auto`.

## Apprendimento continuo dai tuoi log reali

Sistema One salva su `sysrouter_telemetry.db` gli esiti retroattivi al turno $t+1$ (`next_turn_repeated_error`) e i token risparmiati (`token_savings` su `GET /v1/admin/calibration`).
Ogni ~100 turni etichettati (`retrain_recommended: true`), ri-addestra Laya su CPU in ~30 secondi e ricaricalo a caldo senza riavviare:

```bash
python3 scripts/train_laya.py --reload-url http://127.0.0.1:4000/v1/admin/reload
```

## AI Focus Mode (Ottimizzatore GPU/CPU/RAM)

Sistema One integra un ottimizzatore cross-platform (Windows 11 + Linux) con **hard-guard di sicurezza** (non tocca mai OS, IDE, terminali o motori LLM) per liberare VRAM/RAM dalle app in background (Discord, Steam, OBS, Wallpaper Engine, browser in background, Omen Hub, ecc.) ed elevare la priorità di `ollama`, `colibri`, `llama-server` e `uvicorn`:

```bash
# 1. Monitor live di VRAM (nvidia-smi), RAM, CPU e processi pesanti
python3 scripts/ai_focus.py status

# 2. Anteprima sicura (dry-run, nessuna modifica applicata)
python3 scripts/ai_focus.py optimize --mode throttle

# 3. Applica davvero:
#    - throttle  -> abbassa priorità CPU/IO (zero perdita stato)
#    - suspend   -> mette in pausa (100% reversibile con restore)
#    - terminate -> chiude SOLO le app in `closable_apps` (i browser restano solo throttled)
python3 scripts/ai_focus.py optimize --apply --mode throttle

# 4. Ripristina tutto (eseguito anche automaticamente allo spegnimento del server)
python3 scripts/ai_focus.py restore
```

Endpoint API equivalenti sul router:
- `GET /v1/admin/resources`
- `POST /v1/admin/optimize?dry_run=false&mode=throttle`
- `POST /v1/admin/optimize/restore`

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

## Test

```bash
pytest -v
```
