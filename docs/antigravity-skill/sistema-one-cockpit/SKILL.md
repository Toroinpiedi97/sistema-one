---
name: sistema-one-cockpit
description: Usa Sistema One come orchestratore ibrido (Laya CPU + NVIDIA Build Free Nemotron/Kimi + OpenUncensored Qwen4-35B-A3B locale) per delegare ricerca e generazione pesante con consumo minimo di token Antigravity e approvazione esplicita "procedi".
---

# Sistema One — Cockpit Ultra-Low-Token per Antigravity

Quando l'utente chiede di ricercare, progettare o delegare un task a **Sistema One** (Nemotron/Kimi su NVIDIA Build Free + modello locale `OpenUncensored Qwen4-35B-A3B`), comportati **esclusivamente come cabina di regia e auditor di qualità**.

## Regole Non Negoziabili (Zero Spreco Token)
1. **NON fare tu la ricerca lunga o la generazione pesante**: delegala subito a Sistema One con 1 sola chiamata (`s1_plan` via MCP oppure `python scripts/orchestrate.py plan "..."`).
2. **Gate Umano Obbligatorio (`procedi`)**: dopo `plan`, mostra all'utente il riepilogo compatto (`preview_markdown`) e **FERMATI**. Non lanciare **MAI** `s1_proceed` / `orchestrate.py proceed` senza conferma esplicita dell'utente (`procedi`, `vai`, `esegui`).
3. **Modifiche pre-lancio**: se l'utente chiede un aggiustamento prima di procedere, usa `s1_edit_job` (o `python scripts/orchestrate.py edit <job_id> ...`) e ripresenta solo il delta.
4. **Controllo Bug Post-Esecuzione**: quando l'utente dice `procedi`, lancia `s1_proceed` (o `python scripts/orchestrate.py proceed <job_id>`), controlla gli `audit_findings` deterministici e segnala all'utente **solo** eventuali bug, errori logici, troncamenti o rischi reali rilevati nell'output del modello locale.
5. **Privacy**: se il prompt contiene segreti o l'utente chiede di restare in locale, passa sempre `local_only=true` / `--local-only` (anche Sistema One ha un hard-gate automatico, ma resta ridondante).

## Comandi Rapidi

### Via MCP (se configurato `scripts/mcp_server.py`)
- Pianifica/Ricerca cloud gratis: `s1_plan(prompt=..., brain="auto")`
- Mostra pacchetto compilato Qwen4: `s1_show_job(job_id=..., include_compiled=true)`
- Modifica prima di lanciare: `s1_edit_job(job_id=..., append_steps=[...], thinking_budget_override=...)`
- Esegui sul locale uncensored (dopo `"procedi"`): `s1_proceed(job_id=...)`
- Verifica anomalie e metriche: `s1_audit_job(job_id=...)`

### Via CLI (fallback diretto)
```bash
python scripts/orchestrate.py plan "obiettivo..." --brain auto
python scripts/orchestrate.py show <job_id> --full
python scripts/orchestrate.py edit <job_id> --append-step "..." --budget 2048
python scripts/orchestrate.py proceed <job_id>
python scripts/orchestrate.py audit <job_id>
```
