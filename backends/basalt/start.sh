#!/usr/bin/env bash
set -euo pipefail

# Launcher isolato per Basalt (https://github.com/jesdga95/basalt)
# Variabili principali:
#   BASALT_BIN          Percorso binario basalt (default: basalt in PATH)
#   BASALT_CONFIG       File JSON di config Basalt (alternativo a BASALT_MODEL)
#   BASALT_MODEL        Percorso file .basalt (es. models/Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt)
#   BASALT_KV           int8 (default conservativo) oppure nvfp4 (piu spazio per hot expert cache a 32K)
#   BASALT_PLE_IO       direct (default: n-gram table su SSD, salva ~10.7 GiB RAM) oppure ram
#   BASALT_MAX_CONTEXT  Contesto massimo (default: 32768)
#   BASALT_VISION       off (default su 12 GB) oppure dynamic
#   BASALT_ALIAS        Alias modello esposto via API (default: qwen4-35b-a3b)
#   BASALT_EXTRA_ARGS   Eventuali flag extra CLI

BIN="${BASALT_BIN:-basalt}"
HOST="${BACKEND_HOST:-127.0.0.1}"
PORT="${BACKEND_PORT:-8081}"
KV_FMT="${BASALT_KV:-int8}"
PLE_IO="${BASALT_PLE_IO:-direct}"
MAX_CTX="${BASALT_MAX_CONTEXT:-32768}"
VISION_MODE="${BASALT_VISION:-off}"
ALIAS_NAME="${BASALT_ALIAS:-qwen4-35b-a3b}"

if ! command -v "$BIN" >/dev/null 2>&1 && [[ ! -x "$BIN" ]]; then
  echo "ERRORE [basalt]: binario non trovato ('$BIN'). Imposta BASALT_BIN o aggiungi basalt al PATH." >&2
  exit 1
fi

ARGS=("serve" "--host" "$HOST" "--port" "$PORT")

if [[ -n "${BASALT_CONFIG:-}" ]]; then
  if [[ ! -f "$BASALT_CONFIG" ]]; then
    echo "ERRORE [basalt]: file BASALT_CONFIG non trovato: $BASALT_CONFIG" >&2
    exit 1
  fi
  ARGS+=("--config" "$BASALT_CONFIG")
else
  MODEL_PATH="${BASALT_MODEL:-}"
  if [[ -z "$MODEL_PATH" ]]; then
    echo "ERRORE [basalt]: imposta BASALT_MODEL=/percorso/modello.basalt oppure BASALT_CONFIG=/percorso/basalt_config.json" >&2
    exit 1
  fi
  if [[ ! -f "$MODEL_PATH" ]]; then
    echo "ERRORE [basalt]: file modello non trovato: $MODEL_PATH" >&2
    exit 1
  fi
  ARGS+=(
    "$MODEL_PATH"
    "--alias" "$ALIAS_NAME"
    "--kv" "$KV_FMT"
    "--max-context" "$MAX_CTX"
    "--ple-io" "$PLE_IO"
    "--vision" "$VISION_MODE"
  )
fi

# Usa --api-key-file per non esporre mai il segreto nella riga di comando del processo
if [[ -n "${BACKEND_API_KEY_FILE:-}" && -f "${BACKEND_API_KEY_FILE}" ]]; then
  ARGS+=("--api-key-file" "$BACKEND_API_KEY_FILE")
fi

if [[ -n "${BASALT_EXTRA_ARGS:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    while IFS= read -r -d '' tok; do
      ARGS+=("$tok")
    done < <(python3 -c 'import os, shlex, sys; sys.stdout.write("\0".join(shlex.split(os.environ.get("BASALT_EXTRA_ARGS", ""))) + "\0")')
  else
    read -r -a EXTRA_ARR <<< "${BASALT_EXTRA_ARGS}"
    ARGS+=("${EXTRA_ARR[@]}")
  fi
fi

exec "$BIN" "${ARGS[@]}"
