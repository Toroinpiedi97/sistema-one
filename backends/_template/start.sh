#!/usr/bin/env bash
set -euo pipefail

# Launcher isolato POSIX per __DISPLAY_NAME__ (__ENGINE_NAME__)
# Variabili ricevute dal dispatcher Sistema One:
#   BACKEND_HOST         Host bind (default: 127.0.0.1)
#   BACKEND_PORT         Porta bind (default: 8081)
#   BACKEND_API_KEY_FILE Percorso file con API key effimera (se presente)
#   __ENV_PREFIX___BIN   Percorso binario __BINARY_NAME__
#   __ENV_PREFIX___MODEL Percorso file/cartella modello

BIN="${__ENV_PREFIX___BIN:-__BINARY_NAME__}"
HOST="${BACKEND_HOST:-127.0.0.1}"
PORT="${BACKEND_PORT:-8081}"
MODEL_PATH="${__ENV_PREFIX___MODEL:-}"

if ! command -v "$BIN" >/dev/null 2>&1 && [[ ! -x "$BIN" ]]; then
  echo "ERRORE [__ENGINE_NAME__]: binario non trovato ('$BIN'). Imposta __ENV_PREFIX___BIN o aggiungilo al PATH." >&2
  exit 1
fi

if [[ -z "$MODEL_PATH" ]]; then
  echo "ERRORE [__ENGINE_NAME__]: imposta __ENV_PREFIX___MODEL prima di avviare il backend." >&2
  exit 1
fi

ARGS=("--host" "$HOST" "--port" "$PORT" "--model" "$MODEL_PATH")
if [[ -n "${__ENV_PREFIX___EXTRA_ARGS:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    while IFS= read -r -d '' tok; do
      ARGS+=("$tok")
    done < <(python3 -c 'import os, shlex, sys; sys.stdout.write("\0".join(shlex.split(os.environ.get("__ENV_PREFIX___EXTRA_ARGS", ""))) + "\0")')
  else
    read -r -a EXTRA_ARR <<< "${__ENV_PREFIX___EXTRA_ARGS}"
    ARGS+=("${EXTRA_ARR[@]}")
  fi
fi

exec "$BIN" "${ARGS[@]}"
