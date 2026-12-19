#!/usr/bin/env bash
set -euo pipefail

# Launcher isolato per Strata (https://github.com/Niko1221/Strata)
# Modalita A (foreground nativo da checkout sorgente):
#   STRATA_SERVER_PY=/path/to/Strata/terminal/serve/server.py
#   STRATA_CONFIG=/path/to/strata-qwen4.json
# Modalita B (CLI installata `strata launch --no-tui --yes`):
#   STRATA_PRESET="nome-preset" oppure STRATA_MODEL=/path/to/model_or_dir
#   STRATA_CONTEXT=32k  STRATA_KV=int8  STRATA_VISION=off  STRATA_PARALLEL=1

HOST="${BACKEND_HOST:-127.0.0.1}"
PORT="${BACKEND_PORT:-8081}"

if [[ -n "${STRATA_SERVER_PY:-}" ]]; then
  PY_BIN="${STRATA_PYTHON:-python3}"
  if [[ ! -f "$STRATA_SERVER_PY" ]]; then
    echo "ERRORE [strata]: STRATA_SERVER_PY non trovato: $STRATA_SERVER_PY" >&2
    exit 1
  fi
  if [[ -z "${STRATA_CONFIG:-}" || ! -f "$STRATA_CONFIG" ]]; then
    echo "ERRORE [strata]: in modalita sorgente imposta STRATA_CONFIG=/percorso/strata-model.json" >&2
    exit 1
  fi
  ARGS=("$STRATA_SERVER_PY" "--engine" "strata" "--config" "$STRATA_CONFIG" "--host" "$HOST" "--port" "$PORT")
  if [[ -n "${LLAMA_API_KEY:-}" ]]; then
    export STRATA_API_KEY="${LLAMA_API_KEY}"
  else
    ARGS+=("--no-api-key")
  fi
  exec "$PY_BIN" "${ARGS[@]}"
fi

BIN="${STRATA_BIN:-strata}"
if ! command -v "$BIN" >/dev/null 2>&1 && [[ ! -x "$BIN" ]]; then
  echo "ERRORE [strata]: binario non trovato ('$BIN'). Installa Strata CLI oppure imposta STRATA_BIN / STRATA_SERVER_PY." >&2
  exit 1
fi

ARGS=("launch" "--access" "local" "--port" "$PORT" "--no-tui" "--yes")
if [[ -n "${STRATA_PRESET:-}" ]]; then
  ARGS+=("--preset" "$STRATA_PRESET")
elif [[ -n "${STRATA_MODEL:-}" ]]; then
  if [[ ! -e "$STRATA_MODEL" ]]; then
    echo "ERRORE [strata]: STRATA_MODEL non trovato: $STRATA_MODEL" >&2
    exit 1
  fi
  ARGS+=(
    "--model-path" "$STRATA_MODEL"
    "--context" "${STRATA_CONTEXT:-32k}"
    "--kv" "${STRATA_KV:-int8}"
    "--vision" "${STRATA_VISION:-off}"
    "--parallel" "${STRATA_PARALLEL:-1}"
  )
else
  echo "ERRORE [strata]: imposta STRATA_MODEL=/percorso/modello, STRATA_PRESET=<nome>, oppure STRATA_SERVER_PY+STRATA_CONFIG." >&2
  exit 1
fi

if [[ -n "${LLAMA_API_KEY:-}" ]]; then
  export STRATA_API_KEY="${LLAMA_API_KEY}"
  ARGS+=("--api-key-env" "STRATA_API_KEY")
else
  ARGS+=("--no-api-key")
fi

if [[ -n "${STRATA_EXTRA_ARGS:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    while IFS= read -r -d '' tok; do
      ARGS+=("$tok")
    done < <(python3 -c 'import os, shlex, sys; sys.stdout.write("\0".join(shlex.split(os.environ.get("STRATA_EXTRA_ARGS", ""))) + "\0")')
  else
    read -r -a EXTRA_ARR <<< "${STRATA_EXTRA_ARGS}"
    ARGS+=("${EXTRA_ARR[@]}")
  fi
fi

cleanup() {
  "$BIN" launch --stop >/dev/null 2>&1 || true
}
trap cleanup INT TERM EXIT

"$BIN" "${ARGS[@]}"

# Mantiene il wrapper in foreground finche Strata risponde su /health
HEALTH_URL="http://${HOST}:${PORT}/health"
while true; do
  sleep 2
  if ! curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "[strata] Healthcheck non raggiungibile su $HEALTH_URL, uscita wrapper." >&2
    exit 1
  fi
done
