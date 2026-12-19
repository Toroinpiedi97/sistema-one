#!/usr/bin/env bash
set -euo pipefail

# Dispatcher unificato per Sistema One
# Uso:
#   ./scripts/start.sh --engine basalt|strata|llamacpp|<custom>
#   ./scripts/start.sh --list-engines
#   ./scripts/start.sh --profile local|hybrid|omen_qwen4
#   ./scripts/start.sh --engine basalt --no-backend    # collega solo il router a un backend gia avviato

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x "${REPO_ROOT}/.venv/bin/python3" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
else
  echo "ERRORE: python3 non trovato." >&2
  exit 1
fi

ENGINE=""
PROFILE=""
LIST_ENGINES=0
STRICT_PREFLIGHT=0
NO_BACKEND=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --engine)
      ENGINE="${2:-}"
      shift 2
      ;;
    --profile)
      PROFILE="${2:-}"
      shift 2
      ;;
    --list-engines)
      LIST_ENGINES=1
      shift
      ;;
    --strict-preflight)
      STRICT_PREFLIGHT=1
      shift
      ;;
    --no-backend)
      NO_BACKEND=1
      shift
      ;;
    -h|--help)
      echo "Uso: $0 [--engine <nome>] [--list-engines] [--profile local|hybrid|omen_qwen4] [--strict-preflight] [--no-backend]"
      exit 0
      ;;
    *)
      echo "Argomento sconosciuto: $1" >&2
      echo "Uso: $0 [--engine <nome>] [--list-engines] [--profile local|hybrid|omen_qwen4] [--strict-preflight] [--no-backend]" >&2
      exit 1
      ;;
  esac
done

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ "$LIST_ENGINES" -eq 1 ]]; then
  echo "Backend disponibili in backends/:"
  exec "$PY" -m app.system.backend_preflight --list
fi

ROUTER_HOST="${SYSROUTER_HOST:-127.0.0.1}"
ROUTER_PORT="${SYSROUTER_PORT:-4000}"

if [[ -n "$PROFILE" ]]; then
  export SYSROUTER_CONFIG="profiles/config.${PROFILE}.yaml"
else
  export SYSROUTER_CONFIG="${SYSROUTER_CONFIG:-config.yaml}"
fi

if [[ ! -f "$SYSROUTER_CONFIG" ]]; then
  echo "File di configurazione non trovato: $SYSROUTER_CONFIG" >&2
  exit 1
fi

# Modalita legacy senza --engine (avvia solo uvicorn sulla config selezionata)
if [[ -z "$ENGINE" ]]; then
  export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
  export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
  export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-32768}"
  echo "Avvio Sistema One con config: $SYSROUTER_CONFIG"
  exec "$PY" -m uvicorn app.main:app --host "$ROUTER_HOST" --port "$ROUTER_PORT"
fi

PREFLIGHT_ARGS=(--engine "$ENGINE" --router-host "$ROUTER_HOST" --router-port "$ROUTER_PORT" --print-env)
if [[ "$STRICT_PREFLIGHT" -eq 1 ]]; then
  PREFLIGHT_ARGS+=(--strict)
fi
if [[ "$NO_BACKEND" -eq 1 ]]; then
  PREFLIGHT_ARGS+=(--no-backend-port-check)
fi

PREFLIGHT_ENV="$("$PY" -m app.system.backend_preflight "${PREFLIGHT_ARGS[@]}")"
eval "$PREFLIGHT_ENV"

export SYSROUTER_ENGINE="$BACKEND_NAME"
export SYSROUTER_BACKEND_PROFILE="$BACKEND_PROFILE_PATH"
export BACKEND_HOST="$BACKEND_HOST"
export BACKEND_PORT="$BACKEND_PORT"
export BACKEND_BASE_URL="$BACKEND_BASE_URL"
export BACKEND_MODEL_ID="$BACKEND_MODEL_ID"
export LLAMA_SERVER_URL="$BACKEND_BASE_URL"
export LLAMA_MODEL_NAME="$BACKEND_MODEL_ID"

mkdir -p .runtime logs
BACKEND_PID=""
PID_FILE=".runtime/start_backend.pid"
API_KEY_FILE=""

cleanup() {
  local rc=$?
  trap - INT TERM EXIT
  if [[ -n "$BACKEND_PID" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "[start.sh] Arresto backend '${BACKEND_NAME}' (PID ${BACKEND_PID})..." >&2
    kill -TERM -- "-${BACKEND_PID}" 2>/dev/null || kill -TERM "$BACKEND_PID" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$BACKEND_PID" 2>/dev/null || break
      sleep 0.25
    done
    if kill -0 "$BACKEND_PID" 2>/dev/null; then
      kill -KILL -- "-${BACKEND_PID}" 2>/dev/null || kill -KILL "$BACKEND_PID" 2>/dev/null || true
    fi
  fi
  if [[ -n "${BACKEND_STOP_CMD:-}" ]]; then
    "$PY" -m app.system.backend_preflight --engine "$BACKEND_NAME" --stop >/dev/null 2>&1 || true
  fi
  rm -f "$PID_FILE"
  if [[ -n "$API_KEY_FILE" ]]; then
    rm -f "$API_KEY_FILE"
  fi
  exit "$rc"
}

if [[ "$NO_BACKEND" -eq 0 ]]; then
  trap cleanup INT TERM EXIT

  if [[ -n "${LLAMA_API_KEY:-}" ]]; then
    API_KEY_FILE=".runtime/backend_api.key"
    umask 077
    printf '%s\n' "$LLAMA_API_KEY" > "$API_KEY_FILE"
    export BACKEND_API_KEY_FILE="$API_KEY_FILE"
  fi

  LOG_FILE="logs/${BACKEND_NAME}.log"
  echo "[start.sh] Avvio backend '${BACKEND_NAME}' (${BACKEND_DISPLAY_NAME}) su ${BACKEND_HOST}:${BACKEND_PORT} ..."
  setsid bash "$BACKEND_LAUNCHER" >"$LOG_FILE" 2>&1 &
  BACKEND_PID=$!
  printf '%s\n' "$BACKEND_PID" > "$PID_FILE"

  DEADLINE=$((SECONDS + BACKEND_STARTUP_TIMEOUT_S))
  READY=0
  while (( SECONDS < DEADLINE )); do
    if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
      echo "ERRORE: backend '${BACKEND_NAME}' terminato prima del healthcheck. Controlla ${LOG_FILE}" >&2
      exit 1
    fi
    if curl -fsS --max-time 2 "$BACKEND_HEALTH_URL" >/dev/null 2>&1; then
      READY=1
      break
    fi
    if [[ -n "${BACKEND_FALLBACK_HEALTH_URL:-}" ]] && curl -fsS --max-time 2 "$BACKEND_FALLBACK_HEALTH_URL" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done

  if [[ "$READY" -ne 1 ]]; then
    echo "ERRORE: timeout healthcheck (${BACKEND_STARTUP_TIMEOUT_S}s) per '${BACKEND_NAME}' su ${BACKEND_HEALTH_URL}. Controlla ${LOG_FILE}" >&2
    exit 1
  fi
  echo "[start.sh] Backend '${BACKEND_NAME}' PRONTO (PID ${BACKEND_PID})."
fi

echo "[start.sh] Avvio router Sistema One su http://${ROUTER_HOST}:${ROUTER_PORT}/v1 (engine=${BACKEND_NAME})"
"$PY" -m uvicorn app.main:app --host "$ROUTER_HOST" --port "$ROUTER_PORT"
