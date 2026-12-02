#!/usr/bin/env bash
set -euo pipefail

# Launcher per Sistema One (SysRouter v2)
# Uso:
#   ./scripts/start.sh                  # usa config.yaml
#   ./scripts/start.sh --profile local  # usa profiles/config.local.yaml
#   ./scripts/start.sh --profile hybrid # usa profiles/config.hybrid.yaml

PROFILE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      PROFILE="$2"
      shift 2
      ;;
    *)
      echo "Argomento sconosciuto: $1" >&2
      echo "Uso: $0 [--profile local|hybrid]" >&2
      exit 1
      ;;
  esac
done

# Carica .env se presente
if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

# Variabili consigliate per Ollama su 12 GB VRAM
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-32768}"

if [[ -n "$PROFILE" ]]; then
  export SYSROUTER_CONFIG="profiles/config.${PROFILE}.yaml"
else
  export SYSROUTER_CONFIG="${SYSROUTER_CONFIG:-config.yaml}"
fi

if [[ ! -f "$SYSROUTER_CONFIG" ]]; then
  echo "File di configurazione non trovato: $SYSROUTER_CONFIG" >&2
  exit 1
fi

echo "Avvio Sistema One con config: $SYSROUTER_CONFIG"
exec uvicorn app.main:app --host "${SYSROUTER_HOST:-127.0.0.1}" --port "${SYSROUTER_PORT:-4000}"
