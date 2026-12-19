#!/usr/bin/env bash
set -euo pipefail

# Launcher isolato per llama.cpp (llama-server)
# Variabili principali:
#   LLAMA_SERVER_BIN   Percorso binario llama-server (default: llama-server in PATH)
#   LLAMA_MODEL_PATH   Percorso file .gguf (default: primo .gguf trovato in models/gguf/)
#   LLAMA_CTX_SIZE     Contesto (default: 32768)
#   LLAMA_EXTRA_ARGS   Eventuali flag aggiuntivi (Guardrail #33673: mai --spec-draft-n-max >= 2)

BIN="${LLAMA_SERVER_BIN:-llama-server}"
HOST="${BACKEND_HOST:-127.0.0.1}"
PORT="${BACKEND_PORT:-8081}"
CTX="${LLAMA_CTX_SIZE:-32768}"
MODEL_PATH="${LLAMA_MODEL_PATH:-}"

if ! command -v "$BIN" >/dev/null 2>&1 && [[ ! -x "$BIN" ]]; then
  echo "ERRORE [llamacpp]: binario non trovato ('$BIN'). Imposta LLAMA_SERVER_BIN o aggiungi llama-server al PATH." >&2
  exit 1
fi

if [[ -z "$MODEL_PATH" ]]; then
  MODEL_PATH="$(find models/gguf -maxdepth 2 -type f -name '*.gguf' 2>/dev/null | sort | head -n 1 || true)"
fi

if [[ -z "$MODEL_PATH" || ! -f "$MODEL_PATH" ]]; then
  echo "ERRORE [llamacpp]: file GGUF non trovato. Imposta LLAMA_MODEL_PATH o esegui: python3 scripts/setup_model.py" >&2
  exit 1
fi

ARGS=(
  "-m" "$MODEL_PATH"
  "--host" "$HOST"
  "--port" "$PORT"
  "-c" "$CTX"
  "-np" "1"
  "-fa" "on"
  "-ctk" "q8_0"
  "-ctv" "q8_0"
  "--no-mmproj"
  "--load-mode" "mmap"
  "--lazy-mode" "on"
  "-ot" "per_layer_token_embd=CPU"
  "--fit" "on"
  "--fit-target" "1536"
  "--fit-ctx" "$CTX"
  "--spec-type" "none"
  "--jinja"
  "--reasoning-budget-message" "OK, I have enough to answer now."
)

if [[ -n "${BACKEND_API_KEY_FILE:-}" && -f "${BACKEND_API_KEY_FILE}" ]]; then
  ARGS+=("--api-key-file" "$BACKEND_API_KEY_FILE")
fi

if [[ -n "${LLAMA_EXTRA_ARGS:-}" ]]; then
  if command -v python3 >/dev/null 2>&1; then
    while IFS= read -r -d '' tok; do
      ARGS+=("$tok")
    done < <(python3 -c 'import os, shlex, sys; sys.stdout.write("\0".join(shlex.split(os.environ.get("LLAMA_EXTRA_ARGS", ""))) + "\0")')
  else
    read -r -a EXTRA_ARR <<< "${LLAMA_EXTRA_ARGS}"
    ARGS+=("${EXTRA_ARR[@]}")
  fi
fi

exec "$BIN" "${ARGS[@]}"
