#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -x "${REPO_ROOT}/.venv/bin/python3" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python3"
elif [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PY="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
else
  echo "ERRORE: Python non trovato (.venv o PATH)." >&2
  exit 1
fi

sub="${1:-}"
case "${sub}" in
  "")
    exec "${PY}" "${REPO_ROOT}/scripts/control.py"
    ;;
  menu)
    shift
    exec "${PY}" "${REPO_ROOT}/scripts/control.py" "$@"
    ;;
  ui|web)
    shift
    exec "${PY}" "${REPO_ROOT}/scripts/control.py" --mode web "$@"
    ;;
  setup)
    shift
    exec "${PY}" "${REPO_ROOT}/scripts/setup_model.py" "$@"
    ;;
  focus)
    shift
    exec "${PY}" "${REPO_ROOT}/scripts/ai_focus.py" "$@"
    ;;
  *)
    exec "${PY}" "${REPO_ROOT}/scripts/engine.py" "$@"
    ;;
esac
