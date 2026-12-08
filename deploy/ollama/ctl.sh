#!/usr/bin/env bash
# Wrapper behind `make ollama-up|ollama-down|ollama-logs` (task 0.5).
# Refuses to run unless .env exists and is not accessible by group/others (same rule as
# deploy/mlflow/ctl.sh). Reads only CXV_OLLAMA_MODELS_DIR from it; never prints secrets.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# CXV_ENV_FILE overrides the repo-root .env (e.g. when running from a git worktree).
ENV_FILE="${CXV_ENV_FILE:-.env}"
COMPOSE=(docker compose -p cx-voice-ollama --env-file "$ENV_FILE" -f deploy/ollama/compose.yaml)

[[ -f "$ENV_FILE" ]] || { echo "error: $ENV_FILE not found (copy .env.example, fill it, chmod 600)" >&2; exit 1; }
mode="$(stat -c '%a' "$ENV_FILE")"
if (( (8#$mode & 8#077) != 0 )); then
  echo "error: $ENV_FILE is accessible by group or others (mode $mode); run: chmod 600 $ENV_FILE" >&2
  exit 1
fi

MODELS_DIR="$(grep -E "^[[:space:]]*(export[[:space:]]+)?CXV_OLLAMA_MODELS_DIR=" "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
MODELS_DIR="${MODELS_DIR#\"}"; MODELS_DIR="${MODELS_DIR%\"}"; MODELS_DIR="${MODELS_DIR#\'}"; MODELS_DIR="${MODELS_DIR%\'}"
MODELS_DIR="${MODELS_DIR:-$HOME/.local/share/cx-voice/ollama}"
if [[ "$MODELS_DIR" != /* ]]; then
  echo "error: CXV_OLLAMA_MODELS_DIR must be an absolute path (compose does not expand ~): $MODELS_DIR" >&2
  exit 1
fi

case "${1:-}" in
  up)
    mkdir -p "$MODELS_DIR"
    "${COMPOSE[@]}" up -d
    ;;
  down)
    "${COMPOSE[@]}" down
    ;;
  logs)
    "${COMPOSE[@]}" logs -f --tail=100
    ;;
  *)
    echo "usage: $0 up|down|logs" >&2
    exit 2
    ;;
esac
