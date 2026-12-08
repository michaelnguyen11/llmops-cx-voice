#!/usr/bin/env bash
# Wrapper behind `make mlflow-up|mlflow-down|mlflow-logs|mlflow-backup` (task 0.7).
# `ctl.sh compose <args>` runs any compose command with the same env checks.
# Refuses to run unless .env exists and is not accessible by group/others (same rule as
# src/cx_voice/common/env.py). Reads only the three path/uid values it needs from .env;
# never prints or sources secrets.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# CXV_ENV_FILE overrides the repo-root .env (e.g. when running from a git worktree).
ENV_FILE="${CXV_ENV_FILE:-.env}"
COMPOSE=(docker compose --env-file "$ENV_FILE" -f deploy/mlflow/compose.yaml)

[[ -f "$ENV_FILE" ]] || { echo "error: $ENV_FILE not found (copy .env.example, fill it, chmod 600)" >&2; exit 1; }
mode="$(stat -c '%a' "$ENV_FILE")"
if (( (8#$mode & 8#077) != 0 )); then
  echo "error: $ENV_FILE is accessible by group or others (mode $mode); run: chmod 600 $ENV_FILE" >&2
  exit 1
fi

# env_value KEY: last KEY=value line of .env, one pair of quotes stripped; empty if absent.
env_value() {
  local v
  v="$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
  v="${v#\"}"; v="${v%\"}"; v="${v#\'}"; v="${v%\'}"
  printf '%s' "$v"
}

DATA_DIR="$(env_value CXV_MLFLOW_DATA_DIR)"
DATA_DIR="${DATA_DIR:-$HOME/.local/share/cx-voice/mlflow}"
if [[ "$DATA_DIR" != /* ]]; then
  echo "error: CXV_MLFLOW_DATA_DIR must be an absolute path (compose does not expand ~): $DATA_DIR" >&2
  exit 1
fi
BACKUP_DEST="$(env_value MLFLOW_BACKUP_DEST)"
BACKUP_DEST="${BACKUP_DEST:-$DATA_DIR/backups}"
if [[ "$BACKUP_DEST" != /* ]]; then
  echo "error: MLFLOW_BACKUP_DEST must be an absolute local directory: $BACKUP_DEST" >&2
  exit 1
fi
# Containers run as the invoking user, so bind-mounted data stays owned by you.
CXV_UID="$(id -u)"; CXV_GID="$(id -g)"
export CXV_UID CXV_GID

make_dirs() {
  umask 077
  mkdir -p "$DATA_DIR/pg" "$DATA_DIR/artifacts" "$BACKUP_DEST"
  chmod 0700 "$DATA_DIR" "$DATA_DIR/pg" "$DATA_DIR/artifacts"
}

case "${1:-}" in
  up)
    make_dirs
    "${COMPOSE[@]}" up -d --build
    ;;
  down)
    "${COMPOSE[@]}" down
    ;;
  logs)
    "${COMPOSE[@]}" logs -f --tail=100
    ;;
  backup)
    make_dirs
    "${COMPOSE[@]}" --profile backup run --rm -T backup
    ;;
  compose)
    # Passthrough for the restore procedure: ctl.sh compose up -d postgres, ps, exec, ...
    make_dirs
    shift
    "${COMPOSE[@]}" "$@"
    ;;
  *)
    echo "usage: $0 up|down|logs|backup|compose <args>" >&2
    exit 2
    ;;
esac
