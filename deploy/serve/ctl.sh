#!/usr/bin/env bash
# Wrapper behind `make serve-up|serve-down|serve-logs` and the queue worker (R.3, ADR-011).
# Modes: up | down | logs | status.
# Refuses to run unless .env exists and is not accessible by group/others (same rule as
# src/cx_voice/common/env.py). Reads only the few non-secret values it needs from .env;
# never prints or sources secrets.
#
# The docker CLI is $CXV_DOCKER_CMD (default `docker`). When your session lacks the docker
# group, set CXV_DOCKER_CMD="sg docker -c": a prefix ending in -c gets the whole docker command
# line as one quoted string.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
# CXV_ENV_FILE overrides the repo-root .env (e.g. when running from a git worktree).
ENV_FILE="${CXV_ENV_FILE:-.env}"

[[ -f "$ENV_FILE" ]] || { echo "error: $ENV_FILE not found (copy .env.example, fill it, chmod 600)" >&2; exit 1; }
mode="$(stat -c '%a' "$ENV_FILE")"
if (( (8#$mode & 8#077) != 0 )); then
  echo "error: $ENV_FILE is accessible by group or others (mode $mode); run: chmod 600 $ENV_FILE" >&2
  exit 1
fi

# env_value KEY: process env first, else last KEY=value line of .env (one pair of quotes stripped).
env_value() {
  local v="${!1:-}"
  if [[ -z "$v" ]]; then
    v="$(grep -E "^[[:space:]]*(export[[:space:]]+)?$1=" "$ENV_FILE" | tail -n1 | cut -d= -f2- || true)"
    v="${v#\"}"; v="${v%\"}"; v="${v#\'}"; v="${v%\'}"
  fi
  printf '%s' "$v"
}

# serve_cfg KEY: value of a flat key under `serve:` in configs/serve/serve.yaml.
serve_cfg() {
  awk -v k="$1" '
    /^serve:/ { in_s = 1; next }
    /^[^ #]/ { in_s = 0 }
    in_s && $1 == k ":" { sub(/[ \t]*#.*/, "", $0); sub(/^[^:]*:[ \t]*/, "", $0); gsub(/"/, "", $0); print $0; exit }
  ' configs/serve/serve.yaml
}

# Docker CLI: word-split CXV_DOCKER_CMD like the Python launcher does.
read -r -a DOCKER <<< "$(env_value CXV_DOCKER_CMD)"
[[ ${#DOCKER[@]} -gt 0 ]] || DOCKER=(docker)

compose() {
  local args=(compose --env-file "$ENV_FILE")
  [[ -f "$SERVE_ENV" ]] && args+=(--env-file "$SERVE_ENV")
  args+=(-p cx-voice-serve -f deploy/serve/compose.yaml "$@")
  if [[ "${DOCKER[${#DOCKER[@]}-1]}" == "-c" ]]; then
    # `sg docker -c STRING` runs STRING with /bin/sh: name the binary and single-quote each word.
    local line="docker" a q="'"
    for a in "${args[@]}"; do line+=" '${a//$q/$q\\$q$q}'"; done
    "${DOCKER[@]}" "$line"
  else
    "${DOCKER[@]}" "${args[@]}"
  fi
}

CACHE_DIR="$(env_value CXV_CACHE_DIR)"; CACHE_DIR="${CACHE_DIR:-$HOME/.cache/cx-voice}"
# Written by `cxv serve set-stage`: CXV_SERVE_MODEL=<org>/cx-voice-<base>:merged,
# CXV_SERVE_REVISION=<vK commit sha>, CXV_SERVE_TAG, CXV_SERVE_FILTER_VERSION
SERVE_ENV="${CXV_SERVE_ENV_FILE:-$CACHE_DIR/serve/serve.env}"

export CXV_UID CXV_GID
CXV_UID="$(id -u)"; CXV_GID="$(id -g)"
export CXV_SERVE_PORT="${CXV_SERVE_PORT:-$(serve_cfg port)}"
export CXV_SERVE_MAX_MODEL_LEN="${CXV_SERVE_MAX_MODEL_LEN:-$(serve_cfg max_model_len)}"
export CXV_SERVE_GPU_MEM_UTIL="${CXV_SERVE_GPU_MEM_UTIL:-$(serve_cfg gpu_memory_utilization)}"
# Persistent compile caches (inductor, triton, vLLM) so a restart or rollback does not recompile.
export CXV_SERVE_COMPILE_CACHE="${CXV_SERVE_COMPILE_CACHE:-$CACHE_DIR/serve/compile-cache}"
mkdir -p -m 700 "$CXV_SERVE_COMPILE_CACHE"
# Compose gives the process env precedence over --env-file and counts an empty value as set, and
# the worker unit loads the whole .env (empty CXV_SERVE_MODEL=). So for `up`: serve.env wins over
# the process env; without it, an empty value is unset (compose then fails with a clear message).
serve_env_value() { grep -E "^$1=" "$SERVE_ENV" | tail -n1 | cut -d= -f2- || true; }
if [[ "${1:-}" == up ]]; then
  for var in CXV_SERVE_MODEL CXV_SERVE_REVISION; do
    if [[ -f "$SERVE_ENV" ]]; then
      export "$var=$(serve_env_value "$var")"
    fi
    [[ -n "${!var:-}" ]] || unset "$var"
  done
else
  # Compose interpolates the whole file even for down/logs; only `up` needs a real model.
  export CXV_SERVE_MODEL="${CXV_SERVE_MODEL:-unset}" CXV_SERVE_REVISION="${CXV_SERVE_REVISION:-unset}"
fi

case "${1:-}" in
  up)     compose up -d ;;
  down)   compose down ;;
  logs)   compose logs -f --tail=100 ;;
  status) compose ps ;;
  *)
    echo "usage: $0 up|down|logs|status" >&2
    exit 2
    ;;
esac
