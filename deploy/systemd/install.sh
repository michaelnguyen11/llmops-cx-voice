#!/usr/bin/env bash
# Install the cxv-queue unit as a user service. No sudo, nothing outside $HOME/XDG dirs.
# Usage: deploy/systemd/install.sh [--env-file PATH] [--no-start] [CHECKOUT]
#   CHECKOUT    stable worker checkout with .venv (default: this script's checkout). Never a
#               session worktree under .claude/worktrees/: those vanish when the session ends.
#   --env-file  the repo-root .env (default: .env of the main checkout of this git repository).
#               Never under /etc: all config and secrets live in the repo .env.
#   --no-start  write and enable the unit but do not start it (cut-over from a hand-run worker).
# Running after logout / at boot needs `loginctl enable-linger $USER` once (may need sudo).
# The docker CLI prefix comes from CXV_DOCKER_CMD in the .env (e.g. "sg docker -c").
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
env_file=""
start=1
checkout=""
while (($#)); do
  case "$1" in
    --env-file) env_file="${2:?--env-file needs a path}"; shift 2 ;;
    --no-start) start=0; shift ;;
    -h|--help) sed -n '2,10p' "${BASH_SOURCE[0]}"; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 2 ;;
    *) checkout="$1"; shift ;;
  esac
done
checkout="$(cd "${checkout:-$here/../..}" && pwd -P)"
if [[ -z "$env_file" ]]; then
  common="$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir)"
  env_file="$(dirname "$common")/.env"
fi
env_dir="$(cd "$(dirname "$env_file")" 2>/dev/null && pwd -P)" \
  || { echo "error: $env_file not found (copy .env.example, chmod 600)" >&2; exit 1; }
env_file="$env_dir/$(basename "$env_file")"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

case "$checkout/" in
  */.claude/worktrees/*) echo "error: $checkout is a session worktree; use a stable checkout" >&2; exit 1 ;;
esac
case "$env_file" in
  /etc/*) echo "error: config lives in the repo .env, never /etc ($env_file)" >&2; exit 1 ;;
esac
[[ -x "$checkout/.venv/bin/cxv" ]] || { echo "error: $checkout/.venv/bin/cxv not found; run: make setup" >&2; exit 1; }
[[ -f "$env_file" ]] || { echo "error: $env_file not found (copy .env.example, chmod 600)" >&2; exit 1; }
if [[ -n "$(find "$env_file" -perm /077)" ]]; then
  echo "error: $env_file is accessible by others; run: chmod 600 $env_file" >&2; exit 1
fi
# Keep the watchdog floor at or above the ADR-011 default (an OOM hangs the whole GB10).
floor="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\?CXV_MEM_FLOOR_GB=["'\'']\?\([0-9.]*\).*/\2/p' "$env_file" | tail -n1)"
if [[ -n "$floor" ]] && awk -v f="$floor" 'BEGIN { exit !(f < 18) }'; then
  echo "error: CXV_MEM_FLOOR_GB=$floor in $env_file is below 18; keep the memory watchdog floor" >&2; exit 1
fi

mkdir -p "$unit_dir"
sed -e "s|@CHECKOUT@|${checkout}|g" -e "s|@ENV_FILE@|${env_file}|g" \
  "$here/cxv-queue.service" > "$unit_dir/cxv-queue.service"
systemctl --user daemon-reload
if ((start)); then
  systemctl --user enable --now cxv-queue
else
  systemctl --user enable cxv-queue
fi
systemctl --user show cxv-queue -p KillMode -p WorkingDirectory
if [[ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" != "yes" ]]; then
  echo "note: linger is off; the worker stops when you log out and does not start at boot." >&2
  echo "      Run once (may need sudo): loginctl enable-linger $(id -un)" >&2
fi
