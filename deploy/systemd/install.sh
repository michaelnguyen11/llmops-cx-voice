#!/usr/bin/env bash
# Install the cxv-queue unit as a user service. No sudo, nothing outside $HOME/XDG dirs.
# Usage: deploy/systemd/install.sh [--env-file PATH] [--no-start] [CHECKOUT]
#   CHECKOUT    stable worker checkout with .venv (default: this script's checkout). Never a
#               session worktree under .claude/worktrees/: those vanish when the session ends.
#   --env-file  the repo-root .env (default: .env of the main checkout of this git repository).
#               Never under /etc: all config and secrets live in the repo .env.
#   --no-start  write and enable the unit but do not start it (cut-over from a hand-run worker).
# Running after logout / at boot needs `loginctl enable-linger $USER` once (may need sudo).
# The unit runs plain `docker`: the user must be in the docker group.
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
die() { echo "error: $*" >&2; exit 1; }

checkout="$(cd "${checkout:-$here/../..}" 2>/dev/null && pwd -P)" || die "checkout not found"
case "$checkout/" in
  */.claude/worktrees/*) die "$checkout is a session worktree; use a stable checkout" ;;
esac
[[ -x "$checkout/.venv/bin/cxv" ]] || die "$checkout/.venv/bin/cxv not found; run: make setup"
if [[ -z "$env_file" ]]; then
  common="$(git -C "$checkout" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" \
    || die "$checkout is not a git checkout; pass --env-file"
  env_file="$(dirname "$common")/.env"
fi
env_file="$(readlink -f -- "$env_file")" || die "$env_file not found (copy .env.example, chmod 600)"
case "$env_file" in
  /etc/*) die "config lives in the repo .env, never /etc ($env_file)" ;;
esac
[[ -f "$env_file" ]] || die "$env_file not found (copy .env.example, chmod 600)"
[[ -z "$(find "$env_file" -perm /077)" ]] || die "$env_file is accessible by others; run: chmod 600 $env_file"
for p in "$checkout" "$env_file"; do
  [[ "$p" != *[\|\&\\%]* && "$p" != *[[:space:]]* ]] || die "unsupported character in path: $p"
done
# Keep the watchdog floor at or above the ADR-011 default (an OOM hangs the whole GB10). Parse
# with cxv's own parser so the value checked is the value the worker gets.
"$checkout/.venv/bin/python" - "$env_file" <<'PY' || exit 1
import math
import sys
from pathlib import Path

from cx_voice.common.env import parse_env_file

raw = parse_env_file(Path(sys.argv[1])).get("CXV_MEM_FLOOR_GB", "")
if raw:
    try:
        floor = float(raw)
    except ValueError:
        floor = math.nan
    if not floor >= 18:
        sys.exit(f"error: CXV_MEM_FLOOR_GB={raw!r} in {sys.argv[1]} is below 18 or not a number; keep the memory watchdog floor")
PY
if git -C "$checkout" symbolic-ref -q HEAD >/dev/null || [[ -n "$(git -C "$checkout" status --porcelain 2>/dev/null)" ]]; then
  echo "warning: $checkout is on a branch or has local changes; the worker should run a detached, clean checkout" >&2
fi
id -nG | tr ' ' '\n' | grep -qx docker || echo "warning: $(id -un) is not in the docker group; container jobs will fail" >&2

unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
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
