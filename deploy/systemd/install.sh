#!/usr/bin/env bash
# Install the cxv-queue unit as a user service. No sudo, nothing outside $HOME.
# Usage: deploy/systemd/install.sh [REPO_PATH]
# Running after logout / at boot needs `loginctl enable-linger $USER` once (may need sudo).
# If your session lacks the docker group, add Environment=CXV_DOCKER_CMD="sg docker -c" to the
# unit or set CXV_DOCKER_CMD="sg docker -c" in the repo .env.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${1:-$(cd "$here/../.." && pwd)}"
unit_dir="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

[[ -x "$repo/.venv/bin/cxv" ]] || { echo "error: $repo/.venv/bin/cxv not found; run: make setup" >&2; exit 1; }
[[ -f "$repo/.env" ]] || { echo "error: $repo/.env not found (copy .env.example, chmod 600)" >&2; exit 1; }

mkdir -p "$unit_dir"
sed -e "s|@REPO@|${repo}|g" "$here/cxv-queue.service" > "$unit_dir/cxv-queue.service"
systemctl --user daemon-reload
systemctl --user enable --now cxv-queue
systemctl --user show cxv-queue -p KillMode
if [[ "$(loginctl show-user "$(id -un)" -p Linger --value 2>/dev/null)" != "yes" ]]; then
  echo "note: linger is off; the worker stops when you log out. Run once: loginctl enable-linger $(id -un)" >&2
fi
