#!/usr/bin/env bash
# Render the cxv-queue unit and print the sudo commands to install it.
# Does NOT run sudo or touch /etc itself.
# Usage: deploy/systemd/install.sh [REPO_PATH] [USER] [OUTPUT_FILE]   (default output: a fresh mktemp file)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="${1:-$(cd "$here/../.." && pwd)}"
user="${2:-$(id -un)}"
out="${3:-$(mktemp "${TMPDIR:-/tmp}/cxv-queue.XXXXXX")}"

sed -e "s|@REPO@|${repo}|g" -e "s|@USER@|${user}|g" "$here/cxv-queue.service" > "$out"

echo "# Rendered unit ($out):"
cat "$out"
echo
echo "# Run these yourself:"
cat <<CMDS
sudo cp "$out" /etc/systemd/system/cxv-queue.service
sudo install -d /etc/systemd/system/ollama.service.d
sudo cp "$here/ollama.service.d/override.conf" /etc/systemd/system/ollama.service.d/override.conf
sudo systemctl daemon-reload
sudo systemctl restart ollama
sudo systemctl enable --now cxv-queue
systemctl show ollama cxv-queue -p KillMode
CMDS
