#!/usr/bin/env bash
# The one check that decides "done": lint + CPU tests, as CI and the Stop hook run them.
# Works from a fresh clone on Ubuntu with only uv installed; needs no services.
# Never reads the real .env: settings come from tests/fixtures/env.fake, run folders are temporary.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || { echo "check.sh: uv is not installed (https://docs.astral.sh/uv/)" >&2; exit 1; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# Drop every setting the real .env can hold, then point at fake ones.
# shellcheck disable=SC2046
unset $(grep -oE '^[A-Z_][A-Z0-9_]*' .env.example) CXV_SESSION CXV_TASK CXV_PR
# The settings loader refuses an env file others can read, and git cannot store mode 600.
install -m 600 tests/fixtures/env.fake "$tmp/env"
export CXV_ENV_FILE="$tmp/env"
export CXV_RUNS_DIR="$tmp/runs" CXV_CACHE_DIR="$tmp/cache"

step() { printf '\n== %s\n' "$*"; }

step "uv sync"
uv sync --frozen --extra dev --quiet
step "ruff check"
uv run --no-sync ruff check src tests plugins scripts
step "ruff format --check"
uv run --no-sync ruff format --check src tests plugins scripts
step "mypy"
uv run --no-sync mypy src
# Parallel: about 30 min on one core, under 5 on 16. Memory is shared with the GPU on the GB10,
# so keep the worker count modest there (CXV_CHECK_WORKERS; CI uses auto).
step "pytest (CPU: not gpu, not smoke; ${CXV_CHECK_WORKERS:-8} workers)"
uv run --no-sync pytest -q -n "${CXV_CHECK_WORKERS:-8}" -m "not gpu and not smoke" -p no:cacheprovider

step "check.sh: all passed"
