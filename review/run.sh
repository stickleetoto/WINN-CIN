#!/usr/bin/env bash
# Usage: bash review/run.sh <python args...>   (runs in review worktree with dev venv, read-only data)
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec "$PY" "$@"
