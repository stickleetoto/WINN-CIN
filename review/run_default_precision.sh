#!/usr/bin/env bash
# Same as run.sh but with JAX's default (non-"highest") matmul precision, to reproduce the D0 initial failure.
set -euo pipefail
source "$(dirname "$0")/env.sh"
unset JAX_DEFAULT_MATMUL_PRECISION
exec "$PY" "$@"
