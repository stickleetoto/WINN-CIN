#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/.cache/tmp" XDG_CACHE_HOME="$PWD/.cache" PYTHONPATH="$PWD/external/dt-extra:$PWD"
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export JAX_DEFAULT_MATMUL_PRECISION=highest
mkdir -p "$TMPDIR" experiments
py=.venv-wsl/bin/python
case "${1:-}" in
  d0) "$py" -m src.dynamics_check ;;
  e1) "$py" -m src.e1 ;;
  e2) JAX_PLATFORMS=cpu "$py" -m src.e2 ;;
  e3) shift; "$py" -m src.e3 "$@" ;;
  tests) "$py" -m unittest discover -s tests -v ;;
  *) echo "Usage: bash benchmarks/run_wsl.sh {d0|e1|e2|e3|tests}" >&2; exit 2 ;;
esac
