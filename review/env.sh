#!/usr/bin/env bash
# Independent review environment. Runs from this checkout and reuses a dev checkout's venv and data read-only.
#   WINN_DEV      dev checkout holding .venv-wsl/, local-data/, external/   (default: this checkout)
#   WINN_SCRATCH  writable scratch directory for reruns and caches        (default: <this checkout>/.cache/review-scratch)
export REVIEW_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DEV="${WINN_DEV:-$REVIEW_ROOT}"
export PY="$DEV/.venv-wsl/bin/python"
export PYTHONDONTWRITEBYTECODE=1 XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export SCRATCH="${WINN_SCRATCH:-$REVIEW_ROOT/.cache/review-scratch}"
mkdir -p "$SCRATCH/tmp" "$SCRATCH/cache"
export TMPDIR="$SCRATCH/tmp" XDG_CACHE_HOME="$SCRATCH/cache" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPATH="$DEV/external/dt-extra:$REVIEW_ROOT"
cd "$REVIEW_ROOT"
