#!/usr/bin/env bash
# Runs the candidate's 6 tests and the reviewer's 14 independent tests; logs to review/results/.
set -uo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p review/results
{ nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader; "$PY" -c "import torch,jax;print(torch.__version__,jax.__version__,jax.default_backend())"; } > review/results/environment.txt 2>&1
"$PY" -m unittest discover -s tests -v > review/results/tests_existing.txt 2>&1; echo "existing exit=$?"
"$PY" -m unittest review.test_independent -v > review/results/tests_independent.txt 2>&1; echo "independent exit=$?"
tail -n 3 review/results/tests_existing.txt; tail -n 3 review/results/tests_independent.txt
