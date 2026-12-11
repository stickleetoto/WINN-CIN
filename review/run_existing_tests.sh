#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
"$PY" -m unittest discover -s tests -v
