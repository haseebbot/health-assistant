#!/usr/bin/env bash
# Step 2: create the virtual environment, install dependencies, record exact versions, verify.
#   usage: bash scripts/setup_env.sh          (safe to re-run)
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is required"'
[ -d .venv ] || { echo ">> creating .venv"; "$PY" -m venv .venv; }
# shellcheck disable=SC1091
. .venv/bin/activate
echo ">> upgrading pip"
python -m pip install --quiet --upgrade pip wheel
echo ">> installing requirements (this can take a minute)"
python -m pip install --quiet -r requirements-dev.txt
python -m pip freeze > requirements.lock.txt
echo ">> saved exact versions to requirements.lock.txt ($(wc -l < requirements.lock.txt) packages)"
echo ">> verifying"
python scripts/verify_env.py
