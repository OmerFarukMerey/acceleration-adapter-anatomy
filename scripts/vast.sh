#!/usr/bin/env bash
# Run on the already provisioned machine. No Vast.ai API calls or downloads.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${STUDY_PYTHON:-}" ]]; then
    python_bin="$STUDY_PYTHON"
elif [[ -x "$repo/.venv/bin/python" ]]; then
    python_bin="$repo/.venv/bin/python"
else
    python_bin=python3
fi
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
exec "$python_bin" -B -u "$repo/scripts/study/vast.py" "$@"

