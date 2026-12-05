#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
if [[ -z "${PYTHON_BIN:-}" && -x /common/system/venv/python312/bin/python ]]; then
    python_bin=/common/system/venv/python312/bin/python
fi
if [[ "${1:-}" == all ]]; then
    shift
    for stage in cached freeze screen members; do
        "$python_bin" -B -m src.margin_followup "$stage" "$@"
    done
else
    "$python_bin" -B -m src.margin_followup "$@"
fi
