#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$checkout"
venv_path=${OCC_DISTILL_VENV:-"$checkout/.venv-distill"}

if [[ ! -x "$venv_path/bin/python" ]]; then
    uv venv --python 3.12.13 --seed "$venv_path"
fi
python_path="$venv_path/bin/python"
uv pip install --python "$python_path" 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
for attempt in 1 2 3; do
    if uv pip install --python "$python_path" -r requirements/distillation-linux.lock; then
        break
    fi
    if [[ "$attempt" == 3 ]]; then
        exit 1
    fi
    sleep "$((attempt * 10))"
done
uv pip install --python "$python_path" --no-deps -e .
"$python_path" -m occ_distill verify-environment
