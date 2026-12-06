#!/usr/bin/env bash
set -euo pipefail

checkout=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$checkout"
venv_path=${OCC_DISTILL_VENV:-"$checkout/.venv-distill"}

if [[ ! -x "$venv_path/bin/python" ]]; then
    uv venv --python 3.12.16 --seed "$venv_path"
fi
python_path="$venv_path/bin/python"
uv pip install --python "$python_path" 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$python_path" -r requirements/distillation-linux.lock
uv pip install --python "$python_path" --no-deps -e .
"$python_path" -m occ_distill verify-environment
