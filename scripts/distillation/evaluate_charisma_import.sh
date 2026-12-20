#!/usr/bin/env bash
set -euo pipefail
variant=${1:?Pass tri6_lag or wrr}
case "$variant" in tri6_lag|wrr) ;; *) exit 2 ;; esac
base=$(realpath -- "${OCC_CHARISMA_SERIES:?Set the series directory}")
case "$base" in */lisa-audio/models/*|*/audio/models/*) ;; *) exit 2 ;; esac
checkout=$(pwd -P)
[[ "$checkout" == "$base/checkout" && -n "${SLURM_JOB_ID:-}" ]]
root="$base/imports/$variant"
[[ "$(realpath "$root")" == "$root" ]]
: "${COMET_API_KEY:?Comet credential must be supplied through the environment}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
test -s "$root/TRANSFER-VERIFIED"
test -s "$root/checkpoints/prediction-group-7-complete/READY"
test -s "$root/data/evaluation/prepared.json"

export OCC_DISTILL_WORKDIR="$root"
export OCC_DISTILL_CONFIG_DIR="$root/config"
export OCC_DISTILL_VENV="$base/venv-evaluation"
export HF_HOME="$base/cache/hf"
export UV_CACHE_DIR="$base/cache/uv"
export UV_PYTHON_INSTALL_DIR="$base/cache/python"
export XDG_CACHE_HOME="$base/cache/xdg"
export TMPDIR="$base/tmp"
export TRITON_CACHE_DIR="$base/cache/triton"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$checkout/src"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$root/runs"
if ! command -v uv >/dev/null; then
    export PATH="$base/bin-evaluation:$PATH"
    if ! command -v uv >/dev/null; then
        curl -fsSL https://astral.sh/uv/install.sh -o "$TMPDIR/uv-evaluation-install.sh"
        UV_UNMANAGED_INSTALL="$base/bin-evaluation" sh "$TMPDIR/uv-evaluation-install.sh"
    fi
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
bash scripts/distillation/install.sh
python="$OCC_DISTILL_VENV/bin/python"
"$python" -m occ_distill --comet verify-environment
"$python" -c 'from occ_distill.data.fetch import fetch_model; fetch_model()'
"$python" -m occ_distill --comet evaluate --suites tiny,ruler
"$python" -m occ_distill --comet latency --non-agent
