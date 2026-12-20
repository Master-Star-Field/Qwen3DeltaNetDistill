#!/usr/bin/env bash
set -euo pipefail

stage=${1:?Pass preflight or train}
shift
base=$(realpath -- "${OCC_CHARISMA_SERIES:?Set the absolute series directory}")
checkout=$(pwd -P)
case "$base" in
    */audio/models/*|*/lisa-audio/models/*) ;;
    *) echo "Unexpected resolved Charisma series path: $base" >&2; exit 1 ;;
esac
[[ "$checkout" == "$base/checkout" && -n "${SLURM_JOB_ID:-}" ]]
: "${COMET_API_KEY:?Comet credential must be supplied through the environment}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]

export HF_HOME="$base/cache/hf"
export UV_CACHE_DIR="$base/cache/uv"
export UV_PYTHON_INSTALL_DIR="$base/cache/python"
export XDG_CACHE_HOME="$base/cache/xdg"
export TMPDIR="$base/tmp"
export TRITON_CACHE_DIR="$base/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$base/cache/torchinductor"
export OCC_DISTILL_VENV="$base/venv"
export PYTHONPATH="$checkout/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR" "$base/cache"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python="$OCC_DISTILL_VENV/bin/python"
for variant in "$@"; do
    case "$variant" in sparse6|tri_stackbytes) ;; *) exit 2 ;; esac
    root="$base/artifacts/$variant"
    export OCC_DISTILL_WORKDIR="$root"
    export OCC_DISTILL_CONFIG_DIR="$root/config"

    if [[ "$stage" == preflight ]]; then
        mkdir -p "$root/config"
        if ! command -v uv >/dev/null; then
            export PATH="$base/bin:$PATH"
            if ! command -v uv >/dev/null; then
                curl -fsSL https://astral.sh/uv/install.sh -o "$TMPDIR/uv-install.sh"
                UV_UNMANAGED_INSTALL="$base/bin" sh "$TMPDIR/uv-install.sh"
            fi
        fi
        if [[ ! -x "$python" ]]; then
            uv venv --python 3.12.13 --seed "$OCC_DISTILL_VENV"
        fi
        "$python" scripts/distillation/resolve_variant.py "$variant" "$root/config" --gpu-profile h100-80gb
        bash scripts/distillation/install.sh
        "$python" -m occ_distill --comet verify-environment
        "$python" -m pytest -q tests/distillation/test_full_width.py
        "$python" -m occ_distill fetch
        "$python" -m occ_distill prepare-data
        "$python" -m occ_distill fetch-vendors --non-agent
        "$python" -m occ_distill prepare-eval --non-agent
        "$python" -m occ_distill --comet initialize

        smoke="$root/benchmark-preflight"
        mkdir -p "$smoke/runs"
        ln -s "$root/data" "$smoke/data"
        ln -s "$root/tinyBenchmarks.pkl" "$smoke/tinyBenchmarks.pkl"
        ln -s "$root/runs/model-path.txt" "$smoke/runs/model-path.txt"
        "$python" -m occ_distill --workdir "$smoke" --comet evaluate \
            --checkpoint "$root/checkpoints/initialized" --models 0 --suites tiny,ruler
        touch "$root/runs/benchmark-preflight.complete"
    elif [[ "$stage" == train ]]; then
        test -f "$root/runs/benchmark-preflight.complete"
        "$python" -m occ_distill --comet train
        "$python" -m occ_distill --comet match-predictions
        "$python" -m occ_distill --comet evaluate --suites tiny,ruler
        "$python" -m occ_distill --comet latency --non-agent
    else
        exit 2
    fi
done
