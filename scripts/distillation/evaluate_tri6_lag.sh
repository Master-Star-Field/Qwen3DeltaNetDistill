#!/usr/bin/env bash
set -euo pipefail

root=$(realpath -- "${OCC_DISTILL_WORKDIR:?Set the artifact series directory}/tri6_lag")
checkout=$(pwd -P)
allowed=$(realpath -- "${OCC_ALLOWED_ROOT:?Set the approved experiment root}")
[[ "$allowed" != / ]]
for path in "$root" "$checkout"; do
    case "$path" in
        "$allowed"/*) ;;
        *) echo "Unexpected resolved path: $path" >&2; exit 1 ;;
    esac
done
export OCC_DISTILL_WORKDIR="$root"
export OCC_DISTILL_CONFIG_DIR="$root/config"
export HF_HOME="$root/hf"
export TRITON_CACHE_DIR="$root/cache/triton"
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$checkout/src"
export TOKENIZERS_PARALLELISM=false

: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
python="$root/venv/bin/python"
checkpoint="$root/checkpoints/prediction-group-7-complete"
test -x "$python"
test -s "$checkpoint/READY"
test -s "$root/data/evaluation/prepared.json"
exec > >(tee -a "$root/logs/evaluation-worker.log") 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv
"$python" -m occ_distill --comet verify-environment
"$python" -m occ_distill --comet evaluate --checkpoint "$checkpoint" --suites tiny,ruler
"$python" -m occ_distill --comet latency --checkpoint "$checkpoint" --non-agent
