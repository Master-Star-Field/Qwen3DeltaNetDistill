#!/usr/bin/env bash
set -euo pipefail

source_root=$(realpath -- "${OCC_DISTILL_WORKDIR:?Set the artifact series directory}/tri6_lag")
checkout=$(pwd -P)
allowed=$(realpath -- "${OCC_ALLOWED_ROOT:?Set the approved experiment root}")
[[ "$allowed" != / ]]
for path in "$source_root" "$checkout"; do
    case "$path" in
        "$allowed"/*) ;;
        *) echo "Unexpected resolved path: $path" >&2; exit 1 ;;
    esac
done
root="$(dirname "$source_root")/drop-groups"
[[ "$(realpath -- "$root")" == "$root" ]]
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
mkdir -p "$root"/{data,runs,logs,tmp,cache}
ln -sT -- "$source_root/data/evaluation" "$root/data/evaluation" 2>/dev/null ||
    [[ "$(realpath "$root/data/evaluation")" == "$source_root/data/evaluation" ]]
ln -sT -- "$source_root/tinyBenchmarks.pkl" "$root/tinyBenchmarks.pkl" 2>/dev/null ||
    [[ "$(realpath "$root/tinyBenchmarks.pkl")" == "$source_root/tinyBenchmarks.pkl" ]]
test -s "$root/tinyBenchmarks.pkl"
cp -- "$source_root/runs/model-path.txt" "$root/runs/model-path.txt"
export OCC_DISTILL_WORKDIR="$root"
export OCC_DISTILL_VARIANT=drop-groups
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export HF_HOME="$source_root/hf"
export TRITON_CACHE_DIR="$root/cache/triton"
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$checkout/src"
export TOKENIZERS_PARALLELISM=false

python="$source_root/venv/bin/python"
test -x "$python"
test -s "$root/data/evaluation/prepared.json"
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
"$python" -m occ_distill --comet evaluate --drop-group --suites tiny,ruler
(
    cd "$root/runs/evaluation"
    find . -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)
