#!/usr/bin/env bash
set -euo pipefail

series=$(realpath -e -- "$OCC_DISTILL_WORKDIR")
checkout=$(pwd -P)
allowed=$(realpath -e -- "$OCC_ALLOWED_ROOT")
name=$OCC_DISTILL_RUN_NAME
[[ "$allowed" != / && "$name" =~ ^annekov_sid_noise_test_[0-9]+$ ]]
[[ -n "$COMET_API_KEY" && -n "$COMET_WORKSPACE" ]]
[[ "$COMET_PROJECT_NAME" == distill && "$COMET_MODE" == online ]]
root="$series/$name"
source_root="$series/tri6_lag"
corpus="$series/loop-guarded-8435b72825de"
profile="$checkout/configs/distillation/memory_variants.json"
for path in "$series" "$checkout" "$source_root" "$corpus" "$profile" "$root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
[[ ! -e "$root" && ! -L "$root" ]]
test -s "$profile"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_ARCHITECTURE=memory_variants
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export HF_HOME="$source_root/hf"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$root/cache/triton"
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$checkout/src"
export TOKENIZERS_PARALLELISM=false
export OCC_DISTILL_WORKDIR="$root"
[[ $# -eq 0 ]]
[[ "$name" == annekov_sid_noise_test_94 ]]
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 32212254720 ]]
mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs,checkpoints}
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
df -B1 --output=avail,size "$series"
for entry in train.jsonl validation.jsonl manifest.json; do
    [[ "$(realpath -e "$corpus/$entry")" == "$corpus/$entry" ]]
    ln -sT -- "$corpus/$entry" "$root/data/$entry"
done
for entry in data/test.jsonl data/evaluation tinyBenchmarks.pkl; do
    actual=$(realpath -e "$source_root/$entry")
    case "$actual" in "$allowed"/*) ;; *) exit 2 ;; esac
    ln -sT -- "$actual" "$root/$entry"
done
cp -- "$source_root/runs/model-path.txt" "$root/runs/model-path.txt"
model=$(realpath -e "$(cat "$root/runs/model-path.txt")")
case "$model" in "$allowed"/*) ;; *) exit 2 ;; esac
"$python" -m occ_distill.training.memory_variants --profile "$profile"
test -s "$root/runs/probe-results.json"
(
    cd "$root"
    find runs checkpoints -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.pt' -o -name '*.safetensors' -o -name READY \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified memory_variants and local SHA256"
)
