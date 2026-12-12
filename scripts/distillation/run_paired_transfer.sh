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
case "$#" in
    0) profile="$checkout/configs/distillation/paired_transfer.json" ;;
    1) [[ "$1" == wrr_transfer || "$1" == core_transfer || "$1" == compiled_transfer || "$1" == compiled_all || "$1" == vocab_transfer || "${1-}" == shared_vocab || "$1" == partition_transfer || "$1" == partition_all || "$1" == lowbit_transfer || "$1" == lowbit_all || "$1" == shared_transfer || "$1" == trace_transfer || "$1" == matched_coverage || "$1" == prefix_coverage || "$1" == cache_trial || "$1" == cache_replay || "$1" == cache_grouped || "${1-}" == cache_batched || "${1-}" == full_w6 || "${1-}" == joint_six || "${1-}" == shared_runtime || "${1-}" == matched_final || "${1-}" == w8_attribution || "${1-}" == shared_split || "${1-}" == shared_split_vocab ]] || exit 2
       profile="$checkout/configs/distillation/$1.json" ;;
    *) exit 2 ;;
esac
for path in "$series" "$checkout" "$source_root" "$profile" "$root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
[[ ! -e "$root" && ! -L "$root" ]]
test -s "$profile"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_ARCHITECTURE=paired_transfer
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
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 4294967296 ]]
mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs/evaluation}
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
df -B1 --output=avail,size "$series"
cp -- "$source_root/runs/model-path.txt" "$root/runs/model-path.txt"
model=$(realpath -e "$(cat "$root/runs/model-path.txt")")
case "$model" in "$allowed"/*) ;; *) exit 2 ;; esac
for entry in data/test.jsonl data/evaluation tinyBenchmarks.pkl; do
    actual=$(realpath -e "$source_root/$entry")
    case "$actual" in "$allowed"/*) ;; *) exit 2 ;; esac
    ln -sT -- "$actual" "$root/$entry"
done
cp -- "$profile" "$root/runs/probe-config.json"
if [[ "${1-}" == lowbit_transfer || "${1-}" == lowbit_all || "${1-}" == shared_transfer ]]; then
    "$python" -m occ_distill.evaluation.lowbit_calibration --profile "$profile"
    test -s "$root/runs/activation-stats.json"
fi
"$python" -m occ_distill.evaluation.transfer_suite --profile "$profile"
test -s "$root/runs/probe-results.json"
"$python" "$checkout/scripts/distillation/wrr_quality_gate.py" "$root/runs/evaluation" --paired-profile "$profile"
test -s "$root/runs/probe-contrasts.json"
if [[ "${1-}" == prefix_coverage ]]; then
    test -s "$root/runs/prefix-check.json"
    for variant in bounded kv8; do
        "$python" -m occ_distill.evaluation.prefix_probe --profile "$profile" --variant "$variant"
        test -s "$root/runs/prefix-$variant.json"
    done
    test -s "$root/runs/prefix-results.json"
fi
if [[ "${1-}" == core_transfer || "${1-}" == compiled_transfer || "${1-}" == compiled_all || "${1-}" == vocab_transfer || "${1-}" == shared_vocab || "${1-}" == partition_transfer || "${1-}" == partition_all || "${1-}" == lowbit_transfer || "${1-}" == lowbit_all || "${1-}" == shared_transfer || "${1-}" == cache_trial || "${1-}" == cache_replay || "${1-}" == cache_grouped || "${1-}" == cache_batched || "${1-}" == full_w6 || "${1-}" == joint_six || "${1-}" == shared_runtime || "${1-}" == matched_final || "${1-}" == w8_attribution || "${1-}" == shared_split || "${1-}" == shared_split_vocab ]]; then
    timing_models=(Loop Packed)
    if [[ "${1-}" != core_transfer ]]; then timing_models=(OCC Loop Packed); fi
    if [[ "${1-}" == cache_trial || "${1-}" == cache_grouped || "${1-}" == cache_batched || "${1-}" == full_w6 || "${1-}" == joint_six || "${1-}" == shared_runtime || "${1-}" == matched_final || "${1-}" == cache_replay ]]; then timing_models=(OCC Loop Tuned Packed); fi
    if [[ "${1-}" == w8_attribution ]]; then timing_models=(OCC Direct Packed); fi
    for model_name in "${timing_models[@]}"; do
        "$python" -m occ_distill.evaluation.core_latency --profile "$profile" --variant "$model_name"
        test -s "$root/runs/throughput-$model_name.json"
    done
fi
(
    cd "$root"
    find runs -type f \( -name '*.json' -o -name '*.jsonl' \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified paired transfer benchmarks"
)
