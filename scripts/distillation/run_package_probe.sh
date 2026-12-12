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
profile="$checkout/configs/distillation/package_probe.json"
for path in "$series" "$checkout" "$source_root" "$profile" "$root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
[[ ! -e "$root" && ! -L "$root" ]]
test -s "$profile"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_ARCHITECTURE=loop_package_probe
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
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 12884901888 ]]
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
for phase in write load; do
    "$python" -m occ_distill.evaluation.package_probe --profile "$profile" --phase "$phase"
done
test -s "$root/deployment/READY"
stamp=$(cat "$root/deployment/READY")
[[ "$stamp" =~ ^[0-9a-f]{64}$ ]]
"$python" scripts/distillation/export_inference_source.py --folder "$root/inference"
cp -- "$root/inference/driver.json" "$root/runs/loader-kit.json"
PYTHONPATH="$root/inference/src" "$python" "$root/inference/scripts/distillation/generate_frozen.py" --folder "$root/deployment" \
    --manifest-sha256 "$stamp" --prompt $'<|im_start|>user\nA shelf holds 748 paper sheets. A colleague adds 193 sheets and removes 16 sheets. How many sheets are there now? Reply with only the final integer.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' \
    --max-new-tokens 64 --output "$root/runs/loader-example.json"
test -s "$root/runs/loader-example.json"
test -s "$root/runs/probe-results.json"
(
    cd "$root"
    find runs deployment -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.safetensors' -o -name 'READY' \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified byte-identical deployment and generated tokens"
)
