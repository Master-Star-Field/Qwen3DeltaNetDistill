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
corpus="$series/loop-guarded-a415875bfa96"
case "$#" in
    0) profile="$checkout/configs/distillation/wrr_grpo.json" ;;
    1) [[ "$1" == wrr_branch || "$1" == wrr_warm ]] || exit 2
       profile="$checkout/configs/distillation/$1.json" ;;
    *) exit 2 ;;
esac
for path in "$series" "$checkout" "$source_root" "$corpus" "$profile" "$root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
[[ ! -e "$root" && ! -L "$root" ]]
test -s "$profile"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_ARCHITECTURE=wrr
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
parent="$series/annekov_sid_noise_test_3/checkpoints/global-candidate-454"
[[ "$(realpath -e "$parent")" == "$parent" && -s "$parent/READY" ]]
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 8589934592 ]]
mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs,checkpoints}
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
df -B1 --output=avail,size "$series"
for entry in train.jsonl validation.jsonl policy.jsonl policy_dev.jsonl manifest.json; do
    [[ "$(realpath -e "$corpus/$entry")" == "$corpus/$entry" ]]
    ln -sT -- "$corpus/$entry" "$root/data/$entry"
done
test "$(realpath -e "$source_root/data/evaluation")" = "$source_root/data/evaluation"
ln -sT -- "$source_root/data/evaluation" "$root/data/evaluation"
cp -- "$source_root/runs/model-path.txt" "$root/runs/model-path.txt"
model=$(realpath -e "$(cat "$root/runs/model-path.txt")")
case "$model" in "$allowed"/*) ;; *) exit 2 ;; esac
cp -- "$corpus/manifest.json" "$root/runs/guarded-corpus.json"
if [[ "${1:-}" == wrr_warm ]]; then
    [[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 15032385536 ]]
    cp -- "$profile" "$root/runs/warm-config.json"
    "$python" -m occ_distill.training.policy_warmup --profile "$profile" --checkpoint "$parent"
    parent="$root/checkpoints/warmup"
    profile="$root/runs/rl-config.json"
    test -s "$parent/READY"
    test -s "$profile"
else
    cp -- "$profile" "$root/runs/rl-config.json"
fi
"$python" -m occ_distill.training.policy_probe --profile "$profile" --checkpoint "$parent"
test -s "$root/checkpoints/grpo/READY"
"$python" "$checkout/scripts/distillation/verify_policy_probe.py" "$root"
(
    cd "$root"
    find runs checkpoints recovery -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.pt' \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified policy training, paired diagnostics and checkpoint SHA256"
)
