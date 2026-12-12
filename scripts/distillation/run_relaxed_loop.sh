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
case "${OCC_LOOP_PROFILE:-relaxed_loop_delta}" in
    relaxed_loop_delta|loop_all) profile="$checkout/configs/distillation/${OCC_LOOP_PROFILE:-relaxed_loop_delta}.json" ;;
    loop_full)
        profile="$checkout/configs/distillation/loop_full.json"
        corpus="$series/loop-guarded-b977816a512d"
        ;;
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
export OCC_DISTILL_ARCHITECTURE=loop_delta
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
resume=()
if [[ $# -gt 0 ]]; then
    pointer=$(realpath -e -- "$1")
    case "$pointer" in "$series"/annekov_sid_noise_test_*/recovery/latest.json) ;; *) exit 2 ;; esac
    resume=(--resume "$pointer")
fi

mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs}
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
cp -- "$corpus/manifest.json" "$root/runs/guarded-corpus.json"
cp -- "$profile" "$root/runs/loop-config.json"
"$python" -m occ_distill --comet distill-loop --profile "$profile" "${resume[@]}"
check="$checkout/scripts/distillation/verify_loop_run.py"
checkpoint=$("$python" "$check" "$root" --stage checkpoint)
test -s "$checkpoint/READY"

"$python" -m occ_distill --comet evaluate --checkpoint "$checkpoint" \
    --models OCC,Full --suites tiny,ruler
"$python" "$check" "$root" --stage quality
for model in OCC Full; do
    OCC_LATENCY_MODEL="$model" "$python" -m occ_distill --comet latency \
        --checkpoint "$checkpoint" --models "$model" --non-agent --max-batch 32 --repeats 3
done
"$python" "$check" "$root" --stage latency
(
    cd "$root"
    find runs checkpoints recovery -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.pt' \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified training, evaluation, latency and checkpoint SHA256"
)
