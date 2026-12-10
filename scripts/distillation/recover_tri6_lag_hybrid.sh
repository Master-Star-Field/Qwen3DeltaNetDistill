#!/usr/bin/env bash
set -euo pipefail

series=$(realpath -- "${OCC_DISTILL_WORKDIR:?Artifact series directory is required}")
checkout=$(pwd -P)
allowed=$(realpath -- "${OCC_ALLOWED_ROOT:?Set the approved experiment root}")
[[ "$allowed" != / ]]
for path in "$series" "$checkout"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
done
source_root="$series/tri6_lag"
root="$series/tri6_lag-hybrid-3467"
resume_args=()
if [[ -n "${OCC_DISTILL_RUN_NAME:-}" ]]; then
    [[ "$OCC_DISTILL_RUN_NAME" =~ ^annekov_sid_noise_test_[0-9]+$ ]]
    parent="$root"
    root="$series/$OCC_DISTILL_RUN_NAME"
    [[ "$(realpath -e "$parent")" == "$parent" ]]
    [[ ! -e "$root" && ! -L "$root" ]]
    export OCC_DISTILL_ARCHITECTURE=tri6_lag
    resume_args=(--resume-sequential)
fi
for path in "$source_root" "$root"; do
    [[ "$(realpath -m "$path")" == "$path" ]]
done
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
checkpoint="$source_root/checkpoints/prediction-group-7-complete"
if (( ${#resume_args[@]} )); then
    for stage in assembled sequential; do
        directory="$parent/checkpoints/$stage"
        [[ "$(realpath -e "$directory")" == "$directory" ]]
        test -s "$directory/READY"
        (
            cd "$directory"
            digest=$(sed -n 's/.*"training_sha256": "\([[:xdigit:]]\{64\}\)".*/\1/p' manifest.json)
            printf '%s  training.pt\n' "$digest" | sha256sum -c -
        )
    done
    mkdir "$root"
    mkdir "$root/checkpoints" "$root/runs"
    cp -al -- "$parent/checkpoints/"{assembled,sequential} "$root/checkpoints/"
    cp -- "$parent/runs/network-profile.json" "$root/runs/parent-network-profile.json"
    checkpoint="$root/checkpoints/sequential"
fi
test -s "$checkpoint/READY"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export HF_HOME="$source_root/hf"
export TRITON_CACHE_DIR="$root/cache/triton"
export XDG_CACHE_HOME="$root/cache"
export TMPDIR="$root/tmp"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$checkout/src"
export TOKENIZERS_PARALLELISM=false

bind_inputs() {
    local target=$1 entry
    mkdir -p "$target/runs" "$target/logs" "$target/data"
    for entry in train.jsonl validation.jsonl test.jsonl evaluation; do
        ln -sT -- "$source_root/data/$entry" "$target/data/$entry" 2>/dev/null ||
            [[ "$(realpath "$target/data/$entry")" == "$(realpath "$source_root/data/$entry")" ]]
    done
    ln -sT -- "$source_root/tinyBenchmarks.pkl" "$target/tinyBenchmarks.pkl" 2>/dev/null ||
        [[ "$(realpath "$target/tinyBenchmarks.pkl")" == "$(realpath "$source_root/tinyBenchmarks.pkl")" ]]
    cp -- "$source_root/runs/model-path.txt" "$target/runs/model-path.txt"
}

mkdir -p "$TMPDIR" "$root/logs"
exec > >(tee -a "$root/logs/worker.log") 2>&1
bind_inputs "$root"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
export OCC_DISTILL_WORKDIR="$root"
"$python" -m occ_distill --comet recover-network --checkpoint "$checkpoint"     --profile "$checkout/configs/distillation/network_recovery_hybrid.json" "${resume_args[@]}"

for stage in assembled sequential pairwise global; do
    stage_checkpoint="$root/checkpoints/$stage"
    test -s "$stage_checkpoint/READY"
    target="$root/evaluations/$stage"
    bind_inputs "$target"
    export OCC_DISTILL_WORKDIR="$target"
    if [[ "$stage" != assembled ]]; then
        mkdir -p "$target/runs/evaluation"
        cp -an "$root/evaluations/assembled/runs/evaluation/OCC" "$target/runs/evaluation/"
    fi
    "$python" -m occ_distill --comet evaluate         --checkpoint "$stage_checkpoint" --models OCC,Full --suites tiny,ruler
done
"$python" scripts/distillation/network_comparison.py "$root" --without-direct
"$python" -m occ_distill --comet latency     --checkpoint "$root/checkpoints/global" --models OCC,Full --non-agent --max-batch 8

(
    cd "$root"
    find runs checkpoints evaluations -type f \( -name '*.json' -o -name training.pt \) -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum benchmark-comparison.md >> SHA256SUMS
    sha256sum -c SHA256SUMS
)
