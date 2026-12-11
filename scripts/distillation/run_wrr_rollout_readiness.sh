#!/usr/bin/env bash
set -euo pipefail

series=$(realpath -e -- "${OCC_DISTILL_WORKDIR:?}")
allowed=$(realpath -e -- "${OCC_ALLOWED_ROOT:?}")
checkout=$(pwd -P)
for path in "$series" "$checkout"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
done
source_root="$series/tri6_lag"
pilot="$series/annekov_sid_noise_test_3"
out="$series/wrr-rollout-readiness"
for path in "$source_root" "$pilot" "$out"; do
    [[ "$(realpath -m "$path")" == "$path" ]]
done
candidate="$pilot/checkpoints/global-candidate-454"
test -s "$candidate/READY"
test -s "$pilot/checkpoints/assembled/READY"
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
python="$source_root/venv/bin/python"
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export PYTHONPATH="$checkout/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

mkdir -p "$out"
exec > >(tee -a "$out/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
for stage in occ assembled global-candidate-454; do
    export OCC_DISTILL_WORKDIR="$out/$stage"
    if [[ -s "$OCC_DISTILL_WORKDIR/SHA256SUMS" ]]; then
        (cd "$OCC_DISTILL_WORKDIR" && sha256sum -c SHA256SUMS)
        continue
    fi
    if [[ -e "$OCC_DISTILL_WORKDIR" ]]; then
        archive=$(mktemp -d -- "$out/$stage-interrupted.XXXXXX")
        mv -T -- "$OCC_DISTILL_WORKDIR" "$archive"
    fi
    mkdir -p "$OCC_DISTILL_WORKDIR/runs"
    cp -- "$source_root/runs/model-path.txt" "$OCC_DISTILL_WORKDIR/runs/model-path.txt"
    args=(--occ)
    if [[ "$stage" != occ ]]; then
        digest=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["training_sha256"])' \
            "$pilot/checkpoints/$stage/manifest.json")
        printf '%s  %s\n' "$digest" "$pilot/checkpoints/$stage/training.pt" | sha256sum -c
        args=(--checkpoint "$pilot/checkpoints/$stage")
    fi
    "$python" scripts/distillation/wrr_rollout_readiness.py \
        "${args[@]}" \
        --output "$OCC_DISTILL_WORKDIR/rollouts.jsonl"
    (
        cd "$OCC_DISTILL_WORKDIR"
        sha256sum rollouts.jsonl runs/comet-rollout-readiness.json > SHA256SUMS
        sha256sum -c SHA256SUMS
    )
done
