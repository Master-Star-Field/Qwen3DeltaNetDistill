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
run_name=${OCC_DISTILL_RUN_NAME:?Set the run name}
[[ "$run_name" =~ ^annekov_sid_noise_test_[0-9]+$ ]]
root="$series/$run_name"
[[ ! -e "$root" && ! -L "$root" ]]
export OCC_DISTILL_ARCHITECTURE=wrr
for path in "$source_root" "$root"; do
    [[ "$(realpath -m "$path")" == "$path" ]]
done
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
checkpoint=${1:-"$series/annekov_sid_noise_test_2/checkpoints/global"}
checkpoint=$(realpath -e -- "$checkpoint")
case "$checkpoint" in "$allowed"/*) ;; *) exit 2 ;; esac
test -s "$checkpoint/READY"
pilot=$(realpath -e -- "${2:-"$series/wrr-placement-screen/recovery-pilot-data"}")
case "$pilot" in "$allowed"/*) ;; *) exit 2 ;; esac
profile=$(realpath -e -- "${3:-"$checkout/configs/distillation/network_recovery_wrr_pilot.json"}")
case "$profile" in "$checkout"/configs/distillation/*) ;; *) exit 2 ;; esac
resume_args=()
if [[ -n "${4:-}" ]]; then
    pointer=$(realpath -e -- "$4")
    case "$pointer" in "$allowed"/*/recovery/latest.json) ;; *) exit 2 ;; esac
    resume_args=(--resume-global "$pointer")
fi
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
for split in train validation; do
    test -s "$pilot/$split.jsonl"
    ln -sfn -- "$pilot/$split.jsonl" "$root/data/$split.jsonl"
done
"$python" - "$pilot" <<'PYTHON'
import json
import sys
from pathlib import Path

from occ_distill.runtime.io import sha256

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
for split in ("train", "validation"):
    if sha256(root / f"{split}.jsonl") != manifest[split]["sha256"]:
        raise ValueError(f"{split} recovery data checksum mismatch")
PYTHON
cp -- "$pilot/manifest.json" "$root/runs/recovery-data-manifest.json"
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
export OCC_DISTILL_WORKDIR="$root"
"$python" -m occ_distill --comet recover-network --checkpoint "$checkpoint"     --profile "$profile" "${resume_args[@]}"

candidates=("$root/checkpoints/"global-candidate-*)
[[ ${#candidates[@]} == 1 && -s "${candidates[0]}/READY" ]]
for stage in assembled "${candidates[0]##*/}"; do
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
(
    cd "$root"
    find runs checkpoints evaluations -type f \( -name '*.json' -o -name training.pt \) -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)
