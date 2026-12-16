#!/usr/bin/env bash
set -euo pipefail

series=$(realpath -e -- "${OCC_DISTILL_WORKDIR:?}")
allowed=$(realpath -e -- "${OCC_ALLOWED_ROOT:?}")
checkout=$(pwd -P)
source_root="$series/tri6_lag"
prior="$series/annekov_sid_noise_test_2"
checkpoint="$prior/checkpoints/global"
source_eval="$prior/evaluations/global/runs/evaluation"
out="$series/wrr-vram-reproduction"
for path in "$series" "$checkout" "$source_root" "$checkpoint" "$source_eval" "$out"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
test -s "$checkpoint/READY"
test ! -e "$out"
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
python="$source_root/venv/bin/python"
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export PYTHONPATH="$checkout/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

gate_json=$("$python" scripts/distillation/wrr_quality_gate.py "$source_eval") || [[ $? == 1 ]]
printf '%s' "$gate_json" | "$python" -c 'import json,sys; assert len(json.load(sys.stdin)["rows"]) == 7'
"$python" - "$checkpoint" "$source_eval" "$source_root" <<'PY'
import json
import sys
from pathlib import Path
from occ_distill.runtime.io import sha256

checkpoint, source, root = map(Path, sys.argv[1:])
identity = json.loads((source / "provenance.json").read_text())["identity"]
if sha256(checkpoint / "training.pt") != identity["checkpoint_sha256"]:
    raise ValueError("Evaluation scores belong to a different checkpoint")
if sha256(root / "data/evaluation/prepared.json") != identity["prepared_sha256"]:
    raise ValueError("Evaluation inputs changed")
PY

mkdir "$out"
exec > >(tee "$out/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
for mode in shared-process isolated-process; do
    export OCC_DISTILL_WORKDIR="$out/$mode"
    mkdir -p "$OCC_DISTILL_WORKDIR"/{data,runs/evaluation}
    for entry in test.jsonl evaluation; do
        ln -sT -- "$source_root/data/$entry" "$OCC_DISTILL_WORKDIR/data/$entry"
    done
    cp -- "$source_root/runs/model-path.txt" "$OCC_DISTILL_WORKDIR/runs/model-path.txt"
    cp -a -- "$source_eval/"{OCC,Full} "$OCC_DISTILL_WORKDIR/runs/evaluation/"
    cp -- "$source_eval/provenance.json" "$OCC_DISTILL_WORKDIR/runs/source-evaluation-provenance.json"
    models=OCC,Full
    [[ "$mode" != isolated-process ]] || models=Full
    "$python" -m occ_distill --comet latency --checkpoint "$checkpoint" \
        --models "$models" --non-agent --max-batch 8 --repeats 3
done
(
    cd "$out"
    find shared-process isolated-process -type f -name '*.json' -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)
