#!/usr/bin/env bash
set -euo pipefail

series=$(realpath -e -- "${OCC_DISTILL_WORKDIR:?}")
allowed=$(realpath -e -- "${OCC_ALLOWED_ROOT:?}")
checkout=$(pwd -P)
checkpoint=$(realpath -e -- "${1:?Pass the selected WRR checkpoint}")
out=$(realpath -m -- "${2:?Pass a new results directory}")
source_root="$series/tri6_lag"
for path in "$series" "$checkout" "$checkpoint" "$out" "$source_root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
done
[[ "$(realpath -e "$source_root")" == "$source_root" ]]
test -s "$checkpoint/READY"
test ! -e "$out"
: "${COMET_API_KEY:?Missing private Comet credential}"
[[ -n "${COMET_WORKSPACE:-}" && "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
python="$source_root/venv/bin/python"
export OCC_DISTILL_CONFIG_DIR="$source_root/config"
export PYTHONPATH="$checkout/src"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

"$python" - "$checkpoint" <<'PY'
import json
import sys
from pathlib import Path
from occ_distill.runtime.io import sha256

path = Path(sys.argv[1])
selection = json.loads((path / "channel-selection.json").read_text())
manifest = json.loads((path / "manifest.json").read_text())
if selection.get("variant") != "wrr" or len(selection.get("active_groups", [])) < 4:
    raise ValueError("A WRR checkpoint with at least four active groups is required")
if sha256(path / "training.pt") != manifest["training_sha256"]:
    raise ValueError("Checkpoint SHA256 mismatch")
PY

mkdir "$out"
exec > >(tee "$out/worker.log") 2>&1
for reads in 2 1; do
    export OCC_DISTILL_WORKDIR="$out/reads-$reads"
    mkdir -p "$OCC_DISTILL_WORKDIR"/{data,runs/evaluation}
    for entry in test.jsonl evaluation; do
        ln -sT -- "$source_root/data/$entry" "$OCC_DISTILL_WORKDIR/data/$entry"
    done
    ln -sT -- "$source_root/tinyBenchmarks.pkl" "$OCC_DISTILL_WORKDIR/tinyBenchmarks.pkl"
    cp -- "$source_root/runs/model-path.txt" "$OCC_DISTILL_WORKDIR/runs/model-path.txt"
    if [[ "$reads" == 1 ]]; then
        cp -a -- "$out/reads-2/runs/evaluation/OCC" "$OCC_DISTILL_WORKDIR/runs/evaluation/OCC"
    fi
    "$python" -m occ_distill --comet evaluate --checkpoint "$checkpoint" \
        --models OCC,Full --suites tiny,ruler --wrr-extra-reads "$reads"
    gate_rc=0
    "$python" scripts/distillation/wrr_quality_gate.py "$OCC_DISTILL_WORKDIR/runs/evaluation" \
        > "$OCC_DISTILL_WORKDIR/runs/quality-gate.json" || gate_rc=$?
    [[ "$gate_rc" == 0 || "$gate_rc" == 1 ]]
    "$python" -c 'import json,sys; json.load(open(sys.argv[1]))' \
        "$OCC_DISTILL_WORKDIR/runs/quality-gate.json"
    "$python" -m occ_distill --comet latency --checkpoint "$checkpoint" --models OCC,Full \
        --non-agent --max-batch 8 --wrr-extra-reads "$reads"
done

(
    cd "$out"
    find reads-1 reads-2 -type f -name '*.json' -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
    sha256sum -c SHA256SUMS
)
