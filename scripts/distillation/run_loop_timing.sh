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
profile="$checkout/configs/distillation/loop_timing.json"
for path in "$series" "$checkout" "$source_root" "$corpus" "$profile" "$root"; do
    case "$path" in "$allowed"/*) ;; *) exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
[[ ! -e "$root" && ! -L "$root" ]]
test -s "$profile"
python="$source_root/venv/bin/python"
test -x "$python"
export OCC_DISTILL_ARCHITECTURE=loop_delta_timing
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
parent="$series/annekov_sid_noise_test_5"
[[ "$(realpath -e "$parent")" == "$parent" && -s "$parent/SHA256SUMS" ]]
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 4294967296 ]]
mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs/evaluation}
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
df -B1 --output=avail,size "$series"
for entry in data/test.jsonl data/evaluation tinyBenchmarks.pkl; do
    actual=$(realpath -e "$source_root/$entry")
    case "$actual" in "$allowed"/*) ;; *) exit 2 ;; esac
    ln -sT -- "$actual" "$root/$entry"
done
cp -- "$source_root/runs/model-path.txt" "$root/runs/model-path.txt"
model=$(realpath -e "$(cat "$root/runs/model-path.txt")")
case "$model" in "$allowed"/*) ;; *) exit 2 ;; esac
cp -- "$profile" "$root/runs/loop-timing-profile.json"
"$python" - "$parent" "$profile" "$model" "$corpus" <<'PY'
import sys,json
from pathlib import Path
from occ_distill.runtime.io import sha256
from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
parent,profile,model,corpus=map(Path,sys.argv[1:])
cfg=json.loads(profile.read_text())
assert sha256(corpus/"manifest.json")==cfg['manifest_sha256']
source_identity(model,cfg)
verify_evaluation_files(cfg)
for name,digest in cfg['pinned'].items():
    path=parent/name
    if path.resolve()!=path or not path.is_relative_to(parent) or sha256(path)!=digest:
        raise ValueError(f'Unverified input {name}')
print("Pinned training checkpoint, suite scores, data and prior timing verified")
PY
# The prior scores are inputs only. All timing, provenance and logs go into the fresh directory.
for label in OCC Full; do
    old="$parent/runs/evaluation/$label"
    [[ "$(realpath -e "$old")" == "$old" ]]
    ln -sT -- "$old" "$root/runs/evaluation/$label"
done
check="$checkout/scripts/distillation/verify_loop_run.py"
checkpoint=$("$python" "$check" "$parent" --stage checkpoint)
[[ "$(realpath -e "$checkpoint")" == "$parent/checkpoints/candidate-256" ]]
# Run in fresh processes. No workspace cleanup in the measured model processes.
for mode in fresh reuse; do
    "$python" -m occ_distill.evaluation.workspace_probe --mode "$mode" \
        --output "$root/runs/workspace-$mode.json"
done
for model in OCC Full; do
    OCC_LATENCY_MODEL="$model" "$python" -m occ_distill --comet latency \
        --checkpoint "$checkpoint" --models "$model" --non-agent --max-batch 32 --repeats 3
done
"$python" - "$root" "$parent" <<'PY'
import sys,json
from pathlib import Path
sys.path.insert(0,"scripts/distillation")
from verify_loop_run import verify_latency
from occ_distill.runtime.io import atomic_json
root,parent=map(Path,sys.argv[1:])
def load(p):
    return json.loads((p/"runs/evaluation/latency.json").read_text())
new,old=load(root),load(parent)
verify_latency(new,[1,8,32])
assert new["protocol"]["graph_stream"]=="reuse_per_device_thread"
a,b=[json.loads((root/f"runs/workspace-{mode}.json").read_text()) for mode in ("fresh","reuse")]
assert a["gpu"]==b["gpu"] and a["pytorch"]==b["pytorch"]==new["protocol"]["pytorch"]
assert (a["reuse"],b["reuse"])==(False,True) and len(a["captures"])==8
assert [(v["batch"],v["sha256"]) for v in a["captures"]]==[(v["batch"],v["sha256"]) for v in b["captures"]]
def rows(data):
    return {(r["model"],r["batch"],r["prompt_tokens"]):r["prompt_sha256"] for r in data["rows"]}
assert rows(new)==rows(old)
for label in ("OCC","Full"):
    for metric in ("weights_and_buffers_unique_storage_bytes","integer_offset_bytes"):
        assert old["model_memory"][label][metric]==new["model_memory"][label][metric]
atomic_json(root/"runs/latency-audit.json",dict(matches_previous_prompts=True,variants=2,
    new_rows=len(new["rows"]),stability=len(new["stability"]),scenario_isolation=new["protocol"]["scenario_isolation"]))
PY
(
    cd "$root"
    find runs -type f \( -name '*.json' -o -name '*.jsonl' \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified isolated scenarios, latency and checkpoint SHA256"
)
