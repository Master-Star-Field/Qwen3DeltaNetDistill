#!/usr/bin/env bash
set -euo pipefail
trap 'echo "Elastic worker failed on line $LINENO (exit $?)" >&2' ERR

[[ $# -ge 1 && "$1" =~ ^(9[5-9]|10[0-5])$ ]]
number=$1
shift
attempt=1
check=0
for flag in "$@"; do
    case "$flag" in
        --retry) attempt=2 ;;
        --check-inputs) check=1 ;;
        *) echo "Unexpected elastic worker option" >&2; exit 2 ;;
    esac
done
series=$(realpath -e -- "$OCC_DISTILL_WORKDIR")
checkout=$(pwd -P)
allowed=$(realpath -e -- "$OCC_ALLOWED_ROOT")
name=$OCC_DISTILL_RUN_NAME
[[ "$name" == "annekov_sid_noise_test_$number" && "$allowed" != / ]]
root="$series/$name"
if [[ "$attempt" == 2 ]]; then
    root="$series/$name-r2"
fi
source_root="$series/tri6_lag"
corpus="$series/loop-guarded-b977816a512d"
profile="$checkout/configs/distillation/elastic_$number.json"
pointer="$source_root/runs/model-path.txt"
for path in "$series" "$checkout" "$source_root" "$corpus" "$profile" "$root" "$pointer"; do
    case "$path" in "$allowed"/*) ;; *) echo "Path outside allowed output tree" >&2; exit 2 ;; esac
    [[ "$(realpath -m "$path")" == "$path" ]]
done
if [[ -e "$root" || -L "$root" ]]; then
    echo "Refusing to reuse existing output directory for $name, attempt $attempt" >&2
    exit 2
fi
test -s "$profile"
test -s "$pointer"
python="$source_root/venv/bin/python"
test -x "$python"
# The immutable OCC snapshot is in the original series. Only this exact
# read-only input may be outside the retry directory. All outputs stay inside.
model=$(realpath -e "$(cat "$pointer")")
revision=$("$python" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["teacher_revision"])' "$profile")
[[ "$revision" =~ ^[0-9a-f]{40}$ ]]
project=$(dirname "$allowed")
expected="$project/artifacts/tri6_lag/hf/hub/models--occ-ai--OCC-4B/snapshots/$revision"
if [[ "$model" != "$expected" || ! -s "$model/config.json" || ! -s "$model/model.safetensors.index.json" ]]; then
    echo "OCC snapshot missing or outside the pinned teacher revision" >&2
    exit 2
fi
echo "OCC teacher snapshot validated at revision $revision"
for entry in train.jsonl validation.jsonl manifest.json; do
    [[ "$(realpath -e "$corpus/$entry")" == "$corpus/$entry" && -s "$corpus/$entry" ]]
done
for entry in data/test.jsonl data/evaluation tinyBenchmarks.pkl; do
    actual=$(realpath -e "$source_root/$entry")
    case "$actual" in "$allowed"/*) ;; *) echo "Unapproved evaluation path" >&2; exit 2 ;; esac
done
if [[ "$check" == 1 ]]; then
    echo "Preflight passed for $name, attempt $attempt, output $(basename "$root")"
    exit 0
fi
[[ -n "$COMET_API_KEY" && -n "$COMET_WORKSPACE" ]]
[[ "$COMET_PROJECT_NAME" == distill && "$COMET_MODE" == online ]]
export OCC_DISTILL_ARCHITECTURE="elastic_$number"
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
[[ "$(df -B1 --output=avail "$series" | tail -1)" -gt 34359738368 ]]
mkdir -- "$root"
mkdir -p "$TMPDIR" "$root"/{logs,data,runs,checkpoints}
exec > >(tee -a "$root/logs/worker.log") 2>&1
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
df -B1 --output=avail,size "$series"
for entry in train.jsonl validation.jsonl manifest.json; do
    ln -sT -- "$corpus/$entry" "$root/data/$entry"
done
for entry in data/test.jsonl data/evaluation tinyBenchmarks.pkl; do
    actual=$(realpath -e "$source_root/$entry")
    case "$actual" in "$allowed"/*) ;; *) exit 2 ;; esac
    ln -sT -- "$actual" "$root/$entry"
done
printf '%s\n' "$model" > "$root/runs/model-path.txt"
echo "Starting $name, attempt $attempt, teacher $revision"
"$python" -m occ_distill.training.elastic_suite --profile "$profile" --attempt "$attempt"
test -s "$root/runs/probe-results.json"
test -n "$(find "$root/checkpoints" -maxdepth 2 -name READY -print -quit)"
(
    cd "$root"
    find runs checkpoints -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.pt' -o -name '*.safetensors' -o -name READY \) \
        -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.partial
    sha256sum --quiet -c SHA256SUMS.partial
    mv -T SHA256SUMS.partial SHA256SUMS
    echo "Complete: verified elastic_suite and local SHA256"
)
