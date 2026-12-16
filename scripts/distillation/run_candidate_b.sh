#!/usr/bin/env bash
# Run *inside* an approved worker. This script never submits or waits for a job.
set -euo pipefail
umask 077
variant=()
name=annekov_sid_noise_test_106
if [[ ${1:-} == --b-plus ]]; then
    shift
    variant=(--b-plus)
    name=annekov_sid_noise_test_107
elif [[ ${1:-} == --b-rank ]]; then
    shift
    variant=(--b-rank)
    name=annekov_sid_noise_test_108
fi
case "$#|$* " in
    "0| ") set -- --check-inputs ;;
    "1|--check-inputs "|"1|--execute "|"1|--resume "|"1|--train-only "|"1|--evaluate ") ;;
    *) echo "Select a single candidate B action" >&2; exit 2 ;;
esac

[[ "$OCC_DISTILL_RUN_NAME" == "$name" ]]
allowed=$(realpath -e -- "$OCC_ALLOWED_ROOT")
series=$(realpath -e -- "$OCC_DISTILL_WORKDIR")
checkout=$(pwd -P)
[[ "$allowed" != / && "$series" == "$allowed/"* && "$checkout" == "$allowed/"* ]]
[[ "$OCC_ALLOWED_ROOT" == "$allowed" && "$OCC_DISTILL_WORKDIR" == "$series" ]]
base="$series/tri6_lag"
python="$base/venv/bin/python"
[[ -x "$python" && -s "$checkout/source-manifest.json" && -s "$checkout/release.sha256" ]]
root="$series/$name"
export OCC_B_SERIES="$series"
export OCC_DISTILL_WORKDIR="$root"
export OCC_DISTILL_CONFIG_DIR="$checkout/configs/distillation"
export OCC_DISTILL_ARCHITECTURE=wide_step_lora_b
export HF_HOME="$base/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$checkout/src" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
unset COMET_EXISTING_EXPERIMENT_KEY COMET_EXPERIMENT_KEY
if [[ "$1" != --check-inputs ]]; then
    [[ -n "$COMET_API_KEY" && -n "$COMET_WORKSPACE" && -n "$OCC_B_GRANT" ]]
    [[ "$COMET_PROJECT_NAME" == distill && "$COMET_MODE" == online ]]
    export TMPDIR="$root/tmp" TRITON_CACHE_DIR="$root/cache/triton" XDG_CACHE_HOME="$root/cache"
fi
exec "$python" -m occ_distill.candidate_b.worker "${variant[@]}" "$1"
