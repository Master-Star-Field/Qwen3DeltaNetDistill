#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$(pwd -P)
case "$root" in
  /home/jovyan/annenkov/tests/*) ;;
  *) printf 'Unexpected worker directory: %s\n' "$root" >&2; exit 1 ;;
esac
artifact_parent=$(realpath -e -- "$(dirname -- "$ARTIFACT_ROOT")")
case "$artifact_parent" in
  /home/jovyan/annenkov/tests/*) ;;
  *) printf 'Unexpected artifact parent: %s\n' "$artifact_parent" >&2; exit 1 ;;
esac
export PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/.hf"
export XDG_CACHE_HOME="$PWD/.cache"
export COMET_CACHE_DIR="$PWD/.comet"
export TMPDIR="$PWD/.tmp"
mkdir -p "$TMPDIR"
pip_source=()
if [[ -n ${OCC_WHEELHOUSE:-} ]]; then
  pip_source=(--no-index --find-links "$OCC_WHEELHOUSE")
fi
python -m pip --disable-pip-version-check install --no-cache-dir --target "$PWD/.deps" \
  "${pip_source[@]}" "numpy==1.26.4" "transformers==4.44.2" "comet-ml==3.49.11" \
  "huggingface-hub==0.25.2"
export PYTHONPATH="$PWD/src:$PWD/.deps"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
model_args=()
if [[ -n ${OCC_MODELS:-} ]]; then
  read -r -a models <<< "$OCC_MODELS"
  model_args=(--models "${models[@]}")
fi
python -u -m occ.evaluation.memory_experiment --comet --output "$ARTIFACT_ROOT" \
  --tasks $OCC_TASKS --steps "$OCC_STEPS" --seeds $OCC_SEEDS "${model_args[@]}"
