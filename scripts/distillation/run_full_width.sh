#!/usr/bin/env bash
set -euo pipefail

variant=${OCC_DISTILL_VARIANT:?Set the variant for this job}
case "$variant" in
    sparse6|tri6|tri_stackbytes|wrr|ww|wwr|sparse_lag|tri6_lag|tri3) ;;
    *) echo "Invalid single-block variant: $variant" >&2; exit 1 ;;
esac
root=$(realpath -m -- "${OCC_DISTILL_WORKDIR:?Set the absolute series directory}/$variant")
checkout=$(pwd -P)
allowed=$(realpath -- "${OCC_ALLOWED_ROOT:?Set the approved experiment root}")
[[ "$allowed" != / ]]
for path in "$root" "$checkout"; do
    case "$path" in
        "$allowed"/*) ;;
        *) echo "Unexpected resolved path: $path" >&2; exit 1 ;;
    esac
done
export OCC_DISTILL_WORKDIR="$root"
export HF_HOME="$root/hf"
export UV_CACHE_DIR="${OCC_DISTILL_SHARED_UV_CACHE:-$root/cache/uv}"
UV_CACHE_DIR=$(realpath -m -- "$UV_CACHE_DIR")
case "$UV_CACHE_DIR" in
    "$allowed"/*) ;;
    *) echo "Unexpected uv cache path: $UV_CACHE_DIR" >&2; exit 1 ;;
esac
export UV_PYTHON_INSTALL_DIR="$root/python"
export XDG_CACHE_HOME="$root/cache"
export TRITON_CACHE_DIR="$root/cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/torchinductor"
export TMPDIR="$root/tmp"
export OCC_DISTILL_VENV="$root/venv"
export OCC_DISTILL_CONFIG_DIR="$root/config"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

: "${COMET_API_KEY:?Missing private Comet credential}" "${COMET_WORKSPACE:?Missing private Comet workspace}"
[[ "${COMET_PROJECT_NAME:-}" == distill && "${COMET_MODE:-}" == online ]]
mkdir -p "$TMPDIR" "$root/logs"
exec > >(tee -a "$root/logs/worker.log") 2>&1
if ! command -v uv >/dev/null; then
    curl -fsSL https://astral.sh/uv/install.sh -o "$TMPDIR/uv-install.sh"
    UV_UNMANAGED_INSTALL="$root/bin" sh "$TMPDIR/uv-install.sh"
    export PATH="$root/bin:$PATH"
fi
git --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
IFS=, read -r gpu_name gpu_memory < <(
    nvidia-smi --id=0 --query-gpu=name,memory.total --format=csv,noheader,nounits
)
case "$gpu_name" in
    *A100*) gpu_profile=a100-80gb ;;
    *H100*) gpu_profile=h100-80gb ;;
    *) echo "Unsupported GPU: $gpu_name" >&2; exit 1 ;;
esac
if (( gpu_memory < 75000 )); then
    echo "The selected GPU profile requires an 80 GB card; found $gpu_memory MiB" >&2
    exit 1
fi
df -h "$root"

mkdir -p "$OCC_DISTILL_CONFIG_DIR"
variant_python="${OCC_DISTILL_VENV}/bin/python"
if [[ ! -x "$variant_python" ]]; then
    uv venv --python 3.12.13 --seed "$OCC_DISTILL_VENV"
fi
# Both supported 80 GB GPUs use the same execution settings. Keep the
# recorded profile on retry; verify-environment records the actual device.
if [[ -f "$OCC_DISTILL_CONFIG_DIR/training.json" ]]; then
    gpu_profile=$("$variant_python" - "$OCC_DISTILL_CONFIG_DIR/training.json" <<'PYGPU'
import json
import sys
from pathlib import Path

protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
profiles = {"A100 80 GB": "a100-80gb", "H100 80 GB": "h100-80gb"}
print(profiles[protocol["execution"]["gpu"]])
PYGPU
    )
fi
"$variant_python" scripts/distillation/resolve_variant.py "$variant" "$OCC_DISTILL_CONFIG_DIR" --gpu-profile "$gpu_profile"
bash scripts/distillation/install.sh
python="$variant_python"
"$python" -m occ_distill --comet verify-environment
"$python" - <<'PY'
import os
import json
from pathlib import Path
from urllib.parse import urlparse

path = Path(os.environ["OCC_DISTILL_WORKDIR"]) / "runs/comet-verify-environment.json"
url = json.loads(path.read_text())["url"]
expected = [os.environ["COMET_WORKSPACE"].lower(), "distill"]
if urlparse(url).path.lower().strip("/").split("/")[:2] != expected:
    raise SystemExit("Comet experiment URL does not match the approved destination.")
PY

"$python" -m pytest -q tests/distillation/test_full_width.py
if [[ ! -f "$root/runs/fetch.complete" ]]; then
    "$python" -m occ_distill fetch
fi
if [[ ! -f "$root/runs/prepare.complete" ]]; then
    "$python" -m occ_distill prepare-data
fi
"$python" -m occ_distill --comet initialize
"$python" -m occ_distill --comet train
"$python" -m occ_distill --comet match-predictions
"$python" -m occ_distill fetch-vendors --non-agent
"$python" -m occ_distill prepare-eval --non-agent
"$python" -m occ_distill --comet evaluate --suites tiny,ruler
"$python" -m occ_distill --comet latency --non-agent
