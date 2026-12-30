#!/usr/bin/env bash
# Called after validating the input, exclusively by --relight.
set -euo pipefail
cd "$(dirname "$0")/../.."

for tool in "${NVCC:-nvcc}" "${CXX:-g++}" make; do
  command -v "$tool" >/dev/null || { echo "Missing build tool: $tool" >&2; exit 1; }
done
if [[ -z "${WISHMVS_RELIGHT_PYTHON:-}" ]]; then
  env=.venv-relight
  if [[ ! -x "$env/bin/python" ]]; then
    base="${PYTHON:-python3}"
    options=()
    # Share an existing CUDA PyTorch when possible. Pip writes only to the local venv.
    if "$base" -c 'import torch,sys;sys.exit(not torch.version.cuda)' 2>/dev/null; then
      options+=(--system-site-packages)
    fi
    "$base" -m venv "${options[@]}" "$env"
  fi
  python="$env/bin/python"
  if [[ ! -f "$env/.ready" || scripts/relight/requirements.txt -nt "$env/.ready" || scripts/relight/bootstrap.sh -nt "$env/.ready" ]]; then
    packages=()
    if "$python" -c 'import torch,sys;sys.exit(not torch.version.cuda or tuple(map(int, torch.__version__.split(".")[:2])) < (2,6))' 2>/dev/null; then
      echo "Using existing CUDA PyTorch"
    else
      echo "Installing CUDA PyTorch in $env. This first download can take several minutes."
      packages+=(torch==2.7.1)
    fi
    "$python" -m pip install --disable-pip-version-check --quiet -r scripts/relight/requirements.txt "${packages[@]}"
    touch "$env/.ready"
  fi
else
  python="$WISHMVS_RELIGHT_PYTHON"
fi
make -s -j "${WISHMVS_BUILD_JOBS:-4}" -f scripts/relight/Makefile
if [[ -z "${WISHMVS_WEIGHTS:-}" && ! -f build/weights/depth_anything_v2_vits.pth && ! -e build/weights/.attempted ]]; then
  PYTHONPATH="$PWD/src" "$python" -m wishmvs.relight.weights
  mkdir -p build/weights
  touch build/weights/.attempted
fi
