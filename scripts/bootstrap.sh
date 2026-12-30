#!/usr/bin/env bash
# Build in the current checkout. Leave the system Python installation alone.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  cat <<'HELP'
Usage  bash scripts/bootstrap.sh
  PYTHON      Interpreter to create .venv (default python3, version 3.10+)
  CUDA_ARCH   NVCC target (default native, or sm_89 on a build host without a GPU)
  NVCC        CUDA compiler executable (default nvcc)
The script reuses an existing .venv. Run ./flashmvs doctor to check the GPU.
HELP
  exit 0
fi
if [[ $# != 0 ]]; then echo 'See bash scripts/bootstrap.sh --help' >&2; exit 2; fi
if ! command -v "${NVCC:-nvcc}" >/dev/null; then
  echo 'Missing CUDA toolkit. Set NVCC to the path of the CUDA compiler.' >&2
  exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
  "${PYTHON:-python3}" -m venv .venv
fi
.venv/bin/python -c 'import sys; sys.exit("Use Python 3.10 or newer") if sys.version_info < (3,10) else None'
echo "Installing Python dependencies in .venv"
.venv/bin/python -m pip install --quiet --disable-pip-version-check -r requirements.txt
# Make the same package available to the standalone benchmark tools and tests.
site_packages="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
printf '%s\n' "$PWD/src" > "$site_packages/flashmvs.pth"
bash build.sh
touch .venv/.ready
echo 'FlashMVS is ready.'
