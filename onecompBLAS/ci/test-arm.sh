#!/usr/bin/env bash
set -euo pipefail

mode=${1:?expected native or integration}
cd "$(dirname "$0")/../.."
build=$(mktemp -d "$PWD/build-onecompblas-XXXXXXXX")
echo "Slurm ${SLURM_JOB_ID:?} on $(hostname) ($(uname -m)); build: $build"
[[ $(uname -m) == aarch64 ]]
for feature in sve2 svebf16; do
    grep -qw "$feature" /proc/cpuinfo || { echo "Missing CPU feature: $feature" >&2; exit 1; }
done
options=(-DCMAKE_BUILD_TYPE=Release -DONECOMPBLAS_ARCH=sve -DONECOMPBLAS_SVE_ARCH=armv8.5-a+sve2+bf16)
case "$mode" in
    native) options+=(-DBUILD_TESTING=ON -DONECOMPBLAS_TORCH_EXTENSION=OFF) ;;
    integration)
        unset PYTHONHOME PYTHONPATH VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
        export PYTHONNOUSERSITE=1 UV_NO_CONFIG=1
        export UV_CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/onecompblas-arm/uv"
        uv="$HOME/.local/bin-aarch64/uv"
        if ! "$uv" --version >/dev/null 2>&1; then
            uv="$HOME/.local/bin/uv"
        fi
        if ! "$uv" --version >/dev/null 2>&1; then
            curl -fsSL https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$build/tools" sh
            uv="$build/tools/uv"
        fi
        "$uv" venv --python /usr/bin/python3.12 "$build/venv"
        python="$build/venv/bin/python"
        cpu=https://download-r2.pytorch.org/whl/cpu
        release=https://github.com/vllm-project/vllm/releases/download/v0.21.0
        install=("$uv" --native-tls pip install --python "$python")
        "${install[@]}" \
            "$cpu/torch-2.11.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl" \
            "$release/vllm-0.21.0%2Bcpu-cp38-abi3-manylinux_2_34_aarch64.whl" \
            transformers==5.14.1 pytest==9.1.1 datasets accelerate scipy primefac ortools hydra-core lm-eval
        "${install[@]}" --index "$cpu" torchvision==0.26.0+cpu torchaudio==2.11.0+cpu
        "$python" onecompBLAS/ci/check-cpu-requirements.py pyproject.toml
        "$python" - <<'PY'
import torch, vllm, transformers, pytest
from vllm.platforms import current_platform
print(torch.__version__, vllm.__version__, transformers.__version__, pytest.__version__)
if torch.version.cuda or torch.version.hip or not current_platform.is_cpu():
    raise SystemExit("Expected CPU builds of Torch and vLLM")
PY
        torch_dir=$("$python" -c 'from pathlib import Path; import torch; print(Path(torch.utils.cmake_prefix_path) / "Torch")')
        test -f "$torch_dir/TorchConfig.cmake"
        options+=(-DBUILD_TESTING=OFF -DONECOMPBLAS_TORCH_EXTENSION=ON "-DTorch_DIR=$torch_dir") ;;
    *) exit 2 ;;
esac
cmake -S onecompBLAS -B "$build" "${options[@]}"
cmake --build "$build" --parallel "${SLURM_CPUS_PER_TASK:-4}"
if [[ $mode == native ]]; then
    ctest --test-dir "$build" --output-on-failure --no-tests=error
else
    export ONECOMPBLAS_TORCH_LIBRARY="$build/onecompblas_torch.so"
    test -s "$ONECOMPBLAS_TORCH_LIBRARY"
    "$python" -c 'import os, torch; torch.ops.load_library(os.environ["ONECOMPBLAS_TORCH_LIBRARY"])'
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
    "$python" -m pytest -q -rs --junitxml="$build/pytest.xml" tests/onecomp/cpu/test_onecompblas.py tests/vllm_plugins/test_onecompblas_cpu.py
    "$python" - "$build/pytest.xml" <<'PY'
import sys
from xml.etree import ElementTree
cases = ElementTree.parse(sys.argv[1]).findall(".//testcase")
if not cases or any(case.find("skipped") is not None for case in cases):
    raise SystemExit("Expected integration tests to run without skips")
PY
fi