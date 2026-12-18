#!/usr/bin/env bash
set -Eeuo pipefail
ulimit -c 0
work=${INFINILM_WORK_ROOT:-/data/infra-work}
source "$work/activate.sh"
core=$work/InfiniLM/third_party/InfiniCore/submodules
scratch=$INFINILM_SCRATCH_ROOT
trap 'echo "FAILED $(cat "$work/build-stage")" > "$work/build-status"' ERR
step() { echo "$1" > "$work/build-stage"; local name=$1; shift; echo "$(date -Is) $name"; "$@" > "$work/logs/$name.log" 2>&1; }
echo RUNNING > "$work/build-status"
if [ ! -x "$work/tools/xmake/bin/xmake" ]; then
 step extract-xmake sh "$work/xmake-v3.1.3.gz.run" --noexec --quiet --target "$work/tools/xmake-src"
 cd "$work/tools/xmake-src"
 step configure-xmake ./configure
 step build-xmake make -j8
 step install-xmake make install PREFIX="$work/tools/xmake"
fi
step configure-json cmake -S "$work/InfiniLM/third_party/json" -B "$scratch/json" -G Ninja -DJSON_BuildTests=OFF -DJSON_Install=ON -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
step install-json cmake --install "$scratch/json"
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_CUDA_ARCHITECTURES=${INFINILM_CUDA_ARCH:-120} -DWITH_CPU=ON -DWITH_NVIDIA=ON -DWITH_HYGON=OFF -DAUTO_DETECT_DEVICES=OFF)
step configure-rt cmake -S "$core/InfiniRT" -B "$scratch/InfiniRT" "${common[@]}" -DINFINI_RT_BUILD_TESTING=ON
step build-rt cmake --build "$scratch/InfiniRT" -j8
if [ "${INFINILM_SKIP_GPU_TESTS:-0}" != 1 ]; then
 step test-rt ctest --test-dir "$scratch/InfiniRT" --output-on-failure -E '^test_install'
fi
step install-rt cmake --install "$scratch/InfiniRT"
if ! grep -q INFINI_OPS_NVIDIA_CUTLASS "$core/InfiniOps/src/CMakeLists.txt"; then
 step patch-selected-providers patch -d "$core/InfiniOps" -p1 -i "$work/infiniops-nvidia-selected-providers.patch"
fi
# Qwen3 dense FP32 uses cuBLAS. INT8/MoE CUTLASS providers remain excluded
# from this development build; baseline and candidate share this SDK.
step configure-ops cmake -S "$core/InfiniOps" -B "$scratch/InfiniOps" "${common[@]}" -DINFINI_OPS_NVIDIA_CUTLASS=OFF -DINFINI_RT_ROOT="$INFINI_ROOT" -DWITH_TORCH=ON -DAUTO_DETECT_BACKENDS=OFF -DGENERATE_PYTHON_BINDINGS=OFF -DINFINI_OPS_OPS="$work/ops-nvidia.json"
step build-ops cmake --build "$scratch/InfiniOps" --target infiniops -j8
step install-ops cmake --install "$scratch/InfiniOps"
step configure-ccl cmake -S "$core/InfiniCCL" -B "$scratch/InfiniCCL" "${common[@]}" -DWITH_NCCL=ON -DAUTO_DETECT_BACKENDS=OFF -DBUILD_EXAMPLES=OFF -D_INFINICCL_NCCL_INC="$NCCL_PREFIX/include" -D_INFINICCL_NCCL_LIB="$NCCL_PREFIX/lib/libnccl.so.2"
step build-ccl cmake --build "$scratch/InfiniCCL" -j8
step install-ccl cmake --install "$scratch/InfiniCCL"
cd "$work/InfiniLM"
step configure-lm xmake f -y -m release --cxx11-abi=1 --builddir="$scratch/InfiniLM"
step build-lm-runtime xmake build -j8 infinilm_runtime
step install-lm-runtime xmake install infinilm_runtime
step build-lm-extension xmake build -j8 _infinilm
step install-lm-extension xmake install _infinilm
step install-lm-python python -m pip install --no-deps --no-build-isolation -e .
step import-lm python -c 'import infinilm;from infinilm.infer_engine import InferEngine;print("INFINILM_IMPORT_OK",infinilm.__file__)'
echo COMPLETE > "$work/build-status"
echo "$(date -Is) BUILD_COMPLETE"
