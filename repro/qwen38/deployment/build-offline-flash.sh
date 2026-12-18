#!/usr/bin/env bash
set -euo pipefail

kit=/data/infinilm-build-kit
cd "$kit"
sha256sum -c <<'SHA256'
64391cfec73fc5a25932b2c0c2fb3b4d9f97af001164e5220af21049fc17e04e  flash-attention.tar.gz
f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56  flash-cutlass.tar.gz
SHA256

flash="$kit/flash-sources/flash-attention-060c9188beec3a8b62b33a3bfa6d5d2d44975fab"
cutlass="$kit/flash-sources/cutlass-dc4817921edda44a549197ff3a9dcf5df0636e7b"
mkdir -p "$kit/flash-sources" "$kit/logs"
tar -xzf flash-attention.tar.gz -C "$kit/flash-sources"
tar -xzf flash-cutlass.tar.gz -C "$kit/flash-sources"
test -f "$flash/csrc/flash_attn/src/flash_fwd_kernel.h"
test -f "$cutlass/include/cutlass/cutlass.h"

ops="$kit/InfiniLM/third_party/InfiniCore/submodules/InfiniOps"
build="$kit/build/InfiniOps"
python_bin="$(cat "$kit/build-python.txt")"
export CUDA_HOME=/usr/local/cuda-12.8
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$kit/prefix/lib:$kit/nccl-prefix/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

{
  cmake -S "$ops" -B "$build" \
    "-DPython_EXECUTABLE=$python_bin" \
    "-DINFINI_OPS_OPS=$kit/ops-qwen38-nvidia.json" \
    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$flash" \
    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$cutlass" \
    -DBUILD_NVIDIA_FLASH_INFERENCE=ON
  cmake --build "$build" --target infiniops -j4
  cmake --install "$build"
  echo QWEN38_INFINIOPS_BUILD_OK
} 2>&1 | tee "$kit/logs/build-ops-qwen38-flash-offline.log"
