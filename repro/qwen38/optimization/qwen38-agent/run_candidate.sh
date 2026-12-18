#!/usr/bin/env bash
set -euo pipefail
kit=/data/infinilm-build-kit
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ops="$kit/InfiniLM/third_party/InfiniCore/submodules/InfiniOps"
kernel="$ops/src/native/cuda/nvidia/ops/chunk_gated_delta_rule"
build="$kit/build/InfiniOps"
prefix="$kit/prefix"
python=$(cat "$kit/build-python.txt")
bench=/data/benchmarks/infinilm-qwen38
test -s "$bench/reference-64.json"
test -s "$bench/infinilm-baseline.json"
test -f "$build/CMakeCache.txt"
out=$(mktemp -d "$bench/agent-shared-XXXXXXXX")
echo "AGENT_RUN_DIR=$out"
exec 9>"$kit/infiniops-candidate.lock"
flock -n 9 || { echo 'Another candidate build holds the lock'; exit 1; }

export CUDA_HOME=/usr/local/cuda-12.8
export CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$kit/InfiniLM/python:$kit/python-deps"
torch_lib=$("$python" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')
old_ld="$prefix/lib:$kit/nccl-prefix/lib:$CUDA_HOME/lib64:$torch_lib:${LD_LIBRARY_PATH:-}"
export LD_LIBRARY_PATH=$old_ld
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1

mkdir "$out/original" "$out/modified"
cp "$kernel/kernel.h" "$kernel/chunk_gated_delta_rule_legacy_kernel.cuh" "$out/original/"
cp "$out/original/"* "$out/modified/"
"$python" "$pkg/patch_candidate.py" "$out/modified"
diff -ru "$out/original" "$out/modified" >"$out/candidate.diff" || test "$?" = 1
sha256sum "$prefix/lib/libinfiniops.so" >"$out/baseline-sha256.txt"

restore_sources() {
  cp "$out/original/"* "$kernel/"
}

reject_on_error() {
  local rc=$?
  if [[ ! -e "$out/decision.json" ]]; then
    printf '{"decision":"REJECT_CANDIDATE","stage":"%s","exit_code":%d}\n' "$stage" "$rc" >"$out/decision.json"
  fi
  exit "$rc"
}
stage=build
trap reject_on_error ERR
trap restore_sources EXIT
cp "$out/modified/"* "$kernel/"
cmake --build "$build" --target infiniops -j4 >"$out/build.log" 2>&1
cmake --install "$build" --prefix "$out/candidate" >>"$out/build.log" 2>&1
restore_sources
trap - EXIT
sha256sum -c "$out/baseline-sha256.txt"
test -f "$out/candidate/lib/libinfiniops.so"

stage=operator_correctness
{
  printf '%s\n' '#include <cuda_bf16.h>' '#include <cuda_fp16.h>' '#include <cuda_runtime.h>' '#include "chunk_gated_delta_rule_legacy_kernel.cuh"'
  sed -n '/^namespace infini::ops {$/,/^}  \/\/ namespace chunk_native_detail$/p' "$out/modified/kernel.h"
  printf '%s\n' '}'
  cat "$pkg/probe.cu.in"
} >"$out/probe.cu"
"$CUDACXX" -std=c++17 -O3 --generate-code arch=compute_120,code=sm_120 \
  -shared -Xcompiler=-fPIC -I"$out/modified" -I"$ops/src" -I"$prefix/include" \
  "$out/probe.cu" -o "$out/probe.so" >"$out/probe-build.log" 2>&1
"$python" "$pkg/verify_state.py" "$out/probe.so" 2>&1 | tee "$out/operator-correctness.log"

stage=end_to_end_abba
run() {
  local label=$1 index=$2 enabled=$3 libs=$4
  shift 4
  echo "MEASURE $label-$index"
  LD_LIBRARY_PATH="$libs" INFINIOPS_CHUNK_DELTA_SHARED="$enabled" \
    "$python" -u "$pkg/measure.py" "$bench/reference-64.json" "$out/$label-$index.json" "$@" \
    2>&1 | tee "$out/$label-$index.log"
  if [[ "$enabled" = 1 ]]; then
    grep -q 'CHUNK_DELTA_SHARED_SELECTED device=0' "$out/$label-$index.log"
    grep -q 'CHUNK_DELTA_SHARED_SELECTED device=1' "$out/$label-$index.log"
  fi
}
run baseline  1 0 "$old_ld"
run candidate 1 1 "$out/candidate/lib:$old_ld"
run candidate 2 1 "$out/candidate/lib:$old_ld" --reverse
run baseline  2 0 "$old_ld" --reverse
stage=decision
"$python" "$pkg/decide.py" "$out"
