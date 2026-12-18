#!/usr/bin/env bash
set -euo pipefail
kit=/data/infinilm-build-kit
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
work=/data/qwen38-w4-5090
python_bin=$(cat "$kit/build-python.txt")
marlin_archive="$kit/vllm-marlin-pinned.tar.gz"
flash_root="$kit/flash-sources"
mkdir -p "$work/logs" "$work/marlin" "$work/prefix"
printf '%s  %s\n' d8f3d663347dff35ea8123d3eb570f67d2dd6c4258ee8b8a8ec2996c42ada678 "$marlin_archive" | sha256sum -c -
tar -xzf "$marlin_archive" -C "$work/marlin"
marlin="$work/marlin/vllm-ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab"
test -f "$marlin/csrc/libtorch_stable/quantization/marlin/marlin.cu"
if [ ! -d "$work/InfiniLM" ]; then
  cp -a "$kit/InfiniLM" "$work/InfiniLM"
fi
tar -xzf "$pkg/bw-source-update-v2.tar.gz" -C "$work/InfiniLM"
# The update includes the packed Qwen3.5 loader changes. BW dispatch stays
# disabled in this NVIDIA build.
unset INFINILM_BW_AWQ_LIBDIR
cp -an "$kit/prefix/." "$work/prefix/"
export INFINI_ROOT="$work/prefix" INFINI_RT_ROOT="$work/prefix"
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export CUDACXX="$CUDA_HOME/bin/nvcc" XMAKE_ROOT=y
export PATH="$kit/xmake/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$work/InfiniLM/python:$kit/python-deps"
export TORCH_LIB="$("$python_bin" -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent/"lib")')"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$kit/nccl-prefix/lib:$CUDA_HOME/lib64:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export INFINILM_CXX11_ABI="$("$python_bin" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
export PYBIND11_INCLUDE="$("$python_bin" -c 'import pybind11;print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$("$python_bin" -c 'import sysconfig;print(sysconfig.get_path("include"))')"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"$python_bin" - "$kit/ops-qwen38-nvidia.json" "$work/ops-w4.json" <<'PY'
import json
import sys
from pathlib import Path
source, dest = map(Path, sys.argv[1:])
cfg = json.loads(source.read_text())
for key in ("w4_marlin_gemm", "w4_marlin_parameters", "w4_marlin_repack"):
    cfg[key] = {"implementations": "all"}
dest.write_text(json.dumps(cfg, indent=2) + "\n")
PY

ops="$kit/InfiniLM/third_party/InfiniCore/submodules/InfiniOps"
ops_build="$kit/build/InfiniOps"
{
  cmake -S "$ops" -B "$ops_build" \
    "-DPython_EXECUTABLE=$python_bin" \
    "-DINFINI_OPS_OPS=$work/ops-w4.json" \
    "-DFETCHCONTENT_SOURCE_DIR_VLLM_MARLIN=$marlin" \
    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION=$flash_root/flash-attention-060c9188beec3a8b62b33a3bfa6d5d2d44975fab" \
    "-DFETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS=$flash_root/cutlass-dc4817921edda44a549197ff3a9dcf5df0636e7b" \
    -DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON
  cmake --build "$ops_build" --target infiniops -j4
  cmake --install "$ops_build" --prefix "$INFINI_ROOT"
  cd "$work/InfiniLM"
  xmake f -y -m release --builddir="$work/lm-build"
  xmake build -j4 infinilm_runtime
  xmake install infinilm_runtime
  xmake build -j4 _infinilm
  xmake install _infinilm
  "$python_bin" -c 'import _infinilm; print("W4_5090_IMPORT_OK", _infinilm.__file__)'
} 2>&1 | tee "$work/logs/build-w4.log"

if [ "${1:-}" = "--build-only" ]; then
  exit
fi
model=${1:-/data/models/Qwen3.8-27B-AWQ-INT4}
"$python_bin" "$pkg/verify_awq_snapshot.py" "$model" "$pkg/awq-source.json"
for tp in 1 2; do
  "$python_bin" -u "$pkg/smoke_5090_w4.py" "$model" "$work/tp$tp.json" --tp "$tp" \
    2>&1 | tee "$work/logs/tp$tp.log"
done
"$python_bin" - "$work" <<'PY'
import json
import sys
from pathlib import Path
p = Path(sys.argv[1])
tp1, tp2 = [json.loads((p/f"tp{i}.json").read_text()) for i in (1,2)]
for n, reference in tp1["cases"].items():
    output = tp2["cases"][n]
    if reference != output:
        pos = next(i for i,(x,y) in enumerate(zip(reference,output),1) if x != y)
        raise SystemExit(f"W4_TP_TOKEN_MISMATCH input={n} step={pos} tokens={reference[pos-1]},{output[pos-1]}")
    print(f"W4_TP_TOKEN_MATCH input={n} output={len(reference)}")
PY
