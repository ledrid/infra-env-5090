#!/usr/bin/env bash
set -euo pipefail
kit=/data/infinilm-build-kit
base=/data/qwen38-w4-5090
target="$base/layer-diag-build"
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ref_run=${1:-$base/reference-VjkJgN9M}
model=/data/models/Qwen3.8-27B/Qwen3.8-27B-AWQ-INT4/model
test -s "$ref_run/awq-reference.json"
out=$(mktemp -d "$base/layer-diag-XXXXXXXX")
echo "LAYER_DIAG_DIR=$out"

python_bin=$(cat "$kit/build-python.txt")
export INFINI_ROOT="$base/prefix" CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8 XMAKE_ROOT=y
export PATH="$kit/xmake/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ ! -e "$target/InfiniLM/csrc" ]; then
  mkdir -p "$target"
  cp -a "$base/InfiniLM" "$target/InfiniLM"
  "$python_bin" "$pkg/patch_layer_dump.py" "$target/InfiniLM"
fi
export PYTHONPATH="$target/InfiniLM/python:$kit/python-deps"
export TORCH_LIB="$("$python_bin" -c 'import pathlib,torch; print(pathlib.Path(torch.__file__).parent/"lib")')"
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$kit/nccl-prefix/lib:$CUDA_HOME/lib64:$TORCH_LIB:${LD_LIBRARY_PATH:-}"
export INFINILM_CXX11_ABI="$("$python_bin" -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
export PYBIND11_INCLUDE="$("$python_bin" -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("include"))')"
(
  cd "$target/InfiniLM"
  xmake f -y -m release --builddir="$target/xmake"
  xmake build -j4 infinilm_runtime
  xmake install infinilm_runtime
  xmake build -j4 _infinilm
  xmake install _infinilm
) >"$out/build.log" 2>&1
echo LAYER_DIAG_BUILD_OK

env -u LD_LIBRARY_PATH PYTHONPATH="$kit/qwen38-w4-reference" \
  /data/venvs/qwen38-tf5/bin/python -u "$pkg/layer_probe.py" reference "$model" "$ref_run" "$out" \
  2>&1 | tee "$out/reference.log"

W4_LAYER_DUMP_DIR="$out" PYTHONPATH="$PYTHONPATH:$kit/qwen38-w4-reference" \
  "$python_bin" -u "$pkg/layer_probe.py" infinilm "$model" "$ref_run" "$out" \
  2>&1 | tee "$out/infinilm.log"

"$python_bin" - "$out" <<'PY' | tee "$out/layer-summary.txt"
import json
from pathlib import Path
import sys
p=Path(sys.argv[1])
print("layer(0-based)     rel-L2@1030     rel-L2@1031     rel-L2@1038")
rows=[json.loads((p/f"layer-errors-{n}.json").read_text()) for n in (1030,1031,1038)]
for i, vals in enumerate(zip(*rows)):
    a,b,c=(r["relative_l2"] for r in vals)
    print(f"{i:14} {a:16.3%} {b:16.3%} {c:16.3%}")
PY
echo "LAYER_DIAG_RECORDED $out/layer-summary.txt"
