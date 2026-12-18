#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
kit=/data/infinilm-build-kit
work=/data/qwen38-w4-5090
model=/data/models/Qwen3.8-27B/Qwen3.8-27B-AWQ-INT4/model
baseline=/data/benchmarks/infinilm-qwen38/reference-64.json
out=$(mktemp -d "$work/reference-XXXXXXXX")
echo "W4_REFERENCE_DIR=$out"

export CUDA_VISIBLE_DEVICES=0,1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Each process releases both GPUs before the next one starts.
env -u PYTHONPATH -u LD_LIBRARY_PATH /data/venvs/qwen38-tf5/bin/python -u \
  "$pkg/reference_awq.py" "$model" "$baseline" "$out" 2>&1 | tee "$out/transformers.log"

python_bin=$(cat "$kit/build-python.txt")
export PYTHONPATH="$work/InfiniLM/python:$kit/python-deps"
torch_lib=$("$python_bin" -c 'import pathlib,torch;print(pathlib.Path(torch.__file__).parent/"lib")')
export LD_LIBRARY_PATH="$work/prefix/lib:$kit/nccl-prefix/lib:/usr/local/cuda-12.8/lib64:$torch_lib:${LD_LIBRARY_PATH:-}"
"$python_bin" -u "$pkg/compare_w4.py" "$model" "$out" 2>&1 | tee "$out/infinilm.log"
echo "W4_COMPARISON_RECORDED $out/w4-compare.json"
