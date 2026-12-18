#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
kit=/data/infinilm-build-kit
baseline=/data/benchmarks/infinilm-qwen38
python_bin=$(cat "$kit/build-python.txt")
test -s "$baseline/reference-64.json"

if [ -n "${NSYS_BIN:-}" ]; then
  nsys=$NSYS_BIN
elif command -v nsys >/dev/null 2>&1; then
  nsys=$(command -v nsys)
else
  nsys=$(find /opt/nvidia /usr/local/cuda-12.8 -name nsys -executable -print -quit 2>/dev/null || true)
fi
if [ -z "$nsys" ]; then
  echo 'Nsight Systems CLI was not found. Set NSYS_BIN to its absolute path.' >&2
  exit 1
fi

export PYTHONPATH="$kit/InfiniLM/python:$kit/python-deps"
torch_lib=$("$python_bin" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$kit/prefix/lib:$kit/nccl-prefix/lib:/usr/local/cuda-12.8/lib64:$torch_lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=0,1

out=$(mktemp -d "$baseline/profile-XXXXXXXX")
echo "PROFILE_DIR=$out"
"$nsys" --version | tee "$out/nsys-version.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.free --format=csv > "$out/gpus.csv"

# The CUDA profiler API starts capture after both warmups. Only NVTX-marked
# forwards enter the phase summaries.
"$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o "$out/qwen38" "$python_bin" -u "$script_dir/profile_qwen38.py" \
  --model /data/models/Qwen3.8-27B --reference "$baseline/reference-64.json" \
  --output "$out/workload.json" 2>&1 | tee "$out/capture.log"

"$nsys" export --type=sqlite --output="$out/qwen38.sqlite" "$out/qwen38.nsys-rep"
"$python_bin" "$script_dir/analyze_nvidia_profile.py" "$out/qwen38.sqlite" \
  --workload "$out/workload.json" --output "$out/analysis"
echo "PROFILE_ANALYSIS_OK $out/analysis"
