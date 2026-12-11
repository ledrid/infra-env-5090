#!/usr/bin/env bash
set -Eeuo pipefail
cd /data/infra-work
source activate.sh
ulimit -c 0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONUNBUFFERED=1
echo WAITING_VERIFIED_MODEL > baseline-status
deadline=$((SECONDS+1800))
until [ "$(cat models/Qwen3-14B/download-status 2>/dev/null || true)" = COMPLETE ]; do
 if [ "$SECONDS" -ge "$deadline" ]; then echo MODEL_NOT_READY > baseline-status; exit 1; fi
 sleep 5
done
trap 'echo FAILED > /data/infra-work/baseline-status' ERR
echo RUNNING > baseline-status
python benchmark_qwen_sweep.py --model /data/infra-work/models/Qwen3-14B-FP16 \
 --backend nvidia --reference-dtype float16 --reference-device-map /data/infra-work/reference-device-map-14b.json --tp 2 \
 --cases 2:128 1:128 1:512 --output-tokens 32 --check-tokens 32 --warmups 3 --repeats 9 \
 --max-absolute-error 0.25 --max-relative-l2 0.01 \
 --results-root /data/infra-work/results/nvidia-14b-baseline
echo COMPLETE > baseline-status
