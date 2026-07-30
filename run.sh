#!/usr/bin/env bash
# One-command repro for vLLM PR #46329 / bug #50084 on a consumer-Blackwell
# (sm120/sm121) box. Runs the model-free V-scale round-trip (the core demo)
# and the capacity calculator, capturing real logs into evidence/.
#
# Requirements: a Blackwell GPU (RTX 5090 / RTX PRO 6000 = sm120, GB10 = sm121),
# a CUDA >= 12.8 toolkit with nvcc on PATH, and PyTorch with matching CUDA.
# The model-free round-trip needs < 1 GiB of VRAM.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p evidence

PY="${PYTHON:-python3}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"

echo "=== $(date -u) environment ===" | tee "evidence/env_${STAMP}.txt"
nvidia-smi | tee -a "evidence/env_${STAMP}.txt" || true
nvcc --version 2>&1 | tee -a "evidence/env_${STAMP}.txt" || true
"$PY" -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,torch.cuda.get_device_name(0))" \
  2>&1 | tee -a "evidence/env_${STAMP}.txt"

echo
echo "=== V-scale round-trip (stock-corrupt vs #46329-fixed) ==="
"$PY" repro_vscale_roundtrip.py 2>&1 | tee "evidence/roundtrip_${STAMP}.log"

echo
echo "=== capacity ==="
"$PY" repro_capacity.py 2>&1 | tee "evidence/capacity_${STAMP}.log"

echo
echo "Logs written to evidence/*_${STAMP}.*"
