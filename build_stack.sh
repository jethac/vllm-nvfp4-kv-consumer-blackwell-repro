#!/usr/bin/env bash
# OPTIONAL: build the full vLLM #46329 + FlashInfer #3684 stack from source, for
# the end-to-end serve/capacity demo (repro_capacity.py --serve-cmd). The
# model-free round-trip (repro_vscale_roundtrip.py / run.sh) does NOT need this.
#
# Established recipe: CUDA 13.0, torch cu130, FlashInfer built from source
# (the pip wheel does not carry the #3684 VO-split NVFP4 paged kernel).
set -euo pipefail

PY="${PYTHON:-python3}"

# 1. torch cu130
"$PY" -m pip install torch==2.11.0+cu130 --index-url https://download.pytorch.org/whl/cu130

# 2. FlashInfer #3684 head, built from source (JIT, no AOT)
rm -rf flashinfer_src
git clone --recurse-submodules -j8 https://github.com/jethac/flashinfer.git flashinfer_src
( cd flashinfer_src
  git checkout 2ed09bd3a
  git submodule update --init --recursive
  "$PY" -m pip uninstall -y flashinfer-python || true
  FLASHINFER_ENABLE_AOT=0 "$PY" -m pip install --no-build-isolation --no-deps . )

# 3. vLLM #46329 head
rm -rf vllm_src
git clone https://github.com/jethac/vllm.git vllm_src
( cd vllm_src
  git checkout dfed053c9 2>/dev/null || git checkout nvfp4-fa2-consumer-blackwell
  TORCH_CUDA_ARCH_LIST=12.0f "$PY" -m pip install --no-build-isolation -e . )

echo "stack built. verify:"
"$PY" -c "import vllm, flashinfer; print('vllm', vllm.__version__, 'flashinfer', flashinfer.__version__)"
