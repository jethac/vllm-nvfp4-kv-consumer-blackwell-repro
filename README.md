# NVFP4 KV cache on consumer Blackwell — runnable repro for vLLM #46329

A public, one-command repro for **vLLM PR
[#46329](https://github.com/vllm-project/vllm/pull/46329)** — *NVFP4 KV cache on
consumer/SoC Blackwell (sm120/sm121) for Gemma 3/4 via FlashInfer FA2*.

It demonstrates two things on a real Blackwell GPU:

1. **The concrete bug it fixes** — issue
   [#50084](https://github.com/vllm-project/vllm/issues/50084): the NVFP4 KV
   store kernel writes **V** block scales in the SM100 `trtllm-gen` 4×4 swizzle
   *unconditionally*, so on sm120/sm121 (which serve NVFP4 KV through the
   FlashInfer FA2 reader that reads scales **linearly**) V is silently
   corrupted. #46329 gates the swizzle with `get_device_prop()->major >= 12`.
2. **The capability it unlocks** — ~3.4–3.6× KV-token capacity vs bf16 with
   needle-retrieval == bf16.

> The corruption/fixed contrast in [`evidence/`](evidence/) is **real output**
> from the run described below, not a mock-up.

---

## The bug, precisely

`reshape_and_cache_nvfp4_kernel`
([csrc/libtorch_stable/nvfp4_kv_cache_kernels.cu](https://github.com/vllm-project/vllm/blob/main/csrc/libtorch_stable/nvfp4_kv_cache_kernels.cu))
writes **K** block scales linearly but **V** block scales through
`swizzle_scale_offset(...)` — the layout the SM100 `trtllm-gen` MHA kernel
wants. On consumer Blackwell there are no `trtllm-gen` cubins; NVFP4 KV is
served by the **FlashInfer FA2** paged reader, which reads V scales **linearly**
(it derives the scale stride as `data_stride/8`). So the kernel wires a
**swizzled producer to a linear consumer**. Shapes, dtypes and alignment are all
correct, there are no NaNs and no crash — the V scales are simply read in the
wrong order, silently degrading the model.

#46329's fix (one gate):

```cpp
const bool contiguous_layout = get_device_prop()->major >= 12;  // sm120/121
const bool swizzle_v_sf = !contiguous_layout;                   // linear V on 12.x
```

## How this repro isolates it (model-free)

The store kernel's `swizzle_v_sf` parameter is exactly the switch #46329 adds:

| `swizzle_v_sf` | meaning |
| --- | --- |
| `true`  | **stock / pre-#46329** writer (V scales swizzled, unconditionally) |
| `false` | **#46329** writer on sm12x (V scales linear) |

`kernel/nvfp4_kv_roundtrip.cu` contains the `reshape_and_cache_nvfp4_kernel`
**copied verbatim from #46329** (plus vendored `nvfp4_utils.cuh` /
`cuda_vec_utils.cuh`), wrapped so Python can drive `swizzle_v_sf` directly. On a
single sm120 box we therefore reproduce **stock-corrupt vs #46329-fixed** with
one build, then independently unpack + dequantize (pure PyTorch, no vLLM) and
report rel-L2 for K and V — mirroring the Table-1 methodology posted by
`seanyourhighness` (sm120) and `TechPrototyper` (sm121/GB10) in #50084.

- **K** is always linear → K rel-L2 = the NVFP4 quantization floor (~0.095). K
  is the control.
- **V read linearly**: correct under #46329 (== floor), corrupt under stock
  (0.6–0.8, the "V in the 0.7s" signature).
- **V read with the swizzle undone**: restores V to the floor under the stock
  writer — proving the swizzle is a lossless permutation read in the wrong
  order (matching seanyourhighness's correction to the issue).

## Run it

Requirements: a Blackwell GPU (RTX 5090 / RTX PRO 6000 = sm120, GB10 = sm121),
CUDA ≥ 12.8 toolkit with `nvcc`, and PyTorch with matching CUDA. The round-trip
uses < 1 GiB of VRAM.

```bash
./run.sh
# or directly:
python3 repro_vscale_roundtrip.py
python3 repro_capacity.py
```

### Expected output (stock-corrupt vs fixed)

```
writer (swizzle_v_sf)      | kv_heads | K rel-L2 | V rel-L2 (read linear) | V rel-L2 (deswizzled)
STOCK  (=true, pre-#46329) |        1 |  ~0.095  |        ~0.6–0.8        |        ~0.095
#46329 (=false, sm12x)     |        1 |  ~0.095  |        ~0.095          |        ~0.095
...
RESULT: PASS -- stock-corrupt vs #46329-fixed reproduced
```

The signature: **stock V (read linearly) is ~7× the K floor; #46329 V is at the
floor.** Real measured values from this repo's live sm120 run are in
[`evidence/`](evidence/) and pasted below.

### Arch targeting

The round-trip extension targets the GPU that is present: with nvcc >= 12.9
it compiles the family-conditional `120f` target (one binary for sm_120 and
sm_121); older nvcc falls back to the exact local arch. The original hard
`sm_120a` pin failed on GB10 / DGX Spark (sm_121) with
`cudaErrorNoKernelImageForDevice`. Verified on GB10 (sm_121, nvcc 13.0,
torch 2.13.0+cu130) on 2026-08-27: identical stock-corrupt vs fixed table
as the sm_120 run below (V rel-L2 0.667 stock, 0.095 fixed).

### Live result — RTX 5090 (sm120), 2026-07-30

Real output from this repo on an RTX 5090 (compute capability 12.0, driver
580.159.03), torch 2.9.1+cu128, nvcc 12.8, kernel compiled `sm_120a`. Full logs:
[`evidence/roundtrip_20260730T074908Z.log`](evidence/roundtrip_20260730T074908Z.log),
[`evidence/env_20260730T074908Z.txt`](evidence/env_20260730T074908Z.txt).

```
writer (swizzle_v_sf)      | kv_heads | K rel-L2 | V rel-L2 (read linear) | V rel-L2 (deswizzled)
-------------------------------------------------------------------------------------------------
STOCK (=true, pre-#46329) |        1 |   0.0950 |                0.6682 | 0.0950
#46329 (=false, sm12x)    |        1 |   0.0950 |                0.0950 | 0.6669
STOCK (=true, pre-#46329) |        2 |   0.0950 |                0.6680 | 0.0953
#46329 (=false, sm12x)    |        2 |   0.0950 |                0.0953 | 0.6655
STOCK (=true, pre-#46329) |        4 |   0.0951 |                0.6686 | 0.0954
#46329 (=false, sm12x)    |        4 |   0.0951 |                0.0954 | 0.6682
STOCK (=true, pre-#46329) |        8 |   0.0951 |                0.6691 | 0.0954
#46329 (=false, sm12x)    |        8 |   0.0951 |                0.0954 | 0.6681

RESULT: PASS -- stock-corrupt vs #46329-fixed reproduced
```

- **Stock writer**: V read linearly = **0.668** — ~7× the K floor (0.095). This
  is the #50084 corruption on consumer Blackwell. De-swizzling restores V to
  **0.095** (lossless permutation).
- **#46329 writer**: V read linearly = **0.095** — at the K floor. Fixed.

These match seanyourhighness's sm120 signature (K ≈ 0.095, unpatched V far
outside it, ~7× gap) and TechPrototyper's public sm121/GB10 table (K ≈ 0.095,
V-linear ≈ 0.64–0.67, V-deswizzled ≈ 0.095) in #50084.

> Note the last column is the *correct* read only for the **stock** writer. For
> the #46329 (linear) writer, applying the de-swizzle is the *wrong* read, so it
> (correctly) shows ~0.667 — the mirror image, a self-consistency check that the
> de-swizzle is a real permutation.


## The capability

`repro_capacity.py` shows the storage math: NVFP4 KV stores 4-bit E2M1 data plus
one FP8 (E4M3) block scale per 16 elements = **4.5 bits/element**, vs bf16's 16,
i.e. **16 / 4.5 = 3.556×**. That equals the measured serve headline (DG per-page
cert: bf16 35,062 vs nvfp4 124,669 tokens @ gpu-mem-util 0.6, max_model_len
6596, head_dim 512), with needle retrieval == bf16 — so the capacity number is
the *format*, not a benchmark artifact. `--serve-cmd MODEL` prints the exact
`vllm serve --kv-cache-dtype nvfp4` command for the full stack
([`build_stack.sh`](build_stack.sh)).

## Relationship to #50288

PR [#50288](https://github.com/vllm-project/vllm/pull/50288) later proposes the
same V-scale-swizzle fix (`SM ≥ 120` runtime detection). #46329 is the original,
dependency-complete integration: it fixes the same swizzle bug **and** carries
the FlashInfer FA2 route, the Gemma-4 heterogeneous-head (qk512/vo256) two-pass
orchestration, the built-in llm-compressor NVFP4-KV calibration path, and a
full DiffusionGemma/AR certification (3.556× capacity, needle == bf16). This
repro exercises #46329's exact kernel and fix.

## Provenance

Vendored verbatim from `jethac/vllm@bd1e1596f` (branch
`nvfp4-fa2-consumer-blackwell`, PR #46329):

| file | sha256 |
| --- | --- |
| `csrc/libtorch_stable/nvfp4_kv_cache_kernels.cu` | `552664b3b07beb2172c48cea0d86494dbd32e578c03492b8e3c6a08592ca0c29` |
| `csrc/libtorch_stable/quantization/fp4/nvfp4_utils.cuh` | `d39f33ee63e208f85db450eb5827efa104b8e2f97c38924645c662cee6b93118` |
| `csrc/libtorch_stable/cuda_vec_utils.cuh` | `921d8abc5c9590c7d0a198e45f136e8fc36fef51f868cb5f65bd86ca2d0b017c` |

Only the torch::stable dispatch wrapper is replaced with a plain-ATen launcher
so the kernel's `swizzle_v_sf` can be driven from Python; the device code is
unchanged.

License: Apache-2.0 (matches vLLM).
