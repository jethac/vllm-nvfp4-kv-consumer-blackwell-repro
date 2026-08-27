#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Model-free NVFP4 KV-cache V-scale round-trip for vLLM PR #46329 / bug #50084.

Drives the *verbatim* #46329 store kernel (kernel/nvfp4_kv_roundtrip.cu) with
its `swizzle_v_sf` parameter toggled, on a single sm120/sm121 box:

  swizzle_v_sf = True   ->  STOCK / pre-#46329 writer  (V scales swizzled
                            unconditionally -- bug #50084)
  swizzle_v_sf = False  ->  #46329 fix                 (V scales linear, what
                            the FlashInfer FA2 sm12x reader requires)

For each writer we then independently unpack + dequantize the cache (pure
PyTorch, no vLLM) and report rel-L2 for K and V separately, mirroring the
Table-1 methodology posted by seanyourhighness (sm120) and TechPrototyper
(sm121 / GB10) in issue #50084:

  * K is always written linearly -> K rel-L2 = the NVFP4 quantization floor
    (~0.095). K is the control.
  * V read LINEARLY: correct under the #46329 writer (== K floor), corrupt
    under the stock writer (0.6-0.8; the "V in the 0.7s" signature).
  * V read with the 4x4 swizzle UNDONE: restores V to K's floor under the
    stock writer (proves the transform is a lossless permutation, not data
    loss -- matches seanyourhighness's correction).

Expected discriminator: stock V_linear / K_linear >> 5x; #46329 V_linear ~= K.
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))

# OCP FP4 E2M1 magnitude LUT (index = low 3 bits), bit 3 = sign.
E2M1_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _sm12x_arch():
    """Pick the gencode target for the GPU that is actually present.

    A hard sm_120a pin fails on GB10 / DGX Spark (sm_121) with
    cudaErrorNoKernelImageForDevice. With nvcc >= 12.9 the family target
    120f covers sm_120 and sm_121 in one binary; older nvcc (12.8) does
    not know the f suffix, so fall back to the exact arch of the local
    device, which preserves the old behaviour on sm_120.
    """
    import re
    import subprocess

    major, minor = torch.cuda.get_device_capability()
    if major != 12:
        raise SystemExit(f"this repro targets sm_12x, found sm_{major}{minor}")
    out = subprocess.run(
        ["nvcc", "--version"], capture_output=True, text=True
    ).stdout
    m = re.search(r"release (\d+)\.(\d+)", out)
    nvcc = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    return "120f" if nvcc >= (12, 9) else f"{major}{minor}a"


def build_ext():
    arch = _sm12x_arch()
    os.environ.setdefault(
        "TORCH_CUDA_ARCH_LIST", "12.0f" if arch == "120f" else f"12.{arch[2]}a"
    )
    return load(
        name="nvfp4_kv_roundtrip",
        sources=[os.path.join(HERE, "kernel", "nvfp4_kv_roundtrip.cu")],
        extra_include_paths=[os.path.join(HERE, "kernel")],
        extra_cuda_cflags=[
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "--expt-relaxed-constexpr",
        ],
        verbose=True,
    )


def swizzle_scale_offset(t, s, scale_dim):
    s_group = scale_dim // 4
    swizzled_t = (t // 4) * 4 + (s // s_group)
    swizzled_s = (s % s_group) * 4 + (t % 4)
    return swizzled_t * scale_dim + swizzled_s


def e4m3_bytes_to_float(byte_arr):
    t = torch.from_numpy(np.ascontiguousarray(byte_arr.astype(np.uint8)))
    return t.view(torch.float8_e4m3fn).float().numpy()


def dequant_side(buf, is_v, tokens, heads, head_size, block_size, num_blocks,
                 cs, deswizzle):
    """Independently unpack+dequant one KV side; returns [T, H, head_size]."""
    data_dim = head_size // 2
    scale_dim = head_size // 16
    groups = head_size // 16  # 16 elems per group
    kv_data_off = block_size * heads * data_dim
    kv_scale_off = block_size * heads * scale_dim
    data_count = num_blocks * 2 * kv_data_off

    data_base = kv_data_off if is_v else 0
    scale_base = data_count + (kv_scale_off if is_v else 0)
    data_block_stride = 2 * kv_data_off
    data_tok_stride = heads * data_dim
    data_head_stride = data_dim
    scale_block_stride = 2 * kv_scale_off
    scale_tok_stride = heads * scale_dim
    scale_head_stride = scale_dim

    T = len(tokens)
    slots = np.array(tokens, dtype=np.int64)
    bidx = slots // block_size
    boff = slots % block_size

    out = np.zeros((T, heads, head_size), dtype=np.float32)
    for i in range(T):
        for h in range(heads):
            for g in range(groups):
                # --- fp4 data (8 bytes -> 16 elems), always linear ---
                doff = (data_base + bidx[i] * data_block_stride +
                        h * data_head_stride + boff[i] * data_tok_stride + g * 8)
                b = buf[doff:doff + 8]
                lo = (b & 0xF).astype(np.int64)
                hi = ((b >> 4) & 0xF).astype(np.int64)
                elems = np.empty(16, dtype=np.int64)
                elems[0::2] = lo   # element 2j in low nibble
                elems[1::2] = hi   # element 2j+1 in high nibble
                mag = E2M1_MAG[elems & 7]
                sign = np.where(elems & 8, -1.0, 1.0).astype(np.float32)
                vals = sign * mag
                # --- fp8 e4m3 block scale ---
                if deswizzle:
                    swz = swizzle_scale_offset(int(boff[i]), g, scale_dim)
                    swz_t, swz_s = swz // scale_dim, swz % scale_dim
                    soff = (scale_base + bidx[i] * scale_block_stride +
                            h * scale_head_stride + swz_t * scale_tok_stride +
                            swz_s)
                else:
                    soff = (scale_base + bidx[i] * scale_block_stride +
                            h * scale_head_stride + boff[i] * scale_tok_stride + g)
                sf = e4m3_bytes_to_float(buf[soff:soff + 1])[0]
                out[i, h, g * 16:(g + 1) * 16] = vals * sf * cs
    return out


def rel_l2(recovered, original):
    r = recovered.reshape(-1).astype(np.float64)
    o = original.reshape(-1).astype(np.float64)
    return float(np.linalg.norm(r - o) / (np.linalg.norm(o) + 1e-30))


def run(ext, heads, head_size, block_size, num_blocks, num_tokens, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda"
    key = torch.randn(num_tokens, heads, head_size, dtype=torch.bfloat16,
                      device=dev)
    value = torch.randn(num_tokens, heads, head_size, dtype=torch.bfloat16,
                        device=dev)
    slots = np.random.choice(num_blocks * block_size, size=num_tokens,
                             replace=False)
    slot_mapping = torch.from_numpy(slots.astype(np.int64)).to(dev)

    key_f = key.float().cpu().numpy()
    value_f = value.float().cpu().numpy()
    amax_k = float(np.abs(key_f).max())
    amax_v = float(np.abs(value_f).max())
    cs_k, cs_v = amax_k / 448.0, amax_v / 448.0  # per-tensor scale = amax/448
    k_scale = torch.tensor([cs_k], dtype=torch.float32, device=dev)
    v_scale = torch.tensor([cs_v], dtype=torch.float32, device=dev)

    rows = {}
    for swizzle in (True, False):
        cache = ext.nvfp4_kv_store(key, value, slot_mapping, k_scale, v_scale,
                                   num_blocks, block_size, swizzle)
        torch.cuda.synchronize()
        buf = cache.cpu().numpy().astype(np.uint8)
        rec_k = dequant_side(buf, False, slots, heads, head_size, block_size,
                             num_blocks, cs_k, deswizzle=False)
        rec_v_lin = dequant_side(buf, True, slots, heads, head_size, block_size,
                                 num_blocks, cs_v, deswizzle=False)
        rec_v_dsz = dequant_side(buf, True, slots, heads, head_size, block_size,
                                 num_blocks, cs_v, deswizzle=True)
        rows[swizzle] = dict(
            k=rel_l2(rec_k, key_f),
            v_lin=rel_l2(rec_v_lin, value_f),
            v_dsz=rel_l2(rec_v_dsz, value_f),
        )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-size", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=64)
    ap.add_argument("--num-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kv-heads", type=int, nargs="+", default=[1, 2, 4, 8])
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"# device       : {name}  (compute capability {cap[0]}.{cap[1]})")
    print(f"# torch        : {torch.__version__}  cuda {torch.version.cuda}")
    print(f"# probe        : head_size={args.head_size} block_size="
          f"{args.block_size} num_blocks={args.num_blocks} "
          f"num_tokens={args.num_tokens} seed={args.seed}")
    print(f"# scale        : per-tensor = amax/448  (NHD, random slots)")
    print("# kernel       : verbatim #46329 reshape_and_cache_nvfp4_kernel, "
          "swizzle_v_sf toggled")
    print()

    ext = build_ext()
    print()

    header = ("writer (swizzle_v_sf)      | kv_heads | K rel-L2 | "
              "V rel-L2 (read linear) | V rel-L2 (deswizzled)")
    print(header)
    print("-" * len(header))

    verdict_ok = True
    floor_ref = None
    for heads in args.kv_heads:
        rows = run(ext, heads, args.head_size, args.block_size,
                   args.num_blocks, args.num_tokens, args.seed)
        for swizzle, label in ((True, "STOCK (=true, pre-#46329)"),
                               (False, "#46329 (=false, sm12x)   ")):
            r = rows[swizzle]
            print(f"{label} | {heads:8d} | {r['k']:8.4f} | "
                  f"{r['v_lin']:21.4f} | {r['v_dsz']:.4f}")
            if floor_ref is None:
                floor_ref = r["k"]
        st, fx = rows[True], rows[False]
        # self-check: K must sit near the NVFP4 floor (decode is faithful)
        if not (0.03 <= st["k"] <= 0.20):
            verdict_ok = False
        # stock V read linearly must be far outside the floor (the bug)
        if not (st["v_lin"] > 4.0 * st["k"]):
            verdict_ok = False
        # de-swizzling stock V restores it to the floor (lossless bijection)
        if not (st["v_dsz"] < 2.0 * st["k"]):
            verdict_ok = False
        # #46329 writer: V read linearly is already at the floor (fixed)
        if not (fx["v_lin"] < 2.0 * fx["k"]):
            verdict_ok = False
    print()
    print("INTERPRETATION")
    print("  * STOCK writer + linear read  -> V corrupt (V rel-L2 >> K floor):"
          " this is bug #50084 on consumer Blackwell.")
    print("  * STOCK writer + deswizzled read -> V back at K floor: the swizzle"
          " is a lossless permutation, silently read in the wrong order.")
    print("  * #46329 writer + linear read -> V at K floor: FIXED. The FA2 "
          "sm12x reader gets correctly-ordered V scales.")
    print()
    print("RESULT:", "PASS -- stock-corrupt vs #46329-fixed reproduced"
          if verdict_ok else "FAIL -- see values above")
    return 0 if verdict_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
