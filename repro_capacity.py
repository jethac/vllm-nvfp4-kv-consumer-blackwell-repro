#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
The capability side of PR #46329: NVFP4 KV cache ~3.4-3.6x KV-token capacity vs
bf16 on consumer Blackwell, with needle-retrieval == bf16.

Two things:

1. A model-free capacity calculator (runs anywhere). NVFP4 KV stores each cache
   element as a 4-bit E2M1 value plus one FP8 (E4M3) block scale shared by every
   16 elements:  4 + 8/16 = 4.5 bits/element, vs bf16's 16 bits/element.
   The ratio 16 / 4.5 = 3.556x is the exact capacity headline #46329 reports,
   and it matches the measured serve number below (theory == measurement).

2. The `--serve-cmd` printer emits the exact `vllm serve` command that
   exercises the real #46329 path on an sm120/sm121 box with a big-enough GPU
   (RTX 5090 32GB / RTX PRO 6000). Requires the built stack (see README) and a
   calibrated NVFP4-KV checkpoint (llm-compressor #2845).

Measured cert numbers (cited, not recomputed here -- from jethac's DiffusionGemma
per-page NVFP4-KV certification, fullcert_20260728):
  * KV capacity 3.556x: bf16 35,062 tokens vs nvfp4 124,669 tokens
    @ gpu-memory-utilization 0.6, max_model_len 6596, head_dim 512.
  * Needle / passkey retrieval == bf16 at the collapse cell (McNemar p=1.0).
  * AR Gemma family 3.4-3.6x across sizes.
  * sm121 (GB10): TechPrototyper's public round-trip in issue #50084 confirms
    the same V-scale signature and the same fix applies.
"""
import argparse

NVFP4_DATA_BITS = 4          # E2M1 per element
NVFP4_SF_BITS = 8            # E4M3 block scale ...
NVFP4_SF_BLOCK = 16          # ... shared per 16 elements
BF16_BITS = 16


def bits_per_elem(fmt):
    if fmt == "bf16":
        return float(BF16_BITS)
    if fmt == "nvfp4":
        return NVFP4_DATA_BITS + NVFP4_SF_BITS / NVFP4_SF_BLOCK
    raise ValueError(fmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-layers", type=int, default=48)
    ap.add_argument("--num-kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=256,
                    help="effective KV head_dim (Gemma-4 vo=256)")
    ap.add_argument("--serve-cmd", metavar="MODEL", default=None,
                    help="print the vllm serve command for MODEL and exit")
    args = ap.parse_args()

    if args.serve_cmd:
        print("# Exercise the real #46329 path (needs the built stack + a")
        print("# calibrated NVFP4-KV checkpoint). On RTX 5090 / RTX PRO 6000:")
        print(f"vllm serve {args.serve_cmd} \\")
        print("  --kv-cache-dtype nvfp4 \\")
        print("  --attention-backend FLASHINFER \\")
        print("  --gpu-memory-utilization 0.9 \\")
        print("  --max-model-len 65536")
        print()
        print("# Then compare --kv-cache-dtype auto (bf16) at the same GPU mem")
        print("# util: the nvfp4 run admits ~3.4-3.6x more KV tokens before OOM,")
        print("# and passkey/needle retrieval matches the bf16 run.")
        return

    b16 = bits_per_elem("bf16")
    nv = bits_per_elem("nvfp4")
    ratio = b16 / nv

    # per-token KV footprint = 2 (K and V) * layers * kv_heads * head_dim * bits
    def per_tok_bytes(fmt):
        return 2 * args.num_layers * args.num_kv_heads * args.head_dim * \
            bits_per_elem(fmt) / 8.0

    bf = per_tok_bytes("bf16")
    n4 = per_tok_bytes("nvfp4")

    print("NVFP4 KV storage format")
    print(f"  bf16              : {b16:.3f} bits/element")
    print(f"  nvfp4  (4b E2M1 + 8b E4M3 scale / 16 elems)"
          f" : {nv:.3f} bits/element")
    print(f"  capacity ratio    : {b16:.0f} / {nv:.1f} = {ratio:.3f}x")
    print()
    print(f"Per-token KV footprint  (layers={args.num_layers}, "
          f"kv_heads={args.num_kv_heads}, head_dim={args.head_dim})")
    print(f"  bf16   : {bf/1024:.2f} KiB/token")
    print(f"  nvfp4  : {n4/1024:.2f} KiB/token")
    print(f"  ratio  : {bf/n4:.3f}x more tokens per GiB")
    print()
    print("MEASURED (cited, jethac DG per-page cert fullcert_20260728):")
    print("  3.556x -> bf16 35,062 tok vs nvfp4 124,669 tok "
          "(gmu 0.6, max_model_len 6596, head_dim 512)")
    print("  needle/passkey retrieval == bf16 (McNemar p=1.0)")
    print()
    print(f"Theory {ratio:.3f}x == measured 3.556x  ->  the capacity headline "
          "is the format, not a benchmark artifact.")


if __name__ == "__main__":
    main()
