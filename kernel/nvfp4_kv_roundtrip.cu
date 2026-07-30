// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Standalone, model-free harness around vLLM PR #46329's NVFP4 KV store kernel.
//
// The device kernel `reshape_and_cache_nvfp4_kernel` below is copied VERBATIM
// from PR #46329 (jethac/vllm @ bd1e1596f, file
// csrc/libtorch_stable/nvfp4_kv_cache_kernels.cu, kernel-template portion,
// sha256 of the source file = 552664b3...ca0c29). Only the torch::stable
// dispatch wrapper is replaced with a plain-ATen launcher so we can drive the
// kernel's `swizzle_v_sf` parameter directly from Python.
//
//   * swizzle_v_sf = true   == the STOCK / pre-#46329 behaviour (V block scales
//                              written in the SM100 trtllm-gen 4x4 swizzle,
//                              unconditionally -- this is bug #50084).
//   * swizzle_v_sf = false  == the #46329 fix on sm120/sm121 (V block scales
//                              written LINEARLY, which the FlashInfer FA2 paged
//                              reader requires).
//
// This lets a single build on one sm120 box reproduce the stock-corrupt vs
// #46329-fixed contrast, model-free, exactly mirroring the Table-1 round-trip
// methodology posted by seanyourhighness and TechPrototyper in issue #50084.

// Re-enable CUDA half/bf16 conversion operators that torch cpp_extension
// disables via -D__CUDA_NO_*; the vendored nvfp4 device code needs them.
#undef __CUDA_NO_HALF_OPERATORS__
#undef __CUDA_NO_HALF_CONVERSIONS__
#undef __CUDA_NO_BFLOAT16_CONVERSIONS__
#undef __CUDA_NO_HALF2_OPERATORS__

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#define NVFP4_ENABLE_ELTS16 1
#include "nvfp4_utils.cuh"

namespace vllm {

// ---------------------------------------------------------------------------
// BEGIN verbatim copy from #46329 nvfp4_kv_cache_kernels.cu (kernel template)
// ---------------------------------------------------------------------------

// Compute swizzled scale offset for SM100 trtllm-gen MHA kernel.
__device__ __forceinline__ int swizzle_scale_offset(int t, int s,
                                                    int scale_dim) {
  int s_group = scale_dim / 4;
  int swizzled_t = (t / 4) * 4 + (s / s_group);
  int swizzled_s = (s % s_group) * 4 + (t % 4);
  return swizzled_t * scale_dim + swizzled_s;
}

template <typename scalar_t>
__global__ void reshape_and_cache_nvfp4_kernel(
    const scalar_t* __restrict__ key,      // [num_tokens, num_heads, head_size]
    const scalar_t* __restrict__ value,    // [num_tokens, num_heads, head_size]
    uint8_t* __restrict__ key_data_cache,  // data region for K
    uint8_t* __restrict__ value_data_cache,    // data region for V
    uint8_t* __restrict__ key_scale_cache,     // scale region for K
    uint8_t* __restrict__ value_scale_cache,   // scale region for V
    const int64_t* __restrict__ slot_mapping,  // [num_actual_tokens]
    const float* __restrict__ k_scale_ptr,     // pointer to checkpoint k_scale
    const float* __restrict__ v_scale_ptr,     // pointer to checkpoint v_scale
    const int64_t key_stride, const int64_t value_stride, const int num_heads,
    const int head_size, const int block_size,
    const int64_t data_block_stride, const int64_t data_head_stride,
    const int64_t data_block_offset_stride, const int64_t scale_block_stride,
    const int64_t scale_head_stride, const int64_t scale_block_offset_stride,
    const bool swizzle_v_sf) {
  using CudaType = typename CUDATypeConverter<scalar_t>::Type;
  using PVec = PackedVec<CudaType, CVT_FP4_PACK16>;

  static constexpr int ELTS = CVT_FP4_ELTS_PER_THREAD;  // 16 or 8
  static constexpr int THREADS_PER_SF = CVT_FP4_SF_VEC_SIZE / ELTS;

  const int64_t token_idx = blockIdx.x;
  const int64_t slot_idx = slot_mapping[token_idx];
  if (slot_idx < 0) return;

  const int64_t block_idx = slot_idx / block_size;
  const int block_offset = static_cast<int>(slot_idx % block_size);

  const int scale_dim = head_size / 16;
  const int groups_per_head = head_size / CVT_FP4_SF_VEC_SIZE;

  const int total_groups = num_heads * groups_per_head;
  const int tid = threadIdx.x;
  const int num_thread_groups = blockDim.x / THREADS_PER_SF;
  const int tg_id = tid / THREADS_PER_SF;
  const int tg_lane = tid % THREADS_PER_SF;

#pragma unroll
  for (int kv = 0; kv < 2; kv++) {
    const scalar_t* __restrict__ src = (kv == 0) ? key : value;
    const float global_scale = 1.0f / ((kv == 0) ? *k_scale_ptr : *v_scale_ptr);
    const int64_t src_stride = (kv == 0) ? key_stride : value_stride;
    uint8_t* __restrict__ data_cache =
        (kv == 0) ? key_data_cache : value_data_cache;
    uint8_t* __restrict__ sc_cache =
        (kv == 0) ? key_scale_cache : value_scale_cache;

    const CudaType* __restrict__ token_src =
        reinterpret_cast<const CudaType*>(src) + token_idx * src_stride;

    uint8_t* __restrict__ data_block =
        data_cache + block_idx * data_block_stride;
    uint8_t* __restrict__ scale_block =
        sc_cache + block_idx * scale_block_stride;

    for (int g = tg_id; g < total_groups; g += num_thread_groups) {
      const int head = g / groups_per_head;
      const int group_in_head = g % groups_per_head;

      PVec in_vec;
      const CudaType* __restrict__ src_ptr =
          token_src + head * head_size + group_in_head * CVT_FP4_SF_VEC_SIZE +
          tg_lane * ELTS;

#pragma unroll
      for (int i = 0; i < ELTS / 2; i++) {
        in_vec.elts[i] = reinterpret_cast<
            const typename PackedTypeConverter<CudaType>::Type*>(src_ptr)[i];
      }

      uint8_t sf_val;
      uint8_t* sf_out_ptr = (tg_lane == 0) ? &sf_val : nullptr;

      fp4_packed_t packed = cvt_warp_fp16_to_fp4<CudaType, THREADS_PER_SF>(
          in_vec, global_scale, sf_out_ptr);

      uint8_t* __restrict__ data_dst = data_block + head * data_head_stride +
                                       block_offset * data_block_offset_stride;

#if CVT_FP4_PACK16
      {
        int data_byte_offset = group_in_head * 8;
        reinterpret_cast<uint64_t*>(data_dst + data_byte_offset)[0] =
            (uint64_t(packed.hi) << 32) | uint64_t(packed.lo);
      }
#else
      {
        int data_byte_offset =
            group_in_head * CVT_FP4_SF_VEC_SIZE / 2 + tg_lane * ELTS / 2;
        reinterpret_cast<uint32_t*>(data_dst + data_byte_offset)[0] = packed;
      }
#endif

      if (sf_out_ptr != nullptr) {
        int scale_idx = group_in_head;
        uint8_t* __restrict__ scale_dst;
        if (kv == 0 || !swizzle_v_sf) {
          scale_dst = scale_block + head * scale_head_stride +
                      block_offset * scale_block_offset_stride + scale_idx;
        } else {
          int swizzled_offset =
              swizzle_scale_offset(block_offset, scale_idx, scale_dim);
          int swizzled_t = swizzled_offset / scale_dim;
          int swizzled_s = swizzled_offset % scale_dim;
          scale_dst = scale_block + head * scale_head_stride +
                      swizzled_t * scale_block_offset_stride + swizzled_s;
        }
        *scale_dst = sf_val;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// END verbatim copy
// ---------------------------------------------------------------------------

}  // namespace vllm

// Plain-ATen launcher. Sets up the #46329 "contiguous_layout" (NHD
// [all-data | all-SF]) buffer regions exactly as the PR's dispatch function
// does for sm120/sm121, then launches the verbatim kernel with a
// Python-controlled `swizzle_v_sf`.
//
// Returns the single packed uint8 cache buffer:
//   [ K_data | V_data (per block) ... | K_scale | V_scale (per block) ... ]
// with strides:
//   data:  block=2*kv_data_off,  token=num_heads*data_dim,  head=data_dim
//   scale: block=2*kv_scale_off, token=num_heads*scale_dim, head=scale_dim
torch::Tensor nvfp4_kv_store(torch::Tensor key,    // [num_tokens, H, D] bf16
                             torch::Tensor value,  // [num_tokens, H, D] bf16
                             torch::Tensor slot_mapping,  // [num_tokens] int64
                             torch::Tensor k_scale,       // [1] float32
                             torch::Tensor v_scale,       // [1] float32
                             int64_t num_blocks, int64_t block_size,
                             bool swizzle_v_sf) {
  TORCH_CHECK(key.scalar_type() == at::kBFloat16, "key must be bf16");
  TORCH_CHECK(key.is_cuda() && value.is_cuda(), "key/value must be CUDA");
  const int num_tokens = slot_mapping.size(0);
  const int num_heads = key.size(1);
  const int head_size = key.size(2);
  const int data_dim = head_size / 2;
  const int scale_dim = head_size / 16;
  TORCH_CHECK(head_size % 16 == 0, "head_size must be divisible by 16");

  const int64_t kv_data_off = (int64_t)block_size * num_heads * data_dim;
  const int64_t kv_scale_off = (int64_t)block_size * num_heads * scale_dim;
  const int64_t data_count = num_blocks * 2 * kv_data_off;
  const int64_t scale_count = num_blocks * 2 * kv_scale_off;

  auto opts =
      torch::TensorOptions().dtype(torch::kUInt8).device(key.device());
  torch::Tensor cache = torch::zeros({data_count + scale_count}, opts);
  uint8_t* buf = cache.data_ptr<uint8_t>();

  uint8_t* key_data_cache = buf;
  uint8_t* value_data_cache = buf + kv_data_off;
  uint8_t* key_scale_ptr = buf + data_count;
  uint8_t* value_scale_ptr = buf + data_count + kv_scale_off;

  const int64_t data_block_stride = 2 * kv_data_off;
  const int64_t data_head_stride = data_dim;
  const int64_t data_block_offset_stride = (int64_t)num_heads * data_dim;
  const int64_t scale_block_stride = 2 * kv_scale_off;
  const int64_t scale_head_stride = scale_dim;
  const int64_t scale_block_offset_stride = (int64_t)num_heads * scale_dim;

  int groups_per_head = head_size / CVT_FP4_SF_VEC_SIZE;
  int total_groups = num_heads * groups_per_head;
  constexpr int THREADS_PER_SF = CVT_FP4_SF_VEC_SIZE / CVT_FP4_ELTS_PER_THREAD;
  int num_threads = std::min(total_groups * THREADS_PER_SF, 512);
  num_threads = ((num_threads + 31) / 32) * 32;

  dim3 grid(num_tokens);
  dim3 block(num_threads);
  auto stream = at::cuda::getCurrentCUDAStream();

  vllm::reshape_and_cache_nvfp4_kernel<at::BFloat16><<<grid, block, 0, stream>>>(
      key.data_ptr<at::BFloat16>(), value.data_ptr<at::BFloat16>(),
      key_data_cache, value_data_cache, key_scale_ptr, value_scale_ptr,
      slot_mapping.data_ptr<int64_t>(), k_scale.data_ptr<float>(),
      v_scale.data_ptr<float>(), key.stride(0), value.stride(0), num_heads,
      head_size, (int)block_size, data_block_stride, data_head_stride,
      data_block_offset_stride, scale_block_stride, scale_head_stride,
      scale_block_offset_stride, swizzle_v_sf);
  C10_CUDA_CHECK(cudaGetLastError());
  return cache;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nvfp4_kv_store", &nvfp4_kv_store,
        "NVFP4 KV store (verbatim #46329 kernel, swizzle_v_sf toggle)");
}
