// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Multi-LoRA Punica SGMV Serving Kernels.
//
// Enables a single base LLM to serve 16-64 distinct LoRA adapters concurrently within
// one heterogeneous batch in ONLY TWO kernel launches (Shrink + Expand-Add), eliminating
// per-adapter Python slicing, padding, and sequential GEMM dispatch overhead.
//
// Math per token t with adapter a = adapter_ids[t]:
//   1. Shrink:     tmp[t, r] = sum_k X[t, k] * A[a, r, k]                 (r in 0..R-1)
//   2. Expand-Add: Y[t, n]  += lora_scale[a] * sum_r tmp[t, r] * B[a, n, r] (n in 0..N-1)
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = static_cast<uint16_t>(w[i] & 0xFFFFu);
        uint16_t hi = static_cast<uint16_t>(w[i] >> 16);
        out[2 * i]     = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&lo));
        out[2 * i + 1] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&hi));
    }
}

// ============================================================================
// Kernel 1: Punica SGMV Shrink: tmp[T, R] = X[T, K] @ A[adapter[t], R, K]^T
//   Grid: (T, R / 4), Block: 128 threads (4 warps -> 4 rank outputs per block!)
//   128-bit coalesced uint4 loads on both X and A!
// ============================================================================
__global__ void punica_sgmv_shrink_kernel(
    float* __restrict__ tmp,                 // [T, R] float32 intermediate
    const __mt_bfloat16* __restrict__ X,     // [T, K] bfloat16
    const __mt_bfloat16* __restrict__ A_all, // [num_adapters, R, K] bfloat16
    const int32_t* __restrict__ adapter_ids, // [T] int32 (-1 = no LoRA)
    int T,
    int K,
    int R)
{
    int tok  = blockIdx.x;
    int wid  = threadIdx.x >> 5;  // 0..3
    int lane = threadIdx.x & 31;  // 0..31
    int r    = blockIdx.y * 4 + wid;
    if (tok >= T || r >= R) return;

    int32_t aid = adapter_ids[tok];
    if (aid < 0) {
        if (lane == 0) tmp[static_cast<int64_t>(tok) * R + r] = 0.0f;
        return;
    }

    const uint4* x_row = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok) * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A_all + (static_cast<int64_t>(aid) * R + r) * K);
    int k_vec = K >> 3;

    float acc = 0.0f;
    for (int v = lane; v < k_vec; v += WARP_SIZE) {
        float xf[8], af[8];
        unpack_bf16x8(x_row[v], xf);
        unpack_bf16x8(a_row[v], af);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc = fmaf(xf[j], af[j], acc);
        }
    }
    float total = warp_reduce_sum(acc);
    if (lane == 0) {
        tmp[static_cast<int64_t>(tok) * R + r] = total;
    }
}

// ============================================================================
// Kernel 2: Punica SGMV Expand-Add: Y[t, n] += scale[aid] * sum_r tmp[t, r] * B[aid, n, r]
//   B_all layout: [num_adapters, N, R] (or [num_adapters, R, N] for coalesced N!)
//   NOTE: Storing B_all as [num_adapters, R, N] makes warp reads along N 100% coalesced!
//   Grid: ((N + 255) / 256, T), Block: 256 threads
//   Shared memory holds tmp[t, 0..R-1] (at R=64: only 256 bytes!)
// ============================================================================
template <int MAX_R>
__global__ void punica_sgmv_expand_add_kernel(
    __mt_bfloat16* __restrict__ Y,           // [T, N] bfloat16 (accumulated in-place!)
    const float* __restrict__ tmp,           // [T, R] float32
    const __mt_bfloat16* __restrict__ B_all, // [num_adapters, R, N] bfloat16 (coalesced along N!)
    const float* __restrict__ scales,        // [num_adapters] float32 (alpha / rank)
    const int32_t* __restrict__ adapter_ids, // [T] int32
    int T,
    int N,
    int R)
{
    int tok = blockIdx.y;
    int n   = blockIdx.x * blockDim.x + threadIdx.x;
    int tid = threadIdx.x;

    int32_t aid = adapter_ids[tok];
    if (aid < 0) return;

    __shared__ float smem_tmp[MAX_R];
    if (tid < R) {
        smem_tmp[tid] = tmp[static_cast<int64_t>(tok) * R + tid] * scales[aid];
    }
    __syncthreads();

    if (n >= N) return;

    const __mt_bfloat16* b_adapter = B_all + static_cast<int64_t>(aid) * R * N + n;
    float acc = 0.0f;
#pragma unroll 8
    for (int r = 0; r < R; ++r) {
        float bv = __bfloat162float(b_adapter[static_cast<int64_t>(r) * N]);
        acc = fmaf(smem_tmp[r], bv, acc);
    }

    int64_t y_idx = static_cast<int64_t>(tok) * N + n;
    float y_cur = __bfloat162float(Y[y_idx]);
    Y[y_idx] = __float2bfloat16(y_cur + acc);
}

} // namespace

extern "C" {

int s4000_punica_sgmv_bf16(
    void* Y,
    void* tmp_scratch,
    const void* X,
    const void* A_all,
    const void* B_all_rn,
    const void* scales,
    const void* adapter_ids,
    int T,
    int K,
    int N,
    int R,
    void* stream)
{
    if (T <= 0 || K <= 0 || N <= 0 || R <= 0 || (K & 7) != 0 || R > 128) return -1;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    dim3 grid1(T, (R + 3) / 4);
    punica_sgmv_shrink_kernel<<<grid1, 128, 0, s>>>(
        reinterpret_cast<float*>(tmp_scratch),
        reinterpret_cast<const __mt_bfloat16*>(X),
        reinterpret_cast<const __mt_bfloat16*>(A_all),
        reinterpret_cast<const int32_t*>(adapter_ids),
        T, K, R);

    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    dim3 grid2((N + 255) / 256, T);
    if (R <= 64) {
        punica_sgmv_expand_add_kernel<64><<<grid2, 256, 0, s>>>(
            reinterpret_cast<__mt_bfloat16*>(Y),
            reinterpret_cast<const float*>(tmp_scratch),
            reinterpret_cast<const __mt_bfloat16*>(B_all_rn),
            reinterpret_cast<const float*>(scales),
            reinterpret_cast<const int32_t*>(adapter_ids),
            T, N, R);
    } else {
        punica_sgmv_expand_add_kernel<128><<<grid2, 256, 0, s>>>(
            reinterpret_cast<__mt_bfloat16*>(Y),
            reinterpret_cast<const float*>(tmp_scratch),
            reinterpret_cast<const __mt_bfloat16*>(B_all_rn),
            reinterpret_cast<const float*>(scales),
            reinterpret_cast<const int32_t*>(adapter_ids),
            T, N, R);
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
