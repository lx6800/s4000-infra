// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Warp-Cooperative W8A16 & W4A16 (group-128) Decode GEMV (v3).
//
// Microarchitectural lesson verified on mp_22 (24 MB L2, 56 MPs, 700 GB/s GDDR6):
//   - Activations X[M, K] (8-80 KB) are already L2/L1-resident at 780 GB/s -> ZERO shared memory
//     and ZERO __syncthreads() barriers beats smem tiling by ~1.8x on mp_22!
//   - Algebraic dequant factoring for W4A16:
//       sum (q_i * s - z * s) * x_i = s * (sum q_i * x_i - z * sum x_i)
//     streaming 1 uint32 (8 nibbles) at a time eliminates float[32] register spills!
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int ROWS_PER_BLOCK = 4; // 4 warps = 128 threads/block, zero smem, max occupancy

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ void unpack_bf16x8(uint4 v, float out[8]) {
    uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint16_t lo = static_cast<uint16_t>(words[i] & 0xFFFFu);
        uint16_t hi = static_cast<uint16_t>(words[i] >> 16);
        out[2 * i]     = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&lo));
        out[2 * i + 1] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&hi));
    }
}

// ============================================================================
// W8A16 Warp-Cooperative Decode GEMV (Zero Smem, Zero Barriers, 8-wide streaming)
// ============================================================================
template <int BM>
__global__ void w8a16_gemv_bf16_kernel(
    __mt_bfloat16* __restrict__ Y,
    const __mt_bfloat16* __restrict__ X,
    const int8_t* __restrict__ W_q,
    const float* __restrict__ scales,
    int M,
    int N,
    int K)
{
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * ROWS_PER_BLOCK + wid;
    if (row >= N) return;

    const int8_t* w_row = W_q + static_cast<int64_t>(row) * K;
    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int k_vec_total = K >> 4; // K / 16
    for (int kv = lane; kv < k_vec_total; kv += WARP_SIZE) {
        uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
        uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};

        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t u = ww[i];
            wf[4 * i + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
            wf[4 * i + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
            wf[4 * i + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
            wf[4 * i + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
        }

        int k_offset = kv << 4;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + k_offset);
                float xf0[8], xf1[8];
                unpack_bf16x8(x_ptr[0], xf0);
                unpack_bf16x8(x_ptr[1], xf1);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sum = fmaf(wf[j], xf0[j], sum);
                    sum = fmaf(wf[j + 8], xf1[j], sum);
                }
                acc[m] += sum;
            }
        }
    }

    float sc = scales[row];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(total * sc);
            }
        }
    }
}

// ============================================================================
// W4A16 Group-128 Warp-Cooperative Decode GEMV (Zero Smem + Algebraic Factoring)
// ============================================================================
template <int BM>
__global__ void w4a16_g128_gemv_bf16_kernel(
    __mt_bfloat16* __restrict__ Y,
    const __mt_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const float* __restrict__ scales,
    const float* __restrict__ zeros,
    int M,
    int N,
    int K)
{
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * ROWS_PER_BLOCK + wid;
    if (row >= N) return;

    int k_bytes = K >> 1;
    int num_groups = K >> 7;
    const uint8_t* w_row = W_q + static_cast<int64_t>(row) * k_bytes;
    const float* sc_row  = scales + static_cast<int64_t>(row) * num_groups;
    const float* zp_row  = zeros + static_cast<int64_t>(row) * num_groups;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    int k_vec32 = K >> 5; // K / 32
    for (int kv = lane; kv < k_vec32; kv += WARP_SIZE) {
        int group_idx = kv >> 2;
        float sc = sc_row[group_idx];
        float zp = zp_row[group_idx];

        uint4 wv = reinterpret_cast<const uint4*>(w_row)[kv];
        uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        int k_offset = kv << 5;

        float dot_q[BM];
        float sum_x[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            dot_q[m] = 0.0f;
            sum_x[m] = 0.0f;
        }

        // Stream 1 uint32 (8 nibbles) at a time -> ZERO register spill!
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t u = ww[c];
            float q0 = static_cast<float>( u        & 0xFu);
            float q1 = static_cast<float>((u >>  4) & 0xFu);
            float q2 = static_cast<float>((u >>  8) & 0xFu);
            float q3 = static_cast<float>((u >> 12) & 0xFu);
            float q4 = static_cast<float>((u >> 16) & 0xFu);
            float q5 = static_cast<float>((u >> 20) & 0xFu);
            float q6 = static_cast<float>((u >> 24) & 0xFu);
            float q7 = static_cast<float>((u >> 28) & 0xFu);

#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * K + k_offset + (c << 3));
                    float xf[8];
                    unpack_bf16x8(*xp, xf);
                    dot_q[m] = fmaf(q0, xf[0], dot_q[m]);
                    dot_q[m] = fmaf(q1, xf[1], dot_q[m]);
                    dot_q[m] = fmaf(q2, xf[2], dot_q[m]);
                    dot_q[m] = fmaf(q3, xf[3], dot_q[m]);
                    dot_q[m] = fmaf(q4, xf[4], dot_q[m]);
                    dot_q[m] = fmaf(q5, xf[5], dot_q[m]);
                    dot_q[m] = fmaf(q6, xf[6], dot_q[m]);
                    dot_q[m] = fmaf(q7, xf[7], dot_q[m]);
                    sum_x[m] += (xf[0] + xf[1] + xf[2] + xf[3]) + (xf[4] + xf[5] + xf[6] + xf[7]);
                }
            }
        }

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                acc[m] = fmaf(sc, fmaf(-zp, sum_x[m], dot_q[m]), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float total = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[static_cast<int64_t>(m) * N + row] = __float2bfloat16(total);
            }
        }
    }
}

} // namespace

extern "C" {

int s4000_w8a16_gemv_bf16(
    void* Y,
    const void* X,
    const void* W_q,
    const void* scales,
    int M,
    int N,
    int K,
    void* stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) return -1;
    int blocks = (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    int threads = ROWS_PER_BLOCK * WARP_SIZE;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    auto* y_p = reinterpret_cast<__mt_bfloat16*>(Y);
    const auto* x_p = reinterpret_cast<const __mt_bfloat16*>(X);
    const auto* w_p = reinterpret_cast<const int8_t*>(W_q);
    const auto* sc_p = reinterpret_cast<const float*>(scales);

    if (M == 1) {
        w8a16_gemv_bf16_kernel<1><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, M, N, K);
    } else if (M <= 2) {
        w8a16_gemv_bf16_kernel<2><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, M, N, K);
    } else if (M <= 4) {
        w8a16_gemv_bf16_kernel<4><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, M, N, K);
    } else if (M <= 8) {
        w8a16_gemv_bf16_kernel<8><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, M, N, K);
    } else {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int bm = (M - m0 < 8) ? (M - m0) : 8;
            w8a16_gemv_bf16_kernel<8><<<blocks, threads, 0, s>>>(
                y_p + static_cast<int64_t>(m0) * N,
                x_p + static_cast<int64_t>(m0) * K,
                w_p, sc_p, bm, N, K);
        }
    }
    return static_cast<int>(musaGetLastError());
}

int s4000_w4a16_g128_gemv_bf16(
    void* Y,
    const void* X,
    const void* W_q,
    const void* scales,
    const void* zeros,
    int M,
    int N,
    int K,
    void* stream)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return -1;
    int blocks = (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;
    int threads = ROWS_PER_BLOCK * WARP_SIZE;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    auto* y_p = reinterpret_cast<__mt_bfloat16*>(Y);
    const auto* x_p = reinterpret_cast<const __mt_bfloat16*>(X);
    const auto* w_p = reinterpret_cast<const uint8_t*>(W_q);
    const auto* sc_p = reinterpret_cast<const float*>(scales);
    const auto* zp_p = reinterpret_cast<const float*>(zeros);

    if (M == 1) {
        w4a16_g128_gemv_bf16_kernel<1><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, zp_p, M, N, K);
    } else if (M <= 2) {
        w4a16_g128_gemv_bf16_kernel<2><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, zp_p, M, N, K);
    } else if (M <= 4) {
        w4a16_g128_gemv_bf16_kernel<4><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, zp_p, M, N, K);
    } else if (M <= 8) {
        w4a16_g128_gemv_bf16_kernel<8><<<blocks, threads, 0, s>>>(y_p, x_p, w_p, sc_p, zp_p, M, N, K);
    } else {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int bm = (M - m0 < 8) ? (M - m0) : 8;
            w4a16_g128_gemv_bf16_kernel<8><<<blocks, threads, 0, s>>>(
                y_p + static_cast<int64_t>(m0) * N,
                x_p + static_cast<int64_t>(m0) * K,
                w_p, sc_p, zp_p, bm, N, K);
        }
    }
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
