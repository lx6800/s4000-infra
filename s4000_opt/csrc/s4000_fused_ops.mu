// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) fused Add+RMSNorm & SiLU+Mul kernels.
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & (WARP_SIZE - 1);
    int wid = threadIdx.x >> 5;
    int num_warps = (blockDim.x + WARP_SIZE - 1) >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < num_warps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

template <typename T>
__device__ __forceinline__ float to_float(T x);

template <>
__device__ __forceinline__ float to_float<__mt_bfloat16>(__mt_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float to_float<__half>(__half x) {
    return __half2float(x);
}

template <typename T>
__device__ __forceinline__ T from_float(float x);

template <>
__device__ __forceinline__ __mt_bfloat16 from_float<__mt_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ __half from_float<__half>(float x) {
    return __float2half_rn(x);
}

// Single-pass vectorized Fused Residual Add + RMSNorm:
//   residual[row, i] = hidden[row, i] + residual[row, i]
//   out[row, i] = rmsnorm(residual[row, :], eps) * weight[i]
// Uses 128-bit (uint4 = 8 x 16-bit) loads/stores when hidden_size % 8 == 0.
template <typename T>
__global__ void fused_add_rmsnorm_vec8_kernel(
    T* __restrict__ out,
    T* __restrict__ residual,
    const T* __restrict__ hidden,
    const T* __restrict__ weight,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int vec_cols = hidden_size >> 3;

    const int64_t row_off = static_cast<int64_t>(row) * vec_cols;
    uint4* res_v = reinterpret_cast<uint4*>(residual) + row_off;
    const uint4* hid_v = reinterpret_cast<const uint4*>(hidden) + row_off;
    uint4* out_v = reinterpret_cast<uint4*>(out) + row_off;
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);

    float local_sq = 0.0f;

    // Pass 1: load hidden + residual, sum in FP32, store updated residual, accumulate sum-of-squares
    for (int i = tid; i < vec_cols; i += stride) {
        uint4 rv = res_v[i];
        uint4 hv = hid_v[i];
        T* r_arr = reinterpret_cast<T*>(&rv);
        const T* h_arr = reinterpret_cast<const T*>(&hv);
        uint4 sum_v;
        T* s_arr = reinterpret_cast<T*>(&sum_v);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = to_float<T>(h_arr[k]) + to_float<T>(r_arr[k]);
            T vt = from_float<T>(v);
            s_arr[k] = vt;
            // Use the stored rounded value for exact consistency with separate Add -> RMSNorm
            float vf = to_float<T>(vt);
            local_sq += vf * vf;
        }
        res_v[i] = sum_v;
    }

    float total_sq = block_reduce_sum(local_sq, smem);
    float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);

    // Pass 2: normalize from L1/L2 hot updated residual * weight -> out
    for (int i = tid; i < vec_cols; i += stride) {
        uint4 rv = res_v[i];
        uint4 wv = w_v[i];
        const T* r_arr = reinterpret_cast<const T*>(&rv);
        const T* w_arr = reinterpret_cast<const T*>(&wv);
        uint4 ov;
        T* o_arr = reinterpret_cast<T*>(&ov);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = to_float<T>(r_arr[k]) * inv_rms * to_float<T>(w_arr[k]);
            o_arr[k] = from_float<T>(val);
        }
        out_v[i] = ov;
    }
}

// Vectorized Fused SiLU + Mul (SwiGLU gate * up):
//   input: [num_tokens, 2 * d]
//   out[row, j] = silu(in[row, j]) * in[row, j + d]
template <typename T>
__global__ void fused_silu_and_mul_vec8_kernel(
    T* __restrict__ out,
    const T* __restrict__ input,
    int d
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int vec_d = d >> 3;

    const uint4* gate_v = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * (2 * d));
    const uint4* up_v = reinterpret_cast<const uint4*>(input + static_cast<int64_t>(row) * (2 * d) + d);
    uint4* out_v = reinterpret_cast<uint4*>(out + static_cast<int64_t>(row) * d);

    for (int i = tid; i < vec_d; i += stride) {
        uint4 gv = gate_v[i];
        uint4 uv = up_v[i];
        const T* g_arr = reinterpret_cast<const T*>(&gv);
        const T* u_arr = reinterpret_cast<const T*>(&uv);
        uint4 ov;
        T* o_arr = reinterpret_cast<T*>(&ov);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = to_float<T>(g_arr[k]);
            float u = to_float<T>(u_arr[k]);
            // Numerically safe SiLU without fast-math: g / (1 + expf(-g))
            float sig = 1.0f / (1.0f + expf(-g));
            o_arr[k] = from_float<T>(g * sig * u);
        }
        out_v[i] = ov;
    }
}

}  // namespace

extern "C" {

int s4000_fused_add_rmsnorm_bf16(
    void* out, void* residual, const void* hidden, const void* weight,
    int num_tokens, int hidden_size, float eps, void* stream
) {
    if ((hidden_size & 7) != 0) return -1;
    int threads = (hidden_size >> 3);
    if (threads > 512) threads = 512;
    if (threads < 64) threads = 64;
    // Round up to warp multiple
    threads = ((threads + 31) / 32) * 32;
    fused_add_rmsnorm_vec8_kernel<__mt_bfloat16><<<num_tokens, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(out),
        reinterpret_cast<__mt_bfloat16*>(residual),
        reinterpret_cast<const __mt_bfloat16*>(hidden),
        reinterpret_cast<const __mt_bfloat16*>(weight),
        hidden_size,
        eps
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_add_rmsnorm_fp16(
    void* out, void* residual, const void* hidden, const void* weight,
    int num_tokens, int hidden_size, float eps, void* stream
) {
    if ((hidden_size & 7) != 0) return -1;
    int threads = (hidden_size >> 3);
    if (threads > 512) threads = 512;
    if (threads < 64) threads = 64;
    threads = ((threads + 31) / 32) * 32;
    fused_add_rmsnorm_vec8_kernel<__half><<<num_tokens, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__half*>(out),
        reinterpret_cast<__half*>(residual),
        reinterpret_cast<const __half*>(hidden),
        reinterpret_cast<const __half*>(weight),
        hidden_size,
        eps
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_silu_and_mul_bf16(
    void* out, const void* input,
    int num_tokens, int d, void* stream
) {
    if ((d & 7) != 0) return -1;
    int threads = (d >> 3);
    if (threads > 512) threads = 512;
    if (threads < 64) threads = 64;
    threads = ((threads + 31) / 32) * 32;
    fused_silu_and_mul_vec8_kernel<__mt_bfloat16><<<num_tokens, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(out),
        reinterpret_cast<const __mt_bfloat16*>(input),
        d
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_silu_and_mul_fp16(
    void* out, const void* input,
    int num_tokens, int d, void* stream
) {
    if ((d & 7) != 0) return -1;
    int threads = (d >> 3);
    if (threads > 512) threads = 512;
    if (threads < 64) threads = 64;
    threads = ((threads + 31) / 32) * 32;
    fused_silu_and_mul_vec8_kernel<__half><<<num_tokens, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__half*>(out),
        reinterpret_cast<const __half*>(input),
        d
    );
    return static_cast<int>(musaGetLastError());
}

}  // extern "C"
