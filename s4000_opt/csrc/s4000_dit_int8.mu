// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) INT8 Video-DiT Engine (Wan2.2 / Flux style).
// Built for non-FP8 mp_22 GPUs:
//   1. Fused AdaLN-Zero (LayerNorm + Scale/Shift Modulate) + Dynamic Per-Token INT8 Quant
//      (collapses 4 memory passes over [T, H] into 1 coalesced uint4 pass).
//   2. Fused Gate-Residual + Next-Stage AdaLN-Zero Modulate
//      (updates residual = residual + gate * y and immediately outputs modulated next-stage input).
//   3. Zero-Division 3D Spatiotemporal DiT RoPE (T, H, W axes for Wan2.2-style video tokens).
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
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

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < num_warps) ? smem[lane] : 0.0f;
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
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

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __mt_bfloat16 b0 = __float2bfloat16(in[2 * i]);
        __mt_bfloat16 b1 = __float2bfloat16(in[2 * i + 1]);
        uint16_t lo = *reinterpret_cast<const uint16_t*>(&b0);
        uint16_t hi = *reinterpret_cast<const uint16_t*>(&b1);
        w[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint2 pack_i8x8(const float in[8], float inv_sc) {
    uint32_t w[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        int32_t q0 = max(-127, min(127, __float2int_rn(in[i * 4 + 0] * inv_sc)));
        int32_t q1 = max(-127, min(127, __float2int_rn(in[i * 4 + 1] * inv_sc)));
        int32_t q2 = max(-127, min(127, __float2int_rn(in[i * 4 + 2] * inv_sc)));
        int32_t q3 = max(-127, min(127, __float2int_rn(in[i * 4 + 3] * inv_sc)));
        w[i] = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
             | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
    }
    return make_uint2(w[0], w[1]);
}

// ============================================================================
// Kernel 1: Fused AdaLN-Zero (LayerNorm + Scale/Shift Modulate) + Dynamic INT8 Quant
//   x: [T, H] bfloat16 (H % 8 == 0, H <= 8192)
//   shift, scale: [H] bfloat16 (broadcast across T, standard DiT timestep conditioning)
//   out_i8: [T, H] int8
//   out_scales: [T] float32
//   (optional) out_bf16: [T, H] bfloat16 if non-null
// Uses shared memory cache of row x[t, :] so global memory is read STRICTLY ONCE!
// ============================================================================
__global__ void fused_adaln_modulate_int8_kernel(
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    __mt_bfloat16* __restrict__ out_bf16,
    const __mt_bfloat16* __restrict__ x,
    const __mt_bfloat16* __restrict__ shift,
    const __mt_bfloat16* __restrict__ scale,
    int H,
    float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_vec = H >> 3;

    __shared__ float smem_red[32];
    extern __shared__ float smem_mod[]; // H floats for modulated values (at H=3072: 12 KB!)

    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * H);
    const uint4* sh_p  = reinterpret_cast<const uint4*>(shift);
    const uint4* sc_p  = reinterpret_cast<const uint4*>(scale);

    // Pass 1: Read x once into smem_mod (temporary raw float) and compute sum + sum_sq
    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float xf[8];
        unpack_bf16x8(x_row[v], xf);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            smem_mod[base + j] = xf[j];
            local_sum += xf[j];
            local_sq  = fmaf(xf[j], xf[j], local_sq);
        }
    }

    float mean = block_reduce_sum(local_sum, smem_red) / static_cast<float>(H);
    float mean_sq = block_reduce_sum(local_sq, smem_red) / static_cast<float>(H);
    float inv_std = rsqrtf(fmaxf(mean_sq - mean * mean, 0.0f) + eps);

    // Pass 2 (in smem): Modulate + compute row absmax for symmetric INT8 quant
    float local_amax = 0.0f;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float shf[8], scf[8], mf[8];
        unpack_bf16x8(sh_p[v], shf);
        unpack_bf16x8(sc_p[v], scf);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float norm = (smem_mod[base + j] - mean) * inv_std;
            float mod  = fmaf(norm, 1.0f + scf[j], shf[j]);
            smem_mod[base + j] = mod;
            mf[j] = mod;
            local_amax = fmaxf(local_amax, fabsf(mod));
        }
        if (out_bf16 != nullptr) {
            reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(row) * H)[v] = pack_bf16x8(mf);
        }
    }

    float amax = block_reduce_max(local_amax, smem_red);
    float row_sc = fmaxf(amax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / row_sc;
    if (tid == 0) {
        out_scales[row] = row_sc;
    }

    // Pass 3 (in smem -> coalesced uint2 int8 write)
    uint2* dst_i8 = reinterpret_cast<uint2*>(out_i8 + static_cast<int64_t>(row) * H);
    for (int v = tid; v < num_vec; v += blockDim.x) {
        int base = v << 3;
        float mf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) mf[j] = smem_mod[base + j];
        dst_i8[v] = pack_i8x8(mf, inv_sc);
    }
}

// ============================================================================
// Kernel 2: Fused Gate-Residual + Next-Stage AdaLN-Zero Modulate + INT8 Quant
//   residual[t, h] = residual[t, h] + gate[h] * proj[t, h]   (updated in-place!)
//   out_i8[t, h], out_scales[t] = quant_int8(LayerNorm(residual) * (1 + scale2) + shift2)
// Collapses 5 full-tensor passes into ONE kernel!
// ============================================================================
__global__ void fused_gate_res_adaln_int8_kernel(
    __mt_bfloat16* __restrict__ residual,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scales,
    __mt_bfloat16* __restrict__ out_bf16,
    const __mt_bfloat16* __restrict__ proj,
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ shift2,
    const __mt_bfloat16* __restrict__ scale2,
    int H,
    float eps)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int num_vec = H >> 3;

    __shared__ float smem_red[32];
    extern __shared__ float smem_buf[];

    uint4* res_row = reinterpret_cast<uint4*>(residual + static_cast<int64_t>(row) * H);
    const uint4* prj_row = reinterpret_cast<const uint4*>(proj + static_cast<int64_t>(row) * H);
    const uint4* gt_p = reinterpret_cast<const uint4*>(gate);
    const uint4* sh_p = reinterpret_cast<const uint4*>(shift2);
    const uint4* sc_p = reinterpret_cast<const uint4*>(scale2);

    float local_sum = 0.0f;
    float local_sq  = 0.0f;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float rf[8], pf[8], gf[8], nf[8];
        unpack_bf16x8(res_row[v], rf);
        unpack_bf16x8(prj_row[v], pf);
        unpack_bf16x8(gt_p[v], gf);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float updated = fmaf(gf[j], pf[j], rf[j]);
            nf[j] = updated;
            smem_buf[base + j] = updated;
            local_sum += updated;
            local_sq  = fmaf(updated, updated, local_sq);
        }
        res_row[v] = pack_bf16x8(nf);
    }

    float mean = block_reduce_sum(local_sum, smem_red) / static_cast<float>(H);
    float mean_sq = block_reduce_sum(local_sq, smem_red) / static_cast<float>(H);
    float inv_std = rsqrtf(fmaxf(mean_sq - mean * mean, 0.0f) + eps);

    float local_amax = 0.0f;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float shf[8], scf[8], mf[8];
        unpack_bf16x8(sh_p[v], shf);
        unpack_bf16x8(sc_p[v], scf);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float norm = (smem_buf[base + j] - mean) * inv_std;
            float mod  = fmaf(norm, 1.0f + scf[j], shf[j]);
            smem_buf[base + j] = mod;
            mf[j] = mod;
            local_amax = fmaxf(local_amax, fabsf(mod));
        }
        if (out_bf16 != nullptr) {
            reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(row) * H)[v] = pack_bf16x8(mf);
        }
    }

    float amax = block_reduce_max(local_amax, smem_red);
    float row_sc = fmaxf(amax / 127.0f, 1e-8f);
    float inv_sc = 1.0f / row_sc;
    if (tid == 0) {
        out_scales[row] = row_sc;
    }

    uint2* dst_i8 = reinterpret_cast<uint2*>(out_i8 + static_cast<int64_t>(row) * H);
    for (int v = tid; v < num_vec; v += blockDim.x) {
        int base = v << 3;
        float mf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) mf[j] = smem_buf[base + j];
        dst_i8[v] = pack_i8x8(mf, inv_sc);
    }
}

// ============================================================================
// Kernel 3: Zero-Division 3D Spatiotemporal Video-DiT RoPE (Wan2.2 style)
//   q, k: [T_tokens, num_heads, head_dim] bfloat16 (in-place or out-of-place)
//   cos, sin: [T_tokens, head_dim / 2] float32 (precomputed 3-axis T/H/W table)
// Grid: (T_tokens, num_heads), Block: head_dim / 2 (64 threads for D=128) -> ZERO int64 div!
// ============================================================================
__global__ void dit_rope_3d_qk_kernel(
    __mt_bfloat16* __restrict__ q_out,
    __mt_bfloat16* __restrict__ k_out,
    const __mt_bfloat16* __restrict__ q_in,
    const __mt_bfloat16* __restrict__ k_in,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int num_heads,
    int head_dim)
{
    int tok = blockIdx.x;
    int h   = blockIdx.y;
    int i   = threadIdx.x; // 0 .. half-1
    int half = head_dim >> 1;
    if (i >= half) return;

    float c = cos_tab[static_cast<int64_t>(tok) * half + i];
    float s = sin_tab[static_cast<int64_t>(tok) * half + i];

    int64_t base = (static_cast<int64_t>(tok) * num_heads + h) * head_dim;
    int idx0 = 2 * i;
    int idx1 = 2 * i + 1;

    // Interleaved complex-pair RoPE (Wan2.2 / Flux native convention)
    float q0 = __bfloat162float(q_in[base + idx0]);
    float q1 = __bfloat162float(q_in[base + idx1]);
    q_out[base + idx0] = __float2bfloat16(q0 * c - q1 * s);
    q_out[base + idx1] = __float2bfloat16(q0 * s + q1 * c);

    float k0 = __bfloat162float(k_in[base + idx0]);
    float k1 = __bfloat162float(k_in[base + idx1]);
    k_out[base + idx0] = __float2bfloat16(k0 * c - k1 * s);
    k_out[base + idx1] = __float2bfloat16(k0 * s + k1 * c);
}

} // namespace

extern "C" {

int s4000_fused_adaln_modulate_int8(
    void* out_i8,
    void* out_scales,
    void* out_bf16,
    const void* x,
    const void* shift,
    const void* scale,
    int T,
    int H,
    float eps,
    void* stream)
{
    if (T <= 0 || H <= 0 || (H & 7) != 0) return -1;
    int threads = 256;
    size_t smem_bytes = static_cast<size_t>(H) * sizeof(float);
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    fused_adaln_modulate_int8_kernel<<<T, threads, smem_bytes, s>>>(
        reinterpret_cast<int8_t*>(out_i8),
        reinterpret_cast<float*>(out_scales),
        reinterpret_cast<__mt_bfloat16*>(out_bf16),
        reinterpret_cast<const __mt_bfloat16*>(x),
        reinterpret_cast<const __mt_bfloat16*>(shift),
        reinterpret_cast<const __mt_bfloat16*>(scale),
        H, eps);
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_gate_res_adaln_int8(
    void* residual,
    void* out_i8,
    void* out_scales,
    void* out_bf16,
    const void* proj,
    const void* gate,
    const void* shift2,
    const void* scale2,
    int T,
    int H,
    float eps,
    void* stream)
{
    if (T <= 0 || H <= 0 || (H & 7) != 0) return -1;
    int threads = 256;
    size_t smem_bytes = static_cast<size_t>(H) * sizeof(float);
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    fused_gate_res_adaln_int8_kernel<<<T, threads, smem_bytes, s>>>(
        reinterpret_cast<__mt_bfloat16*>(residual),
        reinterpret_cast<int8_t*>(out_i8),
        reinterpret_cast<float*>(out_scales),
        reinterpret_cast<__mt_bfloat16*>(out_bf16),
        reinterpret_cast<const __mt_bfloat16*>(proj),
        reinterpret_cast<const __mt_bfloat16*>(gate),
        reinterpret_cast<const __mt_bfloat16*>(shift2),
        reinterpret_cast<const __mt_bfloat16*>(scale2),
        H, eps);
    return static_cast<int>(musaGetLastError());
}

int s4000_dit_rope_3d_qk(
    void* q_out,
    void* k_out,
    const void* q_in,
    const void* k_in,
    const void* cos_tab,
    const void* sin_tab,
    int T,
    int num_heads,
    int head_dim,
    void* stream)
{
    if (T <= 0 || num_heads <= 0 || head_dim <= 0 || (head_dim & 1) != 0) return -1;
    dim3 grid(T, num_heads);
    int threads = head_dim >> 1;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    dit_rope_3d_qk_kernel<<<grid, threads, 0, s>>>(
        reinterpret_cast<__mt_bfloat16*>(q_out),
        reinterpret_cast<__mt_bfloat16*>(k_out),
        reinterpret_cast<const __mt_bfloat16*>(q_in),
        reinterpret_cast<const __mt_bfloat16*>(k_in),
        reinterpret_cast<const float*>(cos_tab),
        reinterpret_cast<const float*>(sin_tab),
        num_heads, head_dim);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
