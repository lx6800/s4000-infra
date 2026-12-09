// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Paged INT8 KV Cache (block_size=32) +
// GQA-Fused Zero-Spill Split-K FlashDecoding Attention (v3, 4K -> 131,072 / 128K).
//
// Combines zero-register-spill 32-lane warp layout (2 KB smem -> max MP occupancy)
// with base-2 SFU exp2f() (LOG2E pre-scaled sm_scale) and GQA KV sharing across all
// Q-heads belonging to the same KV-head (4x-8x less GDDR6 traffic beyond 24 MB L2).
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr int BLOCK_SIZE = 32;
constexpr int HEAD_DIM = 128;
constexpr int NUM_WARPS = 4; // 128 threads/block
constexpr float LOG2E = 1.44269504088896340736f;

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

__device__ __forceinline__ void unpack_bf16x4(uint2 v, float out[4]) {
    uint16_t b0 = static_cast<uint16_t>(v.x & 0xFFFFu);
    uint16_t b1 = static_cast<uint16_t>(v.x >> 16);
    uint16_t b2 = static_cast<uint16_t>(v.y & 0xFFFFu);
    uint16_t b3 = static_cast<uint16_t>(v.y >> 16);
    out[0] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&b0));
    out[1] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&b1));
    out[2] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&b2));
    out[3] = __bfloat162float(*reinterpret_cast<const __mt_bfloat16*>(&b3));
}

__device__ __forceinline__ void unpack_i8x4(uint32_t u, float out[4]) {
    out[0] = static_cast<float>(static_cast<int8_t>( u        & 0xFFu));
    out[1] = static_cast<float>(static_cast<int8_t>((u >>  8) & 0xFFu));
    out[2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
    out[3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
}

__device__ __forceinline__ uint32_t pack_i8x4(const float v[4], float inv_scale) {
    int32_t q0 = max(-127, min(127, __float2int_rn(v[0] * inv_scale)));
    int32_t q1 = max(-127, min(127, __float2int_rn(v[1] * inv_scale)));
    int32_t q2 = max(-127, min(127, __float2int_rn(v[2] * inv_scale)));
    int32_t q3 = max(-127, min(127, __float2int_rn(v[3] * inv_scale)));
    return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__global__ void quant_scatter_kv_int8_kernel(
    int8_t* __restrict__ K_cache,
    int8_t* __restrict__ V_cache,
    float* __restrict__ K_scales,
    float* __restrict__ V_scales,
    const __mt_bfloat16* __restrict__ K_new,
    const __mt_bfloat16* __restrict__ V_new,
    const int32_t* __restrict__ slot_mapping,
    int num_kv_heads)
{
    int tok = blockIdx.x;
    int kvh = blockIdx.y;
    int lane = threadIdx.x;

    int32_t slot = slot_mapping[tok];
    if (slot < 0) return;

    int32_t blk = slot >> 5;
    int32_t off = slot & 31;

    int64_t src_base = (static_cast<int64_t>(tok) * num_kv_heads + kvh) * HEAD_DIM;
    const uint2* k_src = reinterpret_cast<const uint2*>(K_new + src_base);
    const uint2* v_src = reinterpret_cast<const uint2*>(V_new + src_base);

    float kf[4], vf[4];
    unpack_bf16x4(k_src[lane], kf);
    unpack_bf16x4(v_src[lane], vf);

    float k_max = fmaxf(fmaxf(fabsf(kf[0]), fabsf(kf[1])), fmaxf(fabsf(kf[2]), fabsf(kf[3])));
    float v_max = fmaxf(fmaxf(fabsf(vf[0]), fabsf(vf[1])), fmaxf(fabsf(vf[2]), fabsf(vf[3])));

    k_max = __shfl_sync(0xffffffffu, warp_reduce_max(k_max), 0);
    v_max = __shfl_sync(0xffffffffu, warp_reduce_max(v_max), 0);

    float k_sc = fmaxf(k_max / 127.0f, 1e-8f);
    float v_sc = fmaxf(v_max / 127.0f, 1e-8f);

    int64_t dst_tok_idx = (static_cast<int64_t>(blk) * num_kv_heads + kvh) * BLOCK_SIZE + off;
    reinterpret_cast<uint32_t*>(K_cache + dst_tok_idx * HEAD_DIM)[lane] = pack_i8x4(kf, 1.0f / k_sc);
    reinterpret_cast<uint32_t*>(V_cache + dst_tok_idx * HEAD_DIM)[lane] = pack_i8x4(vf, 1.0f / v_sc);

    if (lane == 0) {
        K_scales[dst_tok_idx] = k_sc;
        V_scales[dst_tok_idx] = v_sc;
    }
}

template <int GQA>
__global__ void paged_int8_gqa_splitk_v3_kernel(
    float* __restrict__ partial_O,
    float* __restrict__ partial_M,
    float* __restrict__ partial_L,
    const __mt_bfloat16* __restrict__ Q,
    const int8_t* __restrict__ K_cache,
    const int8_t* __restrict__ V_cache,
    const float* __restrict__ K_scales,
    const float* __restrict__ V_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    int num_kv_heads,
    int max_blocks_per_seq,
    int num_splits,
    float sm_scale_log2)
{
    int b_kvh = blockIdx.x;
    int split_id = blockIdx.y;
    int b = b_kvh / num_kv_heads;
    int kvh = b_kvh - b * num_kv_heads;

    int seq_len = seq_lens[b];
    int total_blocks = (seq_len + BLOCK_SIZE - 1) >> 5;
    int blocks_per_split = (total_blocks + num_splits - 1) / num_splits;
    int blk_start = split_id * blocks_per_split;
    int blk_end = min(blk_start + blocks_per_split, total_blocks);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int num_q_heads = num_kv_heads * GQA;

    if (blk_start >= blk_end) {
        if (wid == 0) {
#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                int qh = kvh * GQA + g;
                int64_t ml_idx = (static_cast<int64_t>(b) * num_q_heads + qh) * num_splits + split_id;
                if (lane == 0) {
                    partial_M[ml_idx] = -1e30f;
                    partial_L[ml_idx] = 0.0f;
                }
                float* o_dst = partial_O + ml_idx * HEAD_DIM;
                o_dst[lane * 4 + 0] = 0.0f;
                o_dst[lane * 4 + 1] = 0.0f;
                o_dst[lane * 4 + 2] = 0.0f;
                o_dst[lane * 4 + 3] = 0.0f;
            }
        }
        return;
    }

    float q_reg[GQA][4];
    float o_acc[GQA][4];
    float m_max[GQA];
    float l_sum[GQA];

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        int qh = kvh * GQA + g;
        int64_t q_base = (static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM;
        const uint2* q_src = reinterpret_cast<const uint2*>(Q + q_base);
        unpack_bf16x4(q_src[lane], q_reg[g]);
        q_reg[g][0] *= sm_scale_log2;
        q_reg[g][1] *= sm_scale_log2;
        q_reg[g][2] *= sm_scale_log2;
        q_reg[g][3] *= sm_scale_log2;

        o_acc[g][0] = 0.0f;
        o_acc[g][1] = 0.0f;
        o_acc[g][2] = 0.0f;
        o_acc[g][3] = 0.0f;
        m_max[g] = -1e30f;
        l_sum[g] = 0.0f;
    }

    const int32_t* bt = block_table + static_cast<int64_t>(b) * max_blocks_per_seq;

    for (int logical_blk = blk_start; logical_blk < blk_end; ++logical_blk) {
        int32_t phys_blk = bt[logical_blk];
        int tok_base = logical_blk << 5;
        int valid_toks = min(BLOCK_SIZE, seq_len - tok_base);
        int64_t blk_tok_base = (static_cast<int64_t>(phys_blk) * num_kv_heads + kvh) * BLOCK_SIZE;

        for (int t = wid; t < valid_toks; t += NUM_WARPS) {
            int64_t kv_tok_idx = blk_tok_base + t;
            float k_sc = K_scales[kv_tok_idx];
            float v_sc = V_scales[kv_tok_idx];

            uint32_t k_u32 = reinterpret_cast<const uint32_t*>(K_cache + kv_tok_idx * HEAD_DIM)[lane];
            uint32_t v_u32 = reinterpret_cast<const uint32_t*>(V_cache + kv_tok_idx * HEAD_DIM)[lane];

            float kf[4], vf[4];
            unpack_i8x4(k_u32, kf);
            unpack_i8x4(v_u32, vf);

            vf[0] *= v_sc;
            vf[1] *= v_sc;
            vf[2] *= v_sc;
            vf[3] *= v_sc;

#pragma unroll
            for (int g = 0; g < GQA; ++g) {
                float dot = fmaf(q_reg[g][0], kf[0], fmaf(q_reg[g][1], kf[1],
                            fmaf(q_reg[g][2], kf[2], q_reg[g][3] * kf[3])));
                dot = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

                float m_new = fmaxf(m_max[g], dot);
                float alpha = exp2f(m_max[g] - m_new);
                float p = exp2f(dot - m_new);
                l_sum[g] = fmaf(l_sum[g], alpha, p);
                m_max[g] = m_new;

                o_acc[g][0] = fmaf(o_acc[g][0], alpha, p * vf[0]);
                o_acc[g][1] = fmaf(o_acc[g][1], alpha, p * vf[1]);
                o_acc[g][2] = fmaf(o_acc[g][2], alpha, p * vf[2]);
                o_acc[g][3] = fmaf(o_acc[g][3], alpha, p * vf[3]);
            }
        }
    }

    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_o[NUM_WARPS][HEAD_DIM];

#pragma unroll
    for (int g = 0; g < GQA; ++g) {
        if (lane == 0) {
            smem_m[wid] = m_max[g];
            smem_l[wid] = l_sum[g];
        }
        smem_o[wid][lane * 4 + 0] = o_acc[g][0];
        smem_o[wid][lane * 4 + 1] = o_acc[g][1];
        smem_o[wid][lane * 4 + 2] = o_acc[g][2];
        smem_o[wid][lane * 4 + 3] = o_acc[g][3];
        __syncthreads();

        if (wid == 0) {
            float m_all = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
            float w0 = (smem_l[0] > 0.0f) ? exp2f(smem_m[0] - m_all) : 0.0f;
            float w1 = (smem_l[1] > 0.0f) ? exp2f(smem_m[1] - m_all) : 0.0f;
            float w2 = (smem_l[2] > 0.0f) ? exp2f(smem_m[2] - m_all) : 0.0f;
            float w3 = (smem_l[3] > 0.0f) ? exp2f(smem_m[3] - m_all) : 0.0f;
            float l_all = smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3;

            int qh = kvh * GQA + g;
            int64_t ml_idx = (static_cast<int64_t>(b) * num_q_heads + qh) * num_splits + split_id;
            if (lane == 0) {
                partial_M[ml_idx] = m_all;
                partial_L[ml_idx] = l_all;
            }
            float* o_dst = partial_O + ml_idx * HEAD_DIM;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                int d = lane * 4 + c;
                o_dst[d] = smem_o[0][d] * w0 + smem_o[1][d] * w1
                         + smem_o[2][d] * w2 + smem_o[3][d] * w3;
            }
        }
        __syncthreads();
    }
}

__global__ void paged_int8_splitk_combine_v3_kernel(
    __mt_bfloat16* __restrict__ out,
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_M,
    const float* __restrict__ partial_L,
    int num_q_heads,
    int num_splits)
{
    int b = blockIdx.x;
    int qh = blockIdx.y;
    int d = threadIdx.x;

    int64_t base_ml = (static_cast<int64_t>(b) * num_q_heads + qh) * num_splits;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        m_global = fmaxf(m_global, partial_M[base_ml + s]);
    }

    float l_global = 0.0f;
    float o_global = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = partial_L[base_ml + s];
        if (ls > 0.0f) {
            float w = exp2f(partial_M[base_ml + s] - m_global);
            l_global += ls * w;
            o_global = fmaf(partial_O[(base_ml + s) * HEAD_DIM + d], w, o_global);
        }
    }

    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    int64_t out_idx = (static_cast<int64_t>(b) * num_q_heads + qh) * HEAD_DIM + d;
    out[out_idx] = __float2bfloat16(o_global * inv_l);
}

} // namespace

extern "C" {

int s4000_quant_scatter_kv_int8(
    void* K_cache,
    void* V_cache,
    void* K_scales,
    void* V_scales,
    const void* K_new,
    const void* V_new,
    const void* slot_mapping,
    int num_tokens,
    int num_kv_heads,
    void* stream)
{
    if (num_tokens <= 0 || num_kv_heads <= 0) return -1;
    dim3 grid(num_tokens, num_kv_heads);
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    quant_scatter_kv_int8_kernel<<<grid, WARP_SIZE, 0, s>>>(
        reinterpret_cast<int8_t*>(K_cache),
        reinterpret_cast<int8_t*>(V_cache),
        reinterpret_cast<float*>(K_scales),
        reinterpret_cast<float*>(V_scales),
        reinterpret_cast<const __mt_bfloat16*>(K_new),
        reinterpret_cast<const __mt_bfloat16*>(V_new),
        reinterpret_cast<const int32_t*>(slot_mapping),
        num_kv_heads);
    return static_cast<int>(musaGetLastError());
}

int s4000_paged_int8_decode_attn(
    void* out,
    void* partial_O,
    void* partial_M,
    void* partial_L,
    const void* Q,
    const void* K_cache,
    const void* V_cache,
    const void* K_scales,
    const void* V_scales,
    const void* block_table,
    const void* seq_lens,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int max_blocks_per_seq,
    int num_splits,
    float sm_scale,
    void* stream)
{
    if (B <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || num_splits <= 0) return -1;
    if (num_q_heads % num_kv_heads != 0) return -2;
    int gqa = num_q_heads / num_kv_heads;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    dim3 grid1(B * num_kv_heads, num_splits);
    int threads1 = NUM_WARPS * WARP_SIZE;
    float sm_scale_log2 = sm_scale * LOG2E;

    auto* pO = reinterpret_cast<float*>(partial_O);
    auto* pM = reinterpret_cast<float*>(partial_M);
    auto* pL = reinterpret_cast<float*>(partial_L);
    const auto* q_p = reinterpret_cast<const __mt_bfloat16*>(Q);
    const auto* kc_p = reinterpret_cast<const int8_t*>(K_cache);
    const auto* vc_p = reinterpret_cast<const int8_t*>(V_cache);
    const auto* ks_p = reinterpret_cast<const float*>(K_scales);
    const auto* vs_p = reinterpret_cast<const float*>(V_scales);
    const auto* bt_p = reinterpret_cast<const int32_t*>(block_table);
    const auto* sl_p = reinterpret_cast<const int32_t*>(seq_lens);

    if (gqa == 1) {
        paged_int8_gqa_splitk_v3_kernel<1><<<grid1, threads1, 0, s>>>(
            pO, pM, pL, q_p, kc_p, vc_p, ks_p, vs_p, bt_p, sl_p, num_kv_heads, max_blocks_per_seq, num_splits, sm_scale_log2);
    } else if (gqa == 2) {
        paged_int8_gqa_splitk_v3_kernel<2><<<grid1, threads1, 0, s>>>(
            pO, pM, pL, q_p, kc_p, vc_p, ks_p, vs_p, bt_p, sl_p, num_kv_heads, max_blocks_per_seq, num_splits, sm_scale_log2);
    } else if (gqa == 4) {
        paged_int8_gqa_splitk_v3_kernel<4><<<grid1, threads1, 0, s>>>(
            pO, pM, pL, q_p, kc_p, vc_p, ks_p, vs_p, bt_p, sl_p, num_kv_heads, max_blocks_per_seq, num_splits, sm_scale_log2);
    } else if (gqa == 8) {
        paged_int8_gqa_splitk_v3_kernel<8><<<grid1, threads1, 0, s>>>(
            pO, pM, pL, q_p, kc_p, vc_p, ks_p, vs_p, bt_p, sl_p, num_kv_heads, max_blocks_per_seq, num_splits, sm_scale_log2);
    } else {
        return -3;
    }

    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    dim3 grid2(B, num_q_heads);
    paged_int8_splitk_combine_v3_kernel<<<grid2, HEAD_DIM, 0, s>>>(
        reinterpret_cast<__mt_bfloat16*>(out),
        pO, pM, pL, num_q_heads, num_splits);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
