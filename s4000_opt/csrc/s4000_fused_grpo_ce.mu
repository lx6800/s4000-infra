// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Zero-Materialization Fused Online-LSE
// Cross-Entropy & DeepSeek-R1 GRPO + Schulman k3 KL Loss (Forward + In-Place Backward).
//
// Liger-Kernel / Cut-Cross-Entropy class breakthrough for Qwen3 (V=151,936) SFT & RLVR:
//   - Standard PyTorch F.cross_entropy + log_softmax + backward materializes multi-GB FP32
//     [N, V] probability & gradient tensors (~7.5-15 GiB at N=4K-8K tokens!).
//   - This single mp_22 kernel uses 128-bit uint4 streaming online-LSE + in-place dLogits
//     overwrite -> ZERO [N, V] intermediate memory allocation + exact Forward & Backward!
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;
constexpr float LOG2E = 1.44269504088896340736f;
constexpr float LN2   = 0.69314718055994530942f;

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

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

// ============================================================================
// Unified Fused CE / GRPO+KL Forward + In-Place Backward Kernel
//   mode == 0: Cross-Entropy (loss = -logp, dL/dlogp = -inv_N)
//   mode == 1: GRPO + Schulman k3 KL (loss = -min(r*A, clip(r)*A) + beta*(exp(ref-lp) - (ref-lp) - 1))
//
// Grid: (N,), Block: 256 threads
// ============================================================================
template <int MODE>
__global__ void fused_ce_grpo_fwd_bwd_inplace_kernel(
    __mt_bfloat16* __restrict__ logits_inout, // [N, V] overwritten in-place with dLogits!
    float* __restrict__ per_tok_loss,         // [N]
    float* __restrict__ per_tok_logp,         // [N]
    const int32_t* __restrict__ targets,      // [N]
    const float* __restrict__ old_logp,       // [N] (MODE==1)
    const float* __restrict__ ref_logp,       // [N] (MODE==1)
    const float* __restrict__ advantages,     // [N] (MODE==1)
    int N,
    int V,
    float inv_N,
    float beta_kl,
    float clip_eps,
    int compute_bwd)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    int num_warps = blockDim.x >> 5;

    int32_t tgt = targets[row];
    __mt_bfloat16* row_ptr = logits_inout + static_cast<int64_t>(row) * V;
    int num_vec = V >> 3;
    uint4* vec_ptr = reinterpret_cast<uint4*>(row_ptr);

    // Pass 1: Single-pass Online (max, sum_exp) in base-2 SFU space!
    float m_loc = -1e38f;
    float s_loc = 0.0f;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float vals[8];
        unpack_bf16x8(vec_ptr[v], vals);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = vals[j] * LOG2E;
            if (x > m_loc) {
                s_loc = s_loc * exp2f(m_loc - x) + 1.0f;
                m_loc = x;
            } else {
                s_loc += exp2f(x - m_loc);
            }
        }
    }

    __shared__ float smem_m[32];
    __shared__ float smem_s[32];
    __shared__ float smem_gscale;

    float wm = warp_reduce_max(m_loc);
    if (lane == 0) smem_m[wid] = wm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < num_warps) ? smem_m[lane] : -1e38f;
        float mb = warp_reduce_max(v);
        if (lane == 0) smem_m[0] = mb;
    }
    __syncthreads();
    float m_blk = smem_m[0]; // in log2 space

    float ws = warp_reduce_sum(s_loc * exp2f(m_loc - m_blk));
    if (lane == 0) smem_s[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < num_warps) ? smem_s[lane] : 0.0f;
        float sb = warp_reduce_sum(v);
        if (lane == 0) smem_s[0] = sb;
    }
    __syncthreads();

    float lse_log2 = m_blk + log2f(smem_s[0]);
    float lse_nat  = lse_log2 * LN2;

    if (tid == 0) {
        if (tgt < 0 || tgt >= V) {
            per_tok_loss[row] = 0.0f;
            if (per_tok_logp) per_tok_logp[row] = 0.0f;
            smem_gscale = 0.0f;
        } else {
            float tgt_logit = __bfloat162float(row_ptr[tgt]);
            float cur_lp = tgt_logit - lse_nat;
            if (per_tok_logp) per_tok_logp[row] = cur_lp;

            if (MODE == 0) {
                // Standard Cross-Entropy
                per_tok_loss[row] = -cur_lp;
                smem_gscale = -inv_N; // dL / d(cur_lp)
            } else {
                // DeepSeek-R1 GRPO Policy Ratio + Schulman k3 KL penalty
                float old_lp = old_logp[row];
                float ref_lp = ref_logp[row];
                float adv    = advantages[row];

                float ratio = expf(fminf(fmaxf(cur_lp - old_lp, -20.0f), 20.0f));
                float r_clip = fminf(fmaxf(ratio, 1.0f - clip_eps), 1.0f + clip_eps);
                float surr1 = ratio * adv;
                float surr2 = r_clip * adv;
                bool use_unclipped = (surr1 <= surr2);
                float surr_loss = -(use_unclipped ? surr1 : surr2);

                float delta = fminf(fmaxf(ref_lp - cur_lp, -20.0f), 20.0f);
                float exp_delta = expf(delta);
                float kl = exp_delta - delta - 1.0f;

                per_tok_loss[row] = surr_loss + beta_kl * kl;

                float d_surr_dlp = use_unclipped ? (-ratio * adv) : 0.0f;
                float d_kl_dlp   = 1.0f - exp_delta;
                smem_gscale = (d_surr_dlp + beta_kl * d_kl_dlp) * inv_N;
            }
        }
    }
    __syncthreads();

    if (!compute_bwd) return;

    // Pass 2: In-place vectorized BF16 gradient overwrite!
    // dL/dz_j = gscale * (1_{j == tgt} - p_j) = (-gscale) * (p_j - 1_{j == tgt})
    float neg_gscale = -smem_gscale;
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float vals[8];
        unpack_bf16x8(vec_ptr[v], vals);
        int base = v << 3;
        float grads[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = exp2f(vals[j] * LOG2E - lse_log2);
            float indicator = ((base + j) == tgt) ? 1.0f : 0.0f;
            grads[j] = neg_gscale * (p - indicator);
        }
        vec_ptr[v] = pack_bf16x8(grads);
    }
}

} // namespace

extern "C" {

int s4000_fused_ce_fwd_bwd_inplace(
    void* logits_inout,
    void* per_tok_loss,
    void* per_tok_logp,
    const void* targets,
    int N,
    int V,
    int compute_bwd,
    void* stream)
{
    if (N <= 0 || V <= 0 || (V & 7) != 0) return -1;
    fused_ce_grpo_fwd_bwd_inplace_kernel<0><<<N, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(logits_inout),
        reinterpret_cast<float*>(per_tok_loss),
        reinterpret_cast<float*>(per_tok_logp),
        reinterpret_cast<const int32_t*>(targets),
        nullptr, nullptr, nullptr,
        N, V, 1.0f / static_cast<float>(N), 0.0f, 0.0f, compute_bwd);
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_grpo_fwd_bwd_inplace(
    void* logits_inout,
    void* per_tok_loss,
    void* per_tok_logp,
    const void* targets,
    const void* old_logp,
    const void* ref_logp,
    const void* advantages,
    int N,
    int V,
    float beta_kl,
    float clip_eps,
    int compute_bwd,
    void* stream)
{
    if (N <= 0 || V <= 0 || (V & 7) != 0) return -1;
    fused_ce_grpo_fwd_bwd_inplace_kernel<1><<<N, 256, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(logits_inout),
        reinterpret_cast<float*>(per_tok_loss),
        reinterpret_cast<float*>(per_tok_logp),
        reinterpret_cast<const int32_t*>(targets),
        reinterpret_cast<const float*>(old_logp),
        reinterpret_cast<const float*>(ref_logp),
        reinterpret_cast<const float*>(advantages),
        N, V, 1.0f / static_cast<float>(N), beta_kl, clip_eps, compute_bwd);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
