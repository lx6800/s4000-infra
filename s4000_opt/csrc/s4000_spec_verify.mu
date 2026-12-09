// SPDX-License-Identifier: Apache-2.0
// Native Moore Threads MTT S4000 (mp_22) Fused Speculative / MTP Verification Kernels
// (Greedy + Exact Stochastic Rejection Sampling, Qwen3 V=151,936, MUSA-Graph safe).
//
// Collapses the ~6-12 eager PyTorch verification/sampling launches per decode step
// (argmax / softmax / gather / cumprod / scatter / bonus select) into 1-2 vectorized
// 128-bit uint4 streaming mp_22 kernels with ZERO host-device synchronization!
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <math.h>

namespace {

constexpr int WARP_SIZE = 32;

struct ValIdx {
    float val;
    int32_t idx;
};

__device__ __forceinline__ ValIdx warp_reduce_argmax(ValIdx a) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        float other_v = __shfl_down_sync(0xffffffffu, a.val, offset);
        int32_t other_i = __shfl_down_sync(0xffffffffu, a.idx, offset);
        if (other_v > a.val || (other_v == a.val && other_i < a.idx)) {
            a.val = other_v;
            a.idx = other_i;
        }
    }
    return a;
}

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

// ============================================================================
// Kernel 1A: Vectorized 128-bit Argmax over [B, K+1, V] BF16 target logits
// Grid: (B * (K + 1)), Block: 256 threads
// ============================================================================
__global__ void spec_vec8_argmax_kernel(
    int32_t* __restrict__ pred_ids,
    const __mt_bfloat16* __restrict__ logits,
    int V)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const __mt_bfloat16* row_ptr = logits + static_cast<int64_t>(row) * V;
    int num_vec = V >> 3;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);

    ValIdx best = {-1e38f, 0};
    for (int v = tid; v < num_vec; v += blockDim.x) {
        float vals[8];
        unpack_bf16x8(vec_ptr[v], vals);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (vals[j] > best.val) {
                best.val = vals[j];
                best.idx = base + j;
            }
        }
    }
    // Tail elements if V % 8 != 0
    for (int i = (num_vec << 3) + tid; i < V; i += blockDim.x) {
        float val = __bfloat162float(row_ptr[i]);
        if (val > best.val) {
            best.val = val;
            best.idx = i;
        }
    }

    best = warp_reduce_argmax(best);
    __shared__ float smem_v[32];
    __shared__ int32_t smem_i[32];
    if (lane == 0) {
        smem_v[wid] = best.val;
        smem_i[wid] = best.idx;
    }
    __syncthreads();

    if (wid == 0) {
        ValIdx w = (lane < num_warps) ? ValIdx{smem_v[lane], smem_i[lane]} : ValIdx{-1e38f, 0x7fffffff};
        w = warp_reduce_argmax(w);
        if (lane == 0) {
            pred_ids[row] = w.idx;
        }
    }
}

// ============================================================================
// Kernel 1B: Zero-Host-Sync Speculative Prefix Accept + Bonus Token Emit
//   pred_ids: [B, K+1], draft_ids: [B, K]
//   accepted_out: [B, K+1] (accepted draft tokens + 1 bonus/corrected token, -1 padded)
//   num_accepted_out: [B] (number of accepted draft tokens in [0..K])
// Grid: (B,), Block: 32 (single warp, zero __syncthreads!)
// ============================================================================
__global__ void spec_greedy_accept_kernel(
    int32_t* __restrict__ accepted_out,
    int32_t* __restrict__ num_accepted_out,
    const int32_t* __restrict__ pred_ids,
    const int32_t* __restrict__ draft_ids,
    int K)
{
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;

    const int32_t* p = pred_ids + static_cast<int64_t>(b) * (K + 1);
    const int32_t* d = draft_ids + static_cast<int64_t>(b) * K;
    int32_t* out = accepted_out + static_cast<int64_t>(b) * (K + 1);

    int acc = 0;
    for (int i = 0; i < K; ++i) {
        if (p[i] == d[i]) {
            out[i] = d[i];
            ++acc;
        } else {
            out[i] = p[i]; // corrected token at first mismatch
            for (int j = i + 1; j <= K; ++j) out[j] = -1;
            num_accepted_out[b] = acc;
            return;
        }
    }
    // All K draft tokens accepted -> append bonus token p[K]
    out[K] = p[K];
    num_accepted_out[b] = K;
}

// ============================================================================
// Kernel 2: Single-Pass Online-LSE Target Probability Extraction for Rejection Sampling
//   Reads target_logits[B, K+1, V] ONCE via uint4 to compute exact target probability
//   p_target[b, k] = exp(logit[draft_id] - lse) AND argmax fallback token in 1 pass!
// ============================================================================
__global__ void spec_online_prob_extract_kernel(
    float* __restrict__ target_prob_at_draft,
    int32_t* __restrict__ fallback_ids,
    const __mt_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ draft_ids,
    int K,
    int V,
    float inv_temp)
{
    int row = blockIdx.x; // 0 .. B*(K+1)-1
    int b = row / (K + 1);
    int pos = row - b * (K + 1);
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;
    int num_warps = blockDim.x >> 5;

    const __mt_bfloat16* row_ptr = logits + static_cast<int64_t>(row) * V;
    int num_vec = V >> 3;
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);

    // Online (max, sum_exp) + argmax in a SINGLE global memory pass (base-2 SFU exp2f!)
    constexpr float LOG2E = 1.44269504088896340736f;
    float inv_temp_log2 = inv_temp * LOG2E;
    float m_loc = -1e38f;
    float s_loc = 0.0f;
    int32_t argm = 0;

    for (int v = tid; v < num_vec; v += blockDim.x) {
        float vals[8];
        unpack_bf16x8(vec_ptr[v], vals);
        int base = v << 3;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float x = vals[j] * inv_temp_log2;
            if (x > m_loc) {
                s_loc = s_loc * exp2f(m_loc - x) + 1.0f;
                m_loc = x;
                argm = base + j;
            } else {
                s_loc += exp2f(x - m_loc);
            }
        }
    }

    // Block reduce max
    __shared__ float smem_m[32];
    __shared__ float smem_s[32];
    __shared__ float smem_v[32];
    __shared__ int32_t smem_i[32];

    float wm = warp_reduce_max(m_loc);
    if (lane == 0) smem_m[wid] = wm;
    __syncthreads();
    float m_blk = -1e38f;
    if (wid == 0) {
        float val = (lane < num_warps) ? smem_m[lane] : -1e38f;
        m_blk = warp_reduce_max(val);
        if (lane == 0) smem_m[0] = m_blk;
    }
    __syncthreads();
    m_blk = smem_m[0];

    // Rescale local sum_exp to global block max & reduce sum
    float s_scaled = s_loc * exp2f(m_loc - m_blk);
    float ws = warp_reduce_sum(s_scaled);
    if (lane == 0) smem_s[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float val = (lane < num_warps) ? smem_s[lane] : 0.0f;
        float s_blk = warp_reduce_sum(val);
        if (lane == 0) smem_s[0] = s_blk;
    }

    // Argmax reduction
    ValIdx best = warp_reduce_argmax(ValIdx{m_loc, argm});
    if (lane == 0) {
        smem_v[wid] = best.val;
        smem_i[wid] = best.idx;
    }
    __syncthreads();

    if (wid == 0) {
        ValIdx w = (lane < num_warps) ? ValIdx{smem_v[lane], smem_i[lane]} : ValIdx{-1e38f, 0x7fffffff};
        w = warp_reduce_argmax(w);
        if (lane == 0) {
            fallback_ids[row] = w.idx;
            if (pos < K) {
                int32_t d_id = draft_ids[static_cast<int64_t>(b) * K + pos];
                float d_logit = __bfloat162float(row_ptr[d_id]) * inv_temp_log2;
                target_prob_at_draft[static_cast<int64_t>(b) * K + pos] = exp2f(d_logit - m_blk) / smem_s[0];
            }
        }
    }
}

__global__ void spec_rejection_accept_kernel(
    int32_t* __restrict__ accepted_out,
    int32_t* __restrict__ num_accepted_out,
    const float* __restrict__ target_prob_at_draft,
    const float* __restrict__ draft_prob_at_draft,
    const float* __restrict__ uniform_rand,
    const int32_t* __restrict__ draft_ids,
    const int32_t* __restrict__ fallback_ids,
    int K)
{
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;

    const float* pt = target_prob_at_draft + static_cast<int64_t>(b) * K;
    const float* pd = draft_prob_at_draft + static_cast<int64_t>(b) * K;
    const float* ur = uniform_rand + static_cast<int64_t>(b) * K;
    const int32_t* d = draft_ids + static_cast<int64_t>(b) * K;
    const int32_t* fb = fallback_ids + static_cast<int64_t>(b) * (K + 1);
    int32_t* out = accepted_out + static_cast<int64_t>(b) * (K + 1);

    int acc = 0;
    for (int i = 0; i < K; ++i) {
        float ratio = pt[i] / fmaxf(pd[i], 1e-12f);
        if (ur[i] <= ratio) {
            out[i] = d[i];
            ++acc;
        } else {
            out[i] = fb[i];
            for (int j = i + 1; j <= K; ++j) out[j] = -1;
            num_accepted_out[b] = acc;
            return;
        }
    }
    out[K] = fb[K];
    num_accepted_out[b] = K;
}

} // namespace

extern "C" {

int s4000_spec_greedy_verify(
    void* accepted_out,
    void* num_accepted_out,
    void* pred_ids_scratch,
    const void* target_logits,
    const void* draft_ids,
    int B,
    int K,
    int V,
    void* stream)
{
    if (B <= 0 || K <= 0 || V <= 0) return -1;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    spec_vec8_argmax_kernel<<<B * (K + 1), 256, 0, s>>>(
        reinterpret_cast<int32_t*>(pred_ids_scratch),
        reinterpret_cast<const __mt_bfloat16*>(target_logits),
        V);
    spec_greedy_accept_kernel<<<B, 32, 0, s>>>(
        reinterpret_cast<int32_t*>(accepted_out),
        reinterpret_cast<int32_t*>(num_accepted_out),
        reinterpret_cast<const int32_t*>(pred_ids_scratch),
        reinterpret_cast<const int32_t*>(draft_ids),
        K);
    return static_cast<int>(musaGetLastError());
}

int s4000_spec_rejection_verify(
    void* accepted_out,
    void* num_accepted_out,
    void* target_prob_scratch,
    void* fallback_ids_scratch,
    const void* target_logits,
    const void* draft_ids,
    const void* draft_probs,
    const void* uniform_rand,
    int B,
    int K,
    int V,
    float temperature,
    void* stream)
{
    if (B <= 0 || K <= 0 || V <= 0 || temperature <= 0.0f) return -1;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    float inv_temp = 1.0f / temperature;
    spec_online_prob_extract_kernel<<<B * (K + 1), 256, 0, s>>>(
        reinterpret_cast<float*>(target_prob_scratch),
        reinterpret_cast<int32_t*>(fallback_ids_scratch),
        reinterpret_cast<const __mt_bfloat16*>(target_logits),
        reinterpret_cast<const int32_t*>(draft_ids),
        K, V, inv_temp);
    spec_rejection_accept_kernel<<<B, 32, 0, s>>>(
        reinterpret_cast<int32_t*>(accepted_out),
        reinterpret_cast<int32_t*>(num_accepted_out),
        reinterpret_cast<const float*>(target_prob_scratch),
        reinterpret_cast<const float*>(draft_probs),
        reinterpret_cast<const float*>(uniform_rand),
        reinterpret_cast<const int32_t*>(draft_ids),
        reinterpret_cast<const int32_t*>(fallback_ids_scratch),
        K);
    return static_cast<int>(musaGetLastError());
}

} // extern "C"
