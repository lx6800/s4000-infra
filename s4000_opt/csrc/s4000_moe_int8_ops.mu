// SPDX-License-Identifier: Apache-2.0
// Native MTT S4000 (mp_22) W8A8 INT8 Quantization Fusion, Mask-Safe TopK-Softmax, and SwiGLU Backward kernels.
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nw) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nw) ? smem[lane] : 0.0f;
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

// Fused Residual Add + RMSNorm + Dynamic Per-Token Symmetric INT8 Quantization:
//   residual[t, i] = hidden[t, i] + residual[t, i]
//   y[t, i] = rmsnorm(residual[t, :], eps) * weight[i]
//   scale[t] = max(|y[t, :]|) / 127.0f
//   q_out[t, i] = clamp(nearbyintf(y[t, i] / scale[t]), -127, 127)
__global__ void fused_add_rmsnorm_int8_bf16_kernel(
    int8_t* __restrict__ q_out,
    float* __restrict__ scales_out,
    __mt_bfloat16* __restrict__ residual,
    const __mt_bfloat16* __restrict__ hidden,
    const __mt_bfloat16* __restrict__ weight,
    int hidden_size,
    float eps
) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const int vec_cols = hidden_size >> 3;

    const int64_t row_off_v = static_cast<int64_t>(row) * vec_cols;
    uint4* res_v = reinterpret_cast<uint4*>(residual) + row_off_v;
    const uint4* hid_v = reinterpret_cast<const uint4*>(hidden) + row_off_v;
    const uint4* w_v = reinterpret_cast<const uint4*>(weight);
    int8_t* q_row = q_out + static_cast<int64_t>(row) * hidden_size;

    // Pass 1: residual add + sum of squares
    float local_sq = 0.0f;
    for (int i = tid; i < vec_cols; i += stride) {
        uint4 rv = res_v[i];
        uint4 hv = hid_v[i];
        __mt_bfloat16* r_arr = reinterpret_cast<__mt_bfloat16*>(&rv);
        const __mt_bfloat16* h_arr = reinterpret_cast<const __mt_bfloat16*>(&hv);
        uint4 sv;
        __mt_bfloat16* s_arr = reinterpret_cast<__mt_bfloat16*>(&sv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = __bfloat162float(h_arr[k]) + __bfloat162float(r_arr[k]);
            __mt_bfloat16 vb = __float2bfloat16(v);
            s_arr[k] = vb;
            float vf = __bfloat162float(vb);
            local_sq += vf * vf;
        }
        res_v[i] = sv;
    }
    float inv_rms = rsqrtf(block_reduce_sum(local_sq, smem) / static_cast<float>(hidden_size) + eps);

    // Pass 2: compute per-token absmax of normalized output
    float local_amax = 0.0f;
    for (int i = tid; i < vec_cols; i += stride) {
        uint4 rv = res_v[i];
        uint4 wv = w_v[i];
        const __mt_bfloat16* r_arr = reinterpret_cast<const __mt_bfloat16*>(&rv);
        const __mt_bfloat16* w_arr = reinterpret_cast<const __mt_bfloat16*>(&wv);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float y = __bfloat162float(r_arr[k]) * inv_rms * __bfloat162float(w_arr[k]);
            local_amax = fmaxf(local_amax, fabsf(y));
        }
    }
    float amax = block_reduce_max(local_amax, smem);
    float scale = fmaxf(amax / 127.0f, 1e-12f);
    float inv_scale = 1.0f / scale;
    if (tid == 0) {
        scales_out[row] = scale;
    }

    // Pass 3: quantize to int8 (pack 8 x int8 -> uint2 = 64-bit aligned store)
    uint2* q_v = reinterpret_cast<uint2*>(q_row);
    for (int i = tid; i < vec_cols; i += stride) {
        uint4 rv = res_v[i];
        uint4 wv = w_v[i];
        const __mt_bfloat16* r_arr = reinterpret_cast<const __mt_bfloat16*>(&rv);
        const __mt_bfloat16* w_arr = reinterpret_cast<const __mt_bfloat16*>(&wv);
        uint2 packed;
        int8_t* p_arr = reinterpret_cast<int8_t*>(&packed);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float y = __bfloat162float(r_arr[k]) * inv_rms * __bfloat162float(w_arr[k]);
            float qf = nearbyintf(y * inv_scale);
            qf = fminf(127.0f, fmaxf(-127.0f, qf));
            p_arr[k] = static_cast<int8_t>(static_cast<int>(qf));
        }
        q_v[i] = packed;
    }
}

// Mask-safe, duplicate-free Top-K Softmax for MoE routing (1 warp per token, num_experts <= 128, topk <= 8).
// Explicitly guards against NaN / -inf logits so no duplicate expert IDs are ever emitted.
__global__ void fused_topk_softmax_masksafe_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    const float* __restrict__ logits,
    int num_tokens,
    int num_experts,
    int topk,
    int renormalize
) {
    int token = blockIdx.x * blockDim.y + threadIdx.y;
    if (token >= num_tokens) return;
    int lane = threadIdx.x;  // 0..31

    const float* row = logits + static_cast<int64_t>(token) * num_experts;
    // Load up to 4 experts per lane (supports E <= 128)
    float vals[4];
    int ids[4];
    bool valid[4];
    float local_max = -INFINITY;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int e = lane + c * 32;
        if (e < num_experts) {
            float v = row[e];
            // NaN -> -INFINITY so it never wins argmax or corrupts softmax
            if (isnan(v)) v = -INFINITY;
            vals[c] = v;
            ids[c] = e;
            valid[c] = true;
            if (v > local_max) local_max = v;
        } else {
            vals[c] = -INFINITY;
            ids[c] = -1;
            valid[c] = false;
        }
    }

    // Warp max for numerically stable softmax
    float row_max = local_max;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, off));
    }

    float local_sum = 0.0f;
    float probs[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (valid[c] && isfinite(row_max)) {
            float ex = expf(vals[c] - row_max);
            probs[c] = ex;
            local_sum += ex;
        } else if (valid[c]) {
            probs[c] = 1.0f;
            local_sum += 1.0f;
        } else {
            probs[c] = 0.0f;
        }
    }
    float row_sum = local_sum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        row_sum += __shfl_xor_sync(0xffffffffu, row_sum, off);
    }
    float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : (1.0f / static_cast<float>(num_experts));
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        probs[c] = valid[c] ? (probs[c] * inv_sum) : -1.0f;
    }

    // Iterative mask-safe argmax with deterministic lower-ID tie-break
    float sel_w[8];
    int sel_id[8];
    float topk_sum = 0.0f;

    for (int k = 0; k < topk; ++k) {
        float best_v = -2.0f;
        int best_id = num_experts;
        int best_c = -1;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (valid[c]) {
                float p = probs[c];
                if (p > best_v || (p == best_v && ids[c] < best_id)) {
                    best_v = p;
                    best_id = ids[c];
                    best_c = c;
                }
            }
        }
        // Warp-wide argmax reduction with deterministic lower-ID tie-break
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oid = __shfl_xor_sync(0xffffffffu, best_id, off);
            if (ov > best_v || (ov == best_v && oid < best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        // Mask out the winning expert across all lanes so duplicates are impossible!
        if (best_c >= 0 && ids[best_c] == best_id) {
            valid[best_c] = false;
            probs[best_c] = -1.0f;
        }
        if (lane == 0) {
            sel_w[k] = best_v;
            sel_id[k] = best_id;
            topk_sum += best_v;
        }
    }

    if (lane == 0) {
        float renorm_inv = (renormalize && topk_sum > 0.0f) ? (1.0f / topk_sum) : 1.0f;
        for (int k = 0; k < topk; ++k) {
            topk_weights[static_cast<int64_t>(token) * topk + k] = sel_w[k] * renorm_inv;
            topk_ids[static_cast<int64_t>(token) * topk + k] = sel_id[k];
        }
    }
}

// Training Op: Fused SwiGLU Backward (BF16)
// Forward: y = silu(g) * u = (g * sig(g)) * u
// Backward given dy:
//   du = dy * silu(g)
//   dg = dy * u * sig(g) * (1 + g * (1 - sig(g)))
__global__ void fused_swiglu_bwd_bf16_vec8_kernel(
    __mt_bfloat16* __restrict__ dgate,
    __mt_bfloat16* __restrict__ dup,
    const __mt_bfloat16* __restrict__ dy,
    const __mt_bfloat16* __restrict__ gate,
    const __mt_bfloat16* __restrict__ up,
    int64_t vec_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= vec_elems) return;

    uint4 dy_v = reinterpret_cast<const uint4*>(dy)[idx];
    uint4 g_v = reinterpret_cast<const uint4*>(gate)[idx];
    uint4 u_v = reinterpret_cast<const uint4*>(up)[idx];

    const __mt_bfloat16* dy_a = reinterpret_cast<const __mt_bfloat16*>(&dy_v);
    const __mt_bfloat16* g_a = reinterpret_cast<const __mt_bfloat16*>(&g_v);
    const __mt_bfloat16* u_a = reinterpret_cast<const __mt_bfloat16*>(&u_v);

    uint4 dg_v, du_v;
    __mt_bfloat16* dg_a = reinterpret_cast<__mt_bfloat16*>(&dg_v);
    __mt_bfloat16* du_a = reinterpret_cast<__mt_bfloat16*>(&du_v);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float d = __bfloat162float(dy_a[k]);
        float g = __bfloat162float(g_a[k]);
        float u = __bfloat162float(u_a[k]);
        float sig = 1.0f / (1.0f + expf(-g));
        float silu_g = g * sig;
        float du = d * silu_g;
        float dg = d * u * sig * (1.0f + g * (1.0f - sig));
        dg_a[k] = __float2bfloat16(dg);
        du_a[k] = __float2bfloat16(du);
    }
    reinterpret_cast<uint4*>(dgate)[idx] = dg_v;
    reinterpret_cast<uint4*>(dup)[idx] = du_v;
}

}  // namespace

extern "C" {

int s4000_fused_add_rmsnorm_int8_bf16(
    void* q_out, void* scales_out, void* residual, const void* hidden, const void* weight,
    int num_tokens, int hidden_size, float eps, void* stream
) {
    if ((hidden_size & 7) != 0) return -1;
    int threads = hidden_size >> 3;
    if (threads > 512) threads = 512;
    if (threads < 64) threads = 64;
    threads = ((threads + 31) / 32) * 32;
    fused_add_rmsnorm_int8_bf16_kernel<<<num_tokens, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<int8_t*>(q_out),
        reinterpret_cast<float*>(scales_out),
        reinterpret_cast<__mt_bfloat16*>(residual),
        reinterpret_cast<const __mt_bfloat16*>(hidden),
        reinterpret_cast<const __mt_bfloat16*>(weight),
        hidden_size,
        eps
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_topk_softmax_f32(
    void* topk_weights, void* topk_ids, const void* logits,
    int num_tokens, int num_experts, int topk, int renormalize, void* stream
) {
    if (num_experts <= 0 || num_experts > 128 || topk <= 0 || topk > 8 || topk > num_experts) return -1;
    dim3 block(32, 4);  // 4 warps = 4 tokens per CTA
    int grid = (num_tokens + 3) / 4;
    fused_topk_softmax_masksafe_kernel<<<grid, block, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<float*>(topk_weights),
        reinterpret_cast<int32_t*>(topk_ids),
        reinterpret_cast<const float*>(logits),
        num_tokens,
        num_experts,
        topk,
        renormalize
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_fused_swiglu_bwd_bf16(
    void* dgate, void* dup, const void* dy, const void* gate, const void* up,
    int64_t numel, void* stream
) {
    if ((numel & 7) != 0) return -1;
    int64_t vec_elems = numel >> 3;
    int threads = 256;
    int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
    fused_swiglu_bwd_bf16_vec8_kernel<<<blocks, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(dgate),
        reinterpret_cast<__mt_bfloat16*>(dup),
        reinterpret_cast<const __mt_bfloat16*>(dy),
        reinterpret_cast<const __mt_bfloat16*>(gate),
        reinterpret_cast<const __mt_bfloat16*>(up),
        vec_elems
    );
    return static_cast<int>(musaGetLastError());
}

}  // extern "C"
