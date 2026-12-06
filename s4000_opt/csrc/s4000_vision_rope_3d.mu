// SPDX-License-Identifier: Apache-2.0
// Native MTT S4000 (mp_22) Fused 3D Vision RoPE Forward & Backward kernel (BF16).
// Zero int64 division, static shared memory, 1D block (256 threads), grid = (num_tokens, num_heads).
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

namespace {

// Grid = (num_tokens, num_heads), Block = (half) rounded up to warp (32..128):
// Every thread directly owns ONE (tok=blockIdx.x, head=blockIdx.y, d=threadIdx.x)!
// ZERO division, ZERO modulo, ZERO shared memory barriers, 100% coalesced!
template <bool IS_BACKWARD>
__global__ void fused_vision_rope_3d_bf16_direct_kernel(
    __mt_bfloat16* __restrict__ out,
    const __mt_bfloat16* __restrict__ inp,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int num_heads,
    int head_dim
) {
    const int half = head_dim >> 1;
    const int d = threadIdx.x;
    if (d >= half) return;

    const int tok = blockIdx.x;
    const int h = blockIdx.y;

    const int64_t base = (static_cast<int64_t>(tok) * num_heads + h) * head_dim;
    const int64_t cs_idx = static_cast<int64_t>(tok) * half + d;

    const float x0 = __bfloat162float(inp[base + d]);
    const float x1 = __bfloat162float(inp[base + d + half]);
    const float c = cos_tab[cs_idx];
    const float s = sin_tab[cs_idx];

    float y0, y1;
    if (IS_BACKWARD) {
        y0 = x0 * c + x1 * s;
        y1 = x1 * c - x0 * s;
    } else {
        y0 = x0 * c - x1 * s;
        y1 = x1 * c + x0 * s;
    }
    out[base + d] = __float2bfloat16(y0);
    out[base + d + half] = __float2bfloat16(y1);
}

}  // namespace

extern "C" {

int s4000_vision_rope_3d_fwd_bf16(
    void* out, const void* inp, const void* cos_tab, const void* sin_tab,
    int num_tokens, int num_heads, int head_dim, void* stream
) {
    if ((head_dim & 1) != 0) return -1;
    int half = head_dim >> 1;
    int threads = ((half + 31) / 32) * 32;
    dim3 grid(num_tokens, num_heads);
    fused_vision_rope_3d_bf16_direct_kernel<false><<<grid, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(out),
        reinterpret_cast<const __mt_bfloat16*>(inp),
        reinterpret_cast<const float*>(cos_tab),
        reinterpret_cast<const float*>(sin_tab),
        num_heads, head_dim
    );
    return static_cast<int>(musaGetLastError());
}

int s4000_vision_rope_3d_bwd_bf16(
    void* grad_in, const void* grad_out, const void* cos_tab, const void* sin_tab,
    int num_tokens, int num_heads, int head_dim, void* stream
) {
    if ((head_dim & 1) != 0) return -1;
    int half = head_dim >> 1;
    int threads = ((half + 31) / 32) * 32;
    dim3 grid(num_tokens, num_heads);
    fused_vision_rope_3d_bf16_direct_kernel<true><<<grid, threads, 0, reinterpret_cast<musaStream_t>(stream)>>>(
        reinterpret_cast<__mt_bfloat16*>(grad_in),
        reinterpret_cast<const __mt_bfloat16*>(grad_out),
        reinterpret_cast<const float*>(cos_tab),
        reinterpret_cast<const float*>(sin_tab),
        num_heads, head_dim
    );
    return static_cast<int>(musaGetLastError());
}

}  // extern "C"
