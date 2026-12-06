// SPDX-License-Identifier: Apache-2.0
// Native MTT S4000 (mp_22) Custom P2P AllReduce (1-Shot & 2-Shot P2P Reduce-Scatter + DMA AllGather).
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>

namespace {

constexpr int MAX_RANKS = 8;

struct PeerPtrTable {
    const uint4* ptrs[MAX_RANKS];
};

// 1-Shot Direct P2P AllReduce (BF16, vectorized uint4 = 8 x BF16):
// Each rank reads all W peer buffers directly over PCIe P2P, accumulates in FP32, writes output.
template <int W>
__global__ void p2p_allreduce_1shot_bf16_kernel(
    uint4* __restrict__ out,
    PeerPtrTable peers,
    int64_t vec_elems
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < vec_elems; i += stride) {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < W; ++r) {
            uint4 v = peers.ptrs[r][i];
            const __mt_bfloat16* a = reinterpret_cast<const __mt_bfloat16*>(&v);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += __bfloat162float(a[k]);
            }
        }
        uint4 ov;
        __mt_bfloat16* oa = reinterpret_cast<__mt_bfloat16*>(&ov);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            oa[k] = __float2bfloat16(acc[k]);
        }
        out[i] = ov;
    }
}

// 2-Shot Stage 1 (Reduce-Scatter): rank `my_rank` reduces only slice [slice_start, slice_start + slice_vecs)
template <int W>
__global__ void p2p_reduce_scatter_slice_bf16_kernel(
    uint4* __restrict__ out_slice,
    PeerPtrTable peers,
    int64_t slice_start,
    int64_t slice_vecs
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < slice_vecs; i += stride) {
        int64_t gidx = slice_start + i;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int r = 0; r < W; ++r) {
            uint4 v = peers.ptrs[r][gidx];
            const __mt_bfloat16* a = reinterpret_cast<const __mt_bfloat16*>(&v);
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k] += __bfloat162float(a[k]);
            }
        }
        uint4 ov;
        __mt_bfloat16* oa = reinterpret_cast<__mt_bfloat16*>(&ov);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            oa[k] = __float2bfloat16(acc[k]);
        }
        out_slice[i] = ov;
    }
}

// 2-Shot Stage 2 (Direct P2P AllGather kernel: each GPU pulls the other W-1 reduced slices directly)
template <int W>
__global__ void p2p_allgather_slices_bf16_kernel(
    uint4* __restrict__ out_full,
    PeerPtrTable reduced_slices,
    int my_rank,
    int64_t slice_vecs
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int r = 0; r < W; ++r) {
        if (r == my_rank) continue;
        const uint4* src = reduced_slices.ptrs[r];
        uint4* dst = out_full + static_cast<int64_t>(r) * slice_vecs;
        for (int64_t i = idx; i < slice_vecs; i += stride) {
            dst[i] = src[i];
        }
    }
}

}  // namespace

extern "C" {

int s4000_p2p_enable_group(const int* dev_ids, int world_size) {
    for (int i = 0; i < world_size; ++i) {
        musaSetDevice(dev_ids[i]);
        for (int j = 0; j < world_size; ++j) {
            if (i == j) continue;
            int can = 0;
            musaDeviceCanAccessPeer(&can, dev_ids[i], dev_ids[j]);
            if (can) {
                musaError_t err = musaDeviceEnablePeerAccess(dev_ids[j], 0);
                if (err == musaErrorPeerAccessAlreadyEnabled) {
                    musaGetLastError();  // clear benign error
                } else if (err != musaSuccess) {
                    return static_cast<int>(err);
                }
            }
        }
    }
    return 0;
}

int s4000_p2p_allreduce_1shot_bf16(
    const int* dev_ids,
    void** in_ptrs,
    void** out_ptrs,
    void** streams,
    int world_size,
    int64_t numel
) {
    if ((numel & 7) != 0) return -1;
    int64_t vec_elems = numel >> 3;
    PeerPtrTable tbl;
    for (int r = 0; r < world_size; ++r) {
        tbl.ptrs[r] = reinterpret_cast<const uint4*>(in_ptrs[r]);
    }
    int threads = 256;
    int blocks = static_cast<int>((vec_elems + threads - 1) / threads);
    if (blocks > 448) blocks = 448;  // 8 CTAs/MP x 56 MPs

    for (int r = 0; r < world_size; ++r) {
        musaSetDevice(dev_ids[r]);
        musaStream_t s = reinterpret_cast<musaStream_t>(streams[r]);
        uint4* out_v = reinterpret_cast<uint4*>(out_ptrs[r]);
        if (world_size == 2) {
            p2p_allreduce_1shot_bf16_kernel<2><<<blocks, threads, 0, s>>>(out_v, tbl, vec_elems);
        } else if (world_size == 4) {
            p2p_allreduce_1shot_bf16_kernel<4><<<blocks, threads, 0, s>>>(out_v, tbl, vec_elems);
        } else if (world_size == 8) {
            p2p_allreduce_1shot_bf16_kernel<8><<<blocks, threads, 0, s>>>(out_v, tbl, vec_elems);
        } else {
            return -2;
        }
        musaError_t err = musaGetLastError();
        if (err != musaSuccess) return static_cast<int>(err);
    }
    return 0;
}

int s4000_p2p_allreduce_2shot_bf16(
    const int* dev_ids,
    void** in_ptrs,
    void** out_ptrs,
    void** streams,
    int world_size,
    int64_t numel,
    int use_dma_allgather
) {
    if ((numel % (8 * world_size)) != 0) return -1;
    int64_t vec_elems = numel >> 3;
    int64_t slice_vecs = vec_elems / world_size;
    size_t slice_bytes = static_cast<size_t>(slice_vecs) * 16;

    PeerPtrTable in_tbl;
    PeerPtrTable red_tbl;
    for (int r = 0; r < world_size; ++r) {
        in_tbl.ptrs[r] = reinterpret_cast<const uint4*>(in_ptrs[r]);
        red_tbl.ptrs[r] = reinterpret_cast<const uint4*>(out_ptrs[r]) + static_cast<int64_t>(r) * slice_vecs;
    }

    int threads = 256;
    int blocks = static_cast<int>((slice_vecs + threads - 1) / threads);
    if (blocks > 448) blocks = 448;

    // Stage 1: P2P Reduce-Scatter on each GPU
    for (int r = 0; r < world_size; ++r) {
        musaSetDevice(dev_ids[r]);
        musaStream_t s = reinterpret_cast<musaStream_t>(streams[r]);
        uint4* dst_slice = reinterpret_cast<uint4*>(out_ptrs[r]) + static_cast<int64_t>(r) * slice_vecs;
        int64_t s_start = static_cast<int64_t>(r) * slice_vecs;
        if (world_size == 2) {
            p2p_reduce_scatter_slice_bf16_kernel<2><<<blocks, threads, 0, s>>>(dst_slice, in_tbl, s_start, slice_vecs);
        } else if (world_size == 4) {
            p2p_reduce_scatter_slice_bf16_kernel<4><<<blocks, threads, 0, s>>>(dst_slice, in_tbl, s_start, slice_vecs);
        } else if (world_size == 8) {
            p2p_reduce_scatter_slice_bf16_kernel<8><<<blocks, threads, 0, s>>>(dst_slice, in_tbl, s_start, slice_vecs);
        } else {
            return -2;
        }
    }
    // Sync Stage 1 across group via lightweight events
    musaEvent_t evs[MAX_RANKS];
    for (int r = 0; r < world_size; ++r) {
        musaSetDevice(dev_ids[r]);
        musaEventCreateWithFlags(&evs[r], musaEventDisableTiming);
        musaEventRecord(evs[r], reinterpret_cast<musaStream_t>(streams[r]));
    }
    for (int r = 0; r < world_size; ++r) {
        musaSetDevice(dev_ids[r]);
        musaStream_t s = reinterpret_cast<musaStream_t>(streams[r]);
        for (int p = 0; p < world_size; ++p) {
            if (p != r) musaStreamWaitEvent(s, evs[p], 0);
        }
    }

    // Stage 2: P2P AllGather (either async P2P DMA engines or kernel gather)
    if (use_dma_allgather) {
        for (int r = 0; r < world_size; ++r) {
            musaSetDevice(dev_ids[r]);
            musaStream_t s = reinterpret_cast<musaStream_t>(streams[r]);
            for (int step = 1; step < world_size; ++step) {
                int src_r = (r + step) % world_size;
                void* dst_ptr = reinterpret_cast<char*>(out_ptrs[r]) + static_cast<size_t>(src_r) * slice_bytes;
                const void* src_ptr = reinterpret_cast<const char*>(out_ptrs[src_r]) + static_cast<size_t>(src_r) * slice_bytes;
                musaMemcpyPeerAsync(dst_ptr, dev_ids[r], src_ptr, dev_ids[src_r], slice_bytes, s);
            }
        }
    } else {
        for (int r = 0; r < world_size; ++r) {
            musaSetDevice(dev_ids[r]);
            musaStream_t s = reinterpret_cast<musaStream_t>(streams[r]);
            uint4* out_v = reinterpret_cast<uint4*>(out_ptrs[r]);
            if (world_size == 2) {
                p2p_allgather_slices_bf16_kernel<2><<<blocks, threads, 0, s>>>(out_v, red_tbl, r, slice_vecs);
            } else if (world_size == 4) {
                p2p_allgather_slices_bf16_kernel<4><<<blocks, threads, 0, s>>>(out_v, red_tbl, r, slice_vecs);
            } else if (world_size == 8) {
                p2p_allgather_slices_bf16_kernel<8><<<blocks, threads, 0, s>>>(out_v, red_tbl, r, slice_vecs);
            }
        }
    }

    for (int r = 0; r < world_size; ++r) {
        musaSetDevice(dev_ids[r]);
        musaEventDestroy(evs[r]);
    }
    return 0;
}

}  // extern "C"
