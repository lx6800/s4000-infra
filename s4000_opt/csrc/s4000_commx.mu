// SPDX-License-Identifier: Apache-2.0
// Production Multi-Process Hardened s4000_commx for Moore Threads MTT S4000 (mp_22, MUSA 5.2).
//
// Engineering breakthroughs beyond single-process P2P prototypes:
//   1. MUSA 5.2 Sub-Slice IPC Offset Fix (muMemGetAddressRange_v2):
//      Safely exports/imports sub-allocated PyTorch caching-allocator buffers across processes
//      without losing non-zero base offsets.
//   2. Strict Memory & Parameter Validation Guards (fail-fast structured error codes):
//      - Null pointer check (-101)
//      - Rank / world_size bounds check (-102)
//      - 16-byte uint4 alignment check (-103)
//      - Device residency check via musaPointerGetAttributes (-104)
//      - Expected device ownership check (-105)
//      - Base allocation byte-bounds check against OOB peer access (-106)
//      - Hardware P2P capability check (-107)
//      - Vectorized element-count check (-108)
//   3. Zero-Host-Sync Device-Side Epoch Barrier + Vectorized 128-bit 1-Shot / 2-Shot P2P AllReduce
//      directly across OS processes (torch.distributed / mp.spawn).
//
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC -lmusa

#include <musa.h>
#include <musa_runtime.h>
#include <musa_bf16.h>
#include <stdint.h>
#include <stddef.h>

namespace {

constexpr int MAX_RANKS = 8;

enum CommxStatus : int {
    COMMX_OK = 0,
    COMMX_ERR_NULL_PTR = -101,
    COMMX_ERR_BAD_RANK = -102,
    COMMX_ERR_MISALIGNED = -103,
    COMMX_ERR_NOT_DEVICE_PTR = -104,
    COMMX_ERR_WRONG_DEVICE = -105,
    COMMX_ERR_OUT_OF_BOUNDS = -106,
    COMMX_ERR_P2P_UNSUPPORTED = -107,
    COMMX_ERR_BAD_COUNT = -108,
    COMMX_ERR_DRIVER = -109,
};

struct PeerPtrs {
    void* p[MAX_RANKS];
};

struct SigPtrs {
    uint64_t* s[MAX_RANKS];
};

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
// Device-side system-scope monotonic epoch barrier (zero host sync!)
// Each rank writes `epoch` into every peer's signal[my_rank] slot and waits
// until all peers have written >= `epoch` into my_signal[r].
// ============================================================================
__global__ void commx_device_barrier_kernel(
    SigPtrs sigs,
    int rank,
    int world_size,
    uint64_t epoch)
{
    int tid = threadIdx.x;
    if (tid == 0) {
        __threadfence_system();
    }
    __syncthreads();

    if (tid < world_size) {
        volatile uint64_t* dst = reinterpret_cast<volatile uint64_t*>(sigs.s[tid] + rank);
        *dst = epoch;
        __threadfence_system();
    }

    if (tid < world_size) {
        volatile uint64_t* src = reinterpret_cast<volatile uint64_t*>(sigs.s[rank] + tid);
        while (*src < epoch) {
            // Spin on volatile PCIe-coherent device memory slot
        }
    }
    __syncthreads();
}

// ============================================================================
// 1-Shot Direct P2P AllReduce (BF16, 128-bit uint4 vectorized, FP32 accumulation)
// Best for latency-bound LLM decode activations (4 KB .. 1 MB).
// ============================================================================
template <int WORLD_SIZE>
__global__ void commx_allreduce_1shot_bf16_kernel(
    __mt_bfloat16* __restrict__ out,
    PeerPtrs peers,
    int64_t num_vec8)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t v = idx; v < num_vec8; v += stride) {
        float acc[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(peers.p[0])[v], acc);

#pragma unroll
        for (int r = 1; r < WORLD_SIZE; ++r) {
            float tmp[8];
            unpack_bf16x8(reinterpret_cast<const uint4*>(peers.p[r])[v], tmp);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += tmp[j];
        }
        reinterpret_cast<uint4*>(out)[v] = pack_bf16x8(acc);
    }
}

// ============================================================================
// 2-Shot Reduce-Scatter + AllGather P2P AllReduce (BF16, 128-bit uint4)
// Best for bandwidth-bound larger payloads (> 1 MB): cuts PCIe read traffic by ~2x!
// ============================================================================
template <int WORLD_SIZE>
__global__ void commx_reducescatter_bf16_kernel(
    __mt_bfloat16* __restrict__ local_scratch,
    PeerPtrs peers,
    int rank,
    int64_t num_vec8)
{
    int64_t chunk = (num_vec8 + WORLD_SIZE - 1) / WORLD_SIZE;
    int64_t v_start = chunk * rank;
    int64_t v_end = min(v_start + chunk, num_vec8);

    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t v = v_start + tid; v < v_end; v += stride) {
        float acc[8];
        unpack_bf16x8(reinterpret_cast<const uint4*>(peers.p[0])[v], acc);
#pragma unroll
        for (int r = 1; r < WORLD_SIZE; ++r) {
            float tmp[8];
            unpack_bf16x8(reinterpret_cast<const uint4*>(peers.p[r])[v], tmp);
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += tmp[j];
        }
        reinterpret_cast<uint4*>(local_scratch)[v] = pack_bf16x8(acc);
    }
}

template <int WORLD_SIZE>
__global__ void commx_allgather_bf16_kernel(
    __mt_bfloat16* __restrict__ out,
    PeerPtrs peer_scratches,
    int64_t num_vec8)
{
    int64_t chunk = (num_vec8 + WORLD_SIZE - 1) / WORLD_SIZE;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

#pragma unroll
    for (int r = 0; r < WORLD_SIZE; ++r) {
        int64_t v_start = chunk * r;
        int64_t v_end = min(v_start + chunk, num_vec8);
        const uint4* src = reinterpret_cast<const uint4*>(peer_scratches.p[r]);
        uint4* dst = reinterpret_cast<uint4*>(out);
        for (int64_t v = v_start + tid; v < v_end; v += stride) {
            dst[v] = src[v];
        }
    }
}

} // namespace

extern "C" {

// Validate pointer residency, alignment, device ownership, and allocation byte bounds.
int s4000_commx_validate_ptr(
    const void* ptr,
    int expected_device,
    size_t required_bytes,
    size_t alignment_bytes)
{
    if (ptr == nullptr) return COMMX_ERR_NULL_PTR;
    if (alignment_bytes > 0 && (reinterpret_cast<uintptr_t>(ptr) % alignment_bytes) != 0) {
        return COMMX_ERR_MISALIGNED;
    }

    musaPointerAttributes attr = {};
    musaError_t err = musaPointerGetAttributes(&attr, ptr);
    if (err != musaSuccess) {
        musaGetLastError(); // clear sticky error
        return COMMX_ERR_NOT_DEVICE_PTR;
    }
    if (attr.type != musaMemoryTypeDevice) {
        return COMMX_ERR_NOT_DEVICE_PTR;
    }
    if (expected_device >= 0 && attr.device != expected_device) {
        return COMMX_ERR_WRONG_DEVICE;
    }

    if (required_bytes > 0) {
        muInit(0);
        MUdeviceptr base = 0;
        size_t alloc_size = 0;
        MUresult r = muMemGetAddressRange_v2(&base, &alloc_size, reinterpret_cast<MUdeviceptr>(ptr));
        if (r != MUSA_SUCCESS) return COMMX_ERR_DRIVER;
        size_t offset = static_cast<size_t>(reinterpret_cast<uintptr_t>(ptr) - static_cast<uintptr_t>(base));
        if (offset + required_bytes > alloc_size) {
            return COMMX_ERR_OUT_OF_BOUNDS;
        }
    }
    return COMMX_OK;
}

// Offset-safe MUSA 5.2 IPC export with full validation.
int s4000_commx_ipc_export(
    const void* ptr,
    int expected_device,
    size_t required_bytes,
    void* handle_out_64b,
    uint64_t* offset_out,
    uint64_t* base_size_out)
{
    if (!handle_out_64b || !offset_out || !base_size_out) return COMMX_ERR_NULL_PTR;
    int vrc = s4000_commx_validate_ptr(ptr, expected_device, required_bytes, 16);
    if (vrc != COMMX_OK) return vrc;

    MUdeviceptr base = 0;
    size_t alloc_size = 0;
    MUresult r = muMemGetAddressRange_v2(&base, &alloc_size, reinterpret_cast<MUdeviceptr>(ptr));
    if (r != MUSA_SUCCESS) return COMMX_ERR_DRIVER;

    *offset_out = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ptr) - static_cast<uintptr_t>(base));
    *base_size_out = static_cast<uint64_t>(alloc_size);

    musaSetDevice(expected_device);
    musaError_t err = musaIpcGetMemHandle(
        reinterpret_cast<musaIpcMemHandle_t*>(handle_out_64b),
        reinterpret_cast<void*>(base));
    if (err != musaSuccess) return static_cast<int>(err);
    return COMMX_OK;
}

// Offset-safe MUSA 5.2 IPC import with P2P & bounds validation.
int s4000_commx_ipc_import(
    int local_device,
    int peer_device,
    const void* handle_64b,
    uint64_t offset,
    uint64_t base_size,
    uint64_t required_bytes,
    void** base_ptr_out,
    void** effective_ptr_out)
{
    if (!handle_64b || !base_ptr_out || !effective_ptr_out) return COMMX_ERR_NULL_PTR;
    if (offset + required_bytes > base_size) return COMMX_ERR_OUT_OF_BOUNDS;
    if ((offset % 16) != 0) return COMMX_ERR_MISALIGNED;

    musaSetDevice(local_device);
    if (local_device != peer_device) {
        int can_access = 0;
        musaError_t pe = musaDeviceCanAccessPeer(&can_access, local_device, peer_device);
        if (pe != musaSuccess || !can_access) return COMMX_ERR_P2P_UNSUPPORTED;
        musaError_t en = musaDeviceEnablePeerAccess(peer_device, 0);
        if (en != musaSuccess && en != musaErrorPeerAccessAlreadyEnabled) {
            musaGetLastError();
            return COMMX_ERR_P2P_UNSUPPORTED;
        }
        musaGetLastError(); // clear AlreadyEnabled if set
    }

    void* base_ptr = nullptr;
    musaError_t err = musaIpcOpenMemHandle(
        &base_ptr,
        *reinterpret_cast<const musaIpcMemHandle_t*>(handle_64b),
        musaIpcMemLazyEnablePeerAccess);
    if (err != musaSuccess) return static_cast<int>(err);

    *base_ptr_out = base_ptr;
    *effective_ptr_out = static_cast<void*>(static_cast<char*>(base_ptr) + offset);
    return COMMX_OK;
}

int s4000_commx_ipc_close(int local_device, void* base_ptr) {
    if (!base_ptr) return COMMX_OK;
    musaSetDevice(local_device);
    musaError_t err = musaIpcCloseMemHandle(base_ptr);
    return (err == musaSuccess) ? COMMX_OK : static_cast<int>(err);
}

// Launch hardened multi-process P2P AllReduce (auto-selects 1-shot vs 2-shot).
// `epoch_in_out` is incremented by 2 (1-shot) or 3 (2-shot) per call.
int s4000_commx_allreduce_bf16(
    void* out,
    void* local_scratch,
    void** peer_inputs,
    void** peer_scratches,
    void** peer_signals,
    int local_device,
    int rank,
    int world_size,
    int64_t numel,
    uint64_t* epoch_in_out,
    int force_mode, // 0=auto, 1=1shot, 2=2shot
    int validate_ptrs,
    void* stream)
{
    if (world_size < 2 || world_size > MAX_RANKS || rank < 0 || rank >= world_size) {
        return COMMX_ERR_BAD_RANK;
    }
    if (numel <= 0 || (numel & 7) != 0) {
        return COMMX_ERR_BAD_COUNT;
    }
    if (!out || !peer_inputs || !peer_signals || !epoch_in_out) {
        return COMMX_ERR_NULL_PTR;
    }

    size_t req_bytes = static_cast<size_t>(numel) * 2;
    if (validate_ptrs) {
        int rc = s4000_commx_validate_ptr(out, local_device, req_bytes, 16);
        if (rc != COMMX_OK) return rc;
        rc = s4000_commx_validate_ptr(peer_inputs[rank], local_device, req_bytes, 16);
        if (rc != COMMX_OK) return rc;
        for (int r = 0; r < world_size; ++r) {
            if (!peer_inputs[r] || !peer_signals[r]) return COMMX_ERR_NULL_PTR;
            if ((reinterpret_cast<uintptr_t>(peer_inputs[r]) & 15) != 0) return COMMX_ERR_MISALIGNED;
        }
    }

    PeerPtrs p_in = {};
    PeerPtrs p_sc = {};
    SigPtrs p_sig = {};
    for (int r = 0; r < world_size; ++r) {
        p_in.p[r] = peer_inputs[r];
        p_sc.p[r] = peer_scratches ? peer_scratches[r] : nullptr;
        p_sig.s[r] = reinterpret_cast<uint64_t*>(peer_signals[r]);
    }

    musaStream_t s = reinterpret_cast<musaStream_t>(stream);
    int64_t num_vec8 = numel >> 3;
    int threads = 256;
    int64_t raw_blocks = (num_vec8 + threads - 1) / threads;
    int blocks = static_cast<int>(raw_blocks > 224 ? 224 : raw_blocks);
    if (blocks < 1) blocks = 1;

    // Auto-select 1-shot for <= 1 MB (524,288 bf16), 2-shot for > 1 MB (if scratch provided)
    int use_2shot = 0;
    if (force_mode == 2) use_2shot = 1;
    else if (force_mode == 0 && req_bytes > (1u << 20) && local_scratch && peer_scratches) use_2shot = 1;

    uint64_t ep = *epoch_in_out;

    // Barrier 1: Ensure all ranks' inputs are ready before reading peer buffers
    ep += 1;
    commx_device_barrier_kernel<<<1, 32, 0, s>>>(p_sig, rank, world_size, ep);

    if (!use_2shot) {
        auto* out_p = reinterpret_cast<__mt_bfloat16*>(out);
        if (world_size == 2)      commx_allreduce_1shot_bf16_kernel<2><<<blocks, threads, 0, s>>>(out_p, p_in, num_vec8);
        else if (world_size == 3) commx_allreduce_1shot_bf16_kernel<3><<<blocks, threads, 0, s>>>(out_p, p_in, num_vec8);
        else if (world_size == 4) commx_allreduce_1shot_bf16_kernel<4><<<blocks, threads, 0, s>>>(out_p, p_in, num_vec8);
        else if (world_size == 8) commx_allreduce_1shot_bf16_kernel<8><<<blocks, threads, 0, s>>>(out_p, p_in, num_vec8);
        else return COMMX_ERR_BAD_RANK;

        // Barrier 2: Ensure all peers have finished reading inputs before caller mutates them
        ep += 1;
        commx_device_barrier_kernel<<<1, 32, 0, s>>>(p_sig, rank, world_size, ep);
    } else {
        auto* sc_p = reinterpret_cast<__mt_bfloat16*>(local_scratch);
        auto* out_p = reinterpret_cast<__mt_bfloat16*>(out);
        int64_t raw_rs = ((num_vec8 / world_size) + threads - 1) / threads + 1;
        int rs_blocks = static_cast<int>(raw_rs > 224 ? 224 : raw_rs);

        if (world_size == 2)      commx_reducescatter_bf16_kernel<2><<<rs_blocks, threads, 0, s>>>(sc_p, p_in, rank, num_vec8);
        else if (world_size == 3) commx_reducescatter_bf16_kernel<3><<<rs_blocks, threads, 0, s>>>(sc_p, p_in, rank, num_vec8);
        else if (world_size == 4) commx_reducescatter_bf16_kernel<4><<<rs_blocks, threads, 0, s>>>(sc_p, p_in, rank, num_vec8);
        else if (world_size == 8) commx_reducescatter_bf16_kernel<8><<<rs_blocks, threads, 0, s>>>(sc_p, p_in, rank, num_vec8);
        else return COMMX_ERR_BAD_RANK;

        ep += 1;
        commx_device_barrier_kernel<<<1, 32, 0, s>>>(p_sig, rank, world_size, ep);

        if (world_size == 2)      commx_allgather_bf16_kernel<2><<<rs_blocks, threads, 0, s>>>(out_p, p_sc, num_vec8);
        else if (world_size == 3) commx_allgather_bf16_kernel<3><<<rs_blocks, threads, 0, s>>>(out_p, p_sc, num_vec8);
        else if (world_size == 4) commx_allgather_bf16_kernel<4><<<rs_blocks, threads, 0, s>>>(out_p, p_sc, num_vec8);
        else if (world_size == 8) commx_allgather_bf16_kernel<8><<<rs_blocks, threads, 0, s>>>(out_p, p_sc, num_vec8);

        ep += 1;
        commx_device_barrier_kernel<<<1, 32, 0, s>>>(p_sig, rank, world_size, ep);
    }

    *epoch_in_out = ep;
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? COMMX_OK : static_cast<int>(err);
}

} // extern "C"
