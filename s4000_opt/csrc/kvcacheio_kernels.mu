// SPDX-License-Identifier: Apache-2.0
// Native MTT S4000 (mp_22) PCIe Gen5 KV-Cache Offload Engine (musa_kvcacheio).
// Pure extern "C" ABI with uint4 (128-bit) vectorized GPU Gather/Scatter + RAII MusaDeviceGuard.
// Compiled with: mcc --offload-arch=mp_22 -O3 -fno-fast-math -shared -fPIC

#include <musa_runtime.h>
#include <stdint.h>

namespace {

struct MusaDeviceGuard {
    int prev_dev = -1;
    bool switched = false;

    explicit MusaDeviceGuard(int target_dev) {
        if (target_dev >= 0 && musaGetDevice(&prev_dev) == musaSuccess && prev_dev != target_dev) {
            if (musaSetDevice(target_dev) == musaSuccess) {
                switched = true;
            }
        }
    }

    ~MusaDeviceGuard() {
        if (switched && prev_dev >= 0) {
            musaSetDevice(prev_dev);
        }
    }
};

// Gather non-contiguous KV pages from paged GPU pool into contiguous GPU staging buffer.
// page_bytes must be a multiple of 16 (uint4).
__global__ void kv_gather_uint4_kernel(
    uint4* __restrict__ staging,
    const uint4* __restrict__ pool,
    const int64_t* __restrict__ page_indices,
    int num_pages,
    int vec_per_page
) {
    int page_slot = blockIdx.x;
    if (page_slot >= num_pages) return;
    int64_t src_page = page_indices[page_slot];
    const uint4* src = pool + src_page * static_cast<int64_t>(vec_per_page);
    uint4* dst = staging + static_cast<int64_t>(page_slot) * static_cast<int64_t>(vec_per_page);
    for (int i = threadIdx.x; i < vec_per_page; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// Scatter contiguous GPU staging buffer back into non-contiguous KV pool pages.
__global__ void kv_scatter_uint4_kernel(
    uint4* __restrict__ pool,
    const uint4* __restrict__ staging,
    const int64_t* __restrict__ page_indices,
    int num_pages,
    int vec_per_page
) {
    int page_slot = blockIdx.x;
    if (page_slot >= num_pages) return;
    int64_t dst_page = page_indices[page_slot];
    uint4* dst = pool + dst_page * static_cast<int64_t>(vec_per_page);
    const uint4* src = staging + static_cast<int64_t>(page_slot) * static_cast<int64_t>(vec_per_page);
    for (int i = threadIdx.x; i < vec_per_page; i += blockDim.x) {
        dst[i] = src[i];
    }
}

}  // namespace

extern "C" {

// Offload (D2H): GPU uint4 gather -> single contiguous async PCIe Gen5 D2H DMA.
int s4000_kv_offload_d2h(
    int device_id,
    void* host_dst_pinned,
    void* gpu_staging,
    const void* gpu_pool,
    const int64_t* gpu_page_indices,
    int num_pages,
    int page_bytes,
    void* stream
) {
    if ((page_bytes & 15) != 0 || num_pages <= 0) return -1;
    MusaDeviceGuard guard(device_id);
    int vec_per_page = page_bytes >> 4;
    int threads = vec_per_page < 256 ? ((vec_per_page + 31) / 32) * 32 : 256;
    if (threads < 32) threads = 32;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    kv_gather_uint4_kernel<<<num_pages, threads, 0, s>>>(
        reinterpret_cast<uint4*>(gpu_staging),
        reinterpret_cast<const uint4*>(gpu_pool),
        gpu_page_indices,
        num_pages,
        vec_per_page
    );
    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    size_t total_bytes = static_cast<size_t>(num_pages) * static_cast<size_t>(page_bytes);
    err = musaMemcpyAsync(host_dst_pinned, gpu_staging, total_bytes, musaMemcpyDeviceToHost, s);
    return static_cast<int>(err);
}

// Reload / Prefetch (H2D): single contiguous async PCIe Gen5 H2D DMA -> GPU uint4 scatter.
int s4000_kv_reload_h2d(
    int device_id,
    void* gpu_pool,
    void* gpu_staging,
    const void* host_src_pinned,
    const int64_t* gpu_page_indices,
    int num_pages,
    int page_bytes,
    void* stream
) {
    if ((page_bytes & 15) != 0 || num_pages <= 0) return -1;
    MusaDeviceGuard guard(device_id);
    int vec_per_page = page_bytes >> 4;
    int threads = vec_per_page < 256 ? ((vec_per_page + 31) / 32) * 32 : 256;
    if (threads < 32) threads = 32;
    musaStream_t s = reinterpret_cast<musaStream_t>(stream);

    size_t total_bytes = static_cast<size_t>(num_pages) * static_cast<size_t>(page_bytes);
    musaError_t err = musaMemcpyAsync(gpu_staging, host_src_pinned, total_bytes, musaMemcpyHostToDevice, s);
    if (err != musaSuccess) return static_cast<int>(err);

    kv_scatter_uint4_kernel<<<num_pages, threads, 0, s>>>(
        reinterpret_cast<uint4*>(gpu_pool),
        reinterpret_cast<const uint4*>(gpu_staging),
        gpu_page_indices,
        num_pages,
        vec_per_page
    );
    return static_cast<int>(musaGetLastError());
}

}  // extern "C"
