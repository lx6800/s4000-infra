
#include <musa.h>
#include <musa_runtime.h>
#include <stdint.h>
#include <stdio.h>

extern "C" {

struct VmmHandle {
    MUdeviceptr dptr;
    size_t padded_size;
    size_t granularity;
    int device_id;
    MUmemGenericAllocationHandle alloc_handle;
    int mapped;
};

int s4000_vmm_alloc(int device_id, size_t req_bytes, VmmHandle* out) {
    if (!out) return -1;
    muInit(0);
    MUmemAllocationProp prop = {};
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device_id;

    size_t gran = 0;
    MUresult r = muMemGetAllocationGranularity(&gran, &prop, MU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != MUSA_SUCCESS) return (int)r;
    size_t padded = ((req_bytes + gran - 1) / gran) * gran;

    MUdeviceptr dptr = 0;
    r = muMemAddressReserve(&dptr, padded, gran, 0, 0);
    if (r != MUSA_SUCCESS) return (int)r;

    MUmemGenericAllocationHandle handle = 0;
    r = muMemCreate(&handle, padded, &prop, 0);
    if (r != MUSA_SUCCESS) {
        muMemAddressFree(dptr, padded);
        return (int)r;
    }

    r = muMemMap(dptr, padded, 0, handle, 0);
    if (r != MUSA_SUCCESS) {
        muMemRelease(handle);
        muMemAddressFree(dptr, padded);
        return (int)r;
    }

    MUmemAccessDesc desc = {};
    desc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = device_id;
    desc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = muMemSetAccess(dptr, padded, &desc, 1);
    if (r != MUSA_SUCCESS) {
        muMemUnmap(dptr, padded);
        muMemRelease(handle);
        muMemAddressFree(dptr, padded);
        return (int)r;
    }

    out->dptr = dptr;
    out->padded_size = padded;
    out->granularity = gran;
    out->device_id = device_id;
    out->alloc_handle = handle;
    out->mapped = 1;
    return 0;
}

int s4000_vmm_sleep(VmmHandle* h) {
    if (!h || !h->mapped) return 0;
    MUresult r = muMemUnmap(h->dptr, h->padded_size);
    if (r != MUSA_SUCCESS) return (int)r;
    r = muMemRelease(h->alloc_handle);
    if (r != MUSA_SUCCESS) return (int)r;
    h->alloc_handle = 0;
    h->mapped = 0;
    return 0;
}

int s4000_vmm_wake(VmmHandle* h, int zero_async, void* stream) {
    if (!h || h->mapped) return 0;
    MUmemAllocationProp prop = {};
    prop.type = MU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = h->device_id;

    MUmemGenericAllocationHandle handle = 0;
    MUresult r = muMemCreate(&handle, h->padded_size, &prop, 0);
    if (r != MUSA_SUCCESS) return (int)r;
    r = muMemMap(h->dptr, h->padded_size, 0, handle, 0);
    if (r != MUSA_SUCCESS) {
        muMemRelease(handle);
        return (int)r;
    }

    MUmemAccessDesc desc = {};
    desc.location.type = MU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id = h->device_id;
    desc.flags = MU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = muMemSetAccess(h->dptr, h->padded_size, &desc, 1);
    if (r != MUSA_SUCCESS) {
        muMemUnmap(h->dptr, h->padded_size);
        muMemRelease(handle);
        return (int)r;
    }
    h->alloc_handle = handle;
    h->mapped = 1;

    if (zero_async) {
        musaSetDevice(h->device_id);
        musaMemsetAsync((void*)h->dptr, 0, h->padded_size, (musaStream_t)stream);
    }
    return 0;
}

int s4000_vmm_free(VmmHandle* h) {
    if (!h) return 0;
    if (h->mapped) s4000_vmm_sleep(h);
    if (h->dptr) {
        muMemAddressFree(h->dptr, h->padded_size);
        h->dptr = 0;
    }
    return 0;
}

// IPC helper: get handle + base/offset via muMemGetAddressRange_v2
int s4000_ipc_export(void* ptr, void* handle_out_64b, uint64_t* base_out, uint64_t* size_out, uint64_t* offset_out) {
    muInit(0);
    MUdeviceptr base = 0;
    size_t sz = 0;
    MUresult r = muMemGetAddressRange_v2(&base, &sz, (MUdeviceptr)ptr);
    if (r != MUSA_SUCCESS) return (int)r;
    *base_out = (uint64_t)base;
    *size_out = (uint64_t)sz;
    *offset_out = (uint64_t)((uintptr_t)ptr - (uintptr_t)base);
    musaError_t err = musaIpcGetMemHandle((musaIpcMemHandle_t*)handle_out_64b, (void*)base);
    return (int)err;
}

int s4000_ipc_export_raw_subslice(void* ptr, void* handle_out_64b) {
    musaError_t err = musaIpcGetMemHandle((musaIpcMemHandle_t*)handle_out_64b, ptr);
    return (int)err;
}

int s4000_ipc_open_and_read_i32(int dev_id, const void* handle_64b, uint64_t apply_offset, int* first_val_out) {
    musaSetDevice(dev_id);
    void* dev_ptr = nullptr;
    musaError_t err = musaIpcOpenMemHandle(&dev_ptr, *(const musaIpcMemHandle_t*)handle_64b, musaIpcMemLazyEnablePeerAccess);
    if (err != musaSuccess) return (int)err;
    int val = -999999;
    err = musaMemcpy(&val, (const char*)dev_ptr + apply_offset, sizeof(int), musaMemcpyDeviceToHost);
    musaIpcCloseMemHandle(dev_ptr);
    if (err != musaSuccess) return (int)err;
    *first_val_out = val;
    return 0;
}

// Kernel: add 1.0f to first n float32s at virtual address
__global__ void vmm_touch_kernel(float* ptr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ptr[i] = ptr[i] + 2.5f;
}

int s4000_vmm_launch_touch(void* ptr, int n, void* stream) {
    int blocks = (n + 255) / 256;
    vmm_touch_kernel<<<blocks, 256, 0, (musaStream_t)stream>>>((float*)ptr, n);
    return (int)musaGetLastError();
}

}  // extern "C"
