#!/usr/bin/env python3
"""Phase 6 Hardware Audit: Native MUSA VMM sleep_mode (0 graph recaptures) & MUSA 5.2 IPC Sub-Slice Offset Audit."""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import torch
import torch_musa  # noqa: F401


VMM_CPP = r"""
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
"""


class VmmHandle(ctypes.Structure):
    _fields_ = [
        ("dptr", ctypes.c_uint64),
        ("padded_size", ctypes.c_size_t),
        ("granularity", ctypes.c_size_t),
        ("device_id", ctypes.c_int),
        ("alloc_handle", ctypes.c_uint64),
        ("mapped", ctypes.c_int),
    ]


def build_vmm_lib(src_path: Path, out_so: Path) -> ctypes.CDLL:
    src_path.write_text(VMM_CPP, encoding="utf-8")
    cmd = [
        "/usr/local/musa/bin/mcc",
        "--offload-arch=mp_22",
        "-O3",
        "-shared",
        "-fPIC",
        str(src_path),
        "-lmusa",
        "-o",
        str(out_so),
    ]
    print("Compiling VMM/IPC lib:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(out_so))
    lib.s4000_vmm_alloc.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(VmmHandle)]
    lib.s4000_vmm_sleep.argtypes = [ctypes.POINTER(VmmHandle)]
    lib.s4000_vmm_wake.argtypes = [ctypes.POINTER(VmmHandle), ctypes.c_int, ctypes.c_void_p]
    lib.s4000_vmm_free.argtypes = [ctypes.POINTER(VmmHandle)]
    lib.s4000_vmm_launch_touch.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.s4000_ipc_export.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.s4000_ipc_export_raw_subslice.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.s4000_ipc_open_and_read_i32.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
    return lib


def test_vmm_sleep_wake_zero_recapture(lib: ctypes.CDLL, device_id: int = 0, alloc_gib: int = 16) -> dict:
    """Allocate 16 GiB VMM buffer, capture a MUSA Graph touching its VA, sleep (free VRAM), wake, replay with 0 recaptures."""
    torch.musa.set_device(device_id)
    dev = f"musa:{device_id}"
    free_before, total_b = torch.musa.mem_get_info(device_id)

    h = VmmHandle()
    req_bytes = alloc_gib * (1024**3)
    t0 = time.perf_counter()
    rc = lib.s4000_vmm_alloc(device_id, req_bytes, ctypes.byref(h))
    alloc_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"s4000_vmm_alloc failed rc={rc}"
    free_after_alloc, _ = torch.musa.mem_get_info(device_id)

    # Zero-initialize first 4096 floats and capture a MUSA Graph touching h.dptr
    musart = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
    musart.musaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    musart.musaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    musart.musaMemset(ctypes.c_void_p(h.dptr), 0, 4096 * 4)
    torch.musa.synchronize(device_id)

    n = 4096
    # Capture MUSA Graph on a non-default stream
    g = torch.musa.MUSAGraph()
    s = torch.musa.Stream(device=dev)
    with torch.musa.stream(s):
        lib.s4000_vmm_launch_touch(ctypes.c_void_p(h.dptr), n, ctypes.c_void_p(s.musa_stream))
    s.synchronize()
    # Reset back to 0 before capture
    musart.musaMemset(ctypes.c_void_p(h.dptr), 0, n * 4)
    torch.musa.synchronize(device_id)

    with torch.musa.graph(g):
        cur_s = torch.musa.current_stream(device_id).musa_stream
        lib.s4000_vmm_launch_touch(ctypes.c_void_p(h.dptr), n, ctypes.c_void_p(cur_s))
    torch.musa.synchronize(device_id)

    # Replay BEFORE sleep: expect 2.5f
    g.replay()
    torch.musa.synchronize(device_id)
    val_before = ctypes.c_float(0.0)
    musart.musaMemcpy(ctypes.byref(val_before), ctypes.c_void_p(h.dptr), 4, 2)  # 2 = D2H

    # SLEEP: unmap + release physical pages (VA preserved!)
    t0 = time.perf_counter()
    rc = lib.s4000_vmm_sleep(ctypes.byref(h))
    sleep_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"s4000_vmm_sleep failed rc={rc}"
    free_after_sleep, _ = torch.musa.mem_get_info(device_id)

    # WAKE: re-create + re-map to EXACT SAME VA + async zero dirty pages
    t0 = time.perf_counter()
    cur_s = torch.musa.current_stream(device_id).musa_stream
    rc = lib.s4000_vmm_wake(ctypes.byref(h), 1, ctypes.c_void_p(cur_s))
    torch.musa.synchronize(device_id)
    wake_ms = (time.perf_counter() - t0) * 1000.0
    assert rc == 0, f"s4000_vmm_wake failed rc={rc}"
    free_after_wake, _ = torch.musa.mem_get_info(device_id)

    # Replay THE EXACT SAME MUSA GRAPH WITHOUT RECAPTURING!
    g.replay()
    torch.musa.synchronize(device_id)
    val_after = ctypes.c_float(0.0)
    musart.musaMemcpy(ctypes.byref(val_after), ctypes.c_void_p(h.dptr), 4, 2)

    lib.s4000_vmm_free(ctypes.byref(h))
    del g

    freed_gib = round((free_after_sleep - free_after_alloc) / (1024**3), 2)
    res = {
        "device_id": device_id,
        "requested_gib": alloc_gib,
        "granularity_mb": round(h.granularity / (1024**2), 2),
        "alloc_ms": round(alloc_ms, 2),
        "sleep_ms": round(sleep_ms, 2),
        "wake_plus_zero_ms": round(wake_ms, 2),
        "vram_freed_on_sleep_gib": freed_gib,
        "graph_output_before_sleep": val_before.value,
        "graph_output_after_wake_zero_recapture": val_after.value,
        "zero_recapture_exact_match": (val_before.value == 2.5 and val_after.value == 2.5),
    }
    print(
        f"  [VMM sleep_mode {alloc_gib} GiB] freed={freed_gib} GiB | sleep={res['sleep_ms']} ms "
        f"| wake+zero={res['wake_plus_zero_ms']} ms | graph_before={val_before.value} -> graph_after={val_after.value} "
        f"| zero_recapture_ok={res['zero_recapture_exact_match']}",
        flush=True,
    )
    return res


def _ipc_reader_proc(so_path: str, dst_dev: int, raw_handle: bytes, safe_handle: bytes, safe_offset: int, q) -> None:
    lib = ctypes.CDLL(so_path)
    lib.s4000_ipc_open_and_read_i32.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
    raw_val = ctypes.c_int(-1)
    safe_val = ctypes.c_int(-1)
    rc_raw = lib.s4000_ipc_open_and_read_i32(dst_dev, raw_handle, 0, ctypes.byref(raw_val))
    rc_safe = lib.s4000_ipc_open_and_read_i32(dst_dev, safe_handle, safe_offset, ctypes.byref(safe_val))
    q.put((rc_raw, raw_val.value, rc_safe, safe_val.value))


def test_ipc_subslice_offset(lib: ctypes.CDLL, so_path: str, src_dev: int = 4, dst_dev: int = 5) -> dict:
    """Test whether raw musaIpcGetMemHandle on a sub-slice loses offset vs muMemGetAddressRange_v2 base+offset."""
    torch.musa.set_device(src_dev)
    # Allocate 16 MiB slab on src_dev, write sentinel 111111 at offset 0 and 777777 at offset +4 MiB
    slab = torch.full((4 * 1024 * 1024,), 111111, dtype=torch.int32, device=f"musa:{src_dev}")
    slice_idx = 1024 * 1024  # +4 MiB
    sub = slab[slice_idx:]
    sub[0] = 777777
    torch.musa.synchronize(src_dev)

    raw_handle = ctypes.create_string_buffer(64)
    safe_handle = ctypes.create_string_buffer(64)
    base = ctypes.c_uint64(0)
    size = ctypes.c_uint64(0)
    offset = ctypes.c_uint64(0)

    rc_raw_exp = lib.s4000_ipc_export_raw_subslice(ctypes.c_void_p(sub.data_ptr()), raw_handle)
    rc_safe_exp = lib.s4000_ipc_export(ctypes.c_void_p(sub.data_ptr()), safe_handle, ctypes.byref(base), ctypes.byref(size), ctypes.byref(offset))

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_ipc_reader_proc, args=(so_path, dst_dev, raw_handle.raw, safe_handle.raw, offset.value, q))
    p.start()
    p.join(timeout=30)
    rc_raw_open, raw_val, rc_safe_open, safe_val = q.get()

    del slab, sub
    torch.musa.empty_cache()

    res = {
        "src_dev": src_dev,
        "dst_dev": dst_dev,
        "expected_subslice_value": 777777,
        "base_sentinel_value": 111111,
        "resolved_offset_bytes": int(offset.value),
        "raw_subslice_ipc_rc": [rc_raw_exp, rc_raw_open],
        "raw_subslice_ipc_read_value": raw_val,
        "raw_ipc_lost_offset_trap": (raw_val == 111111),
        "safe_base_plus_offset_rc": [rc_safe_exp, rc_safe_open],
        "safe_base_plus_offset_read_value": safe_val,
        "safe_ipc_exact_match": (safe_val == 777777),
    }
    print(
        f"  [MUSA 5.2 IPC Sub-Slice Audit GPU {src_dev}->GPU {dst_dev}] offset={offset.value}B | "
        f"raw_ipc_read={raw_val} (trap_triggered={res['raw_ipc_lost_offset_trap']}) | "
        f"safe_base+offset_read={safe_val} (exact_ok={res['safe_ipc_exact_match']})",
        flush=True,
    )
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output", default="results/phase6_vmm_and_ipc.json")
    args = parser.parse_args()

    src_mu = Path("s4000_opt/csrc/s4000_vmm_ipc.mu")
    out_so = Path("s4000_opt/csrc/lib_s4000_vmm_ipc.so")
    lib = build_vmm_lib(src_mu, out_so)

    print("\n=== 1. Native MUSA VMM sleep_mode (16 GiB, 0 Graph Recaptures) ===")
    vmm_res = test_vmm_sleep_wake_zero_recapture(lib, device_id=0, alloc_gib=16)

    print("\n=== 2. MUSA 5.2 Cross-Process IPC Sub-Slice Offset Trap Audit ===")
    ipc_res = test_ipc_subslice_offset(lib, str(out_so.resolve()), src_dev=4, dst_dev=5)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "vmm_sleep_mode": vmm_res,
        "ipc_subslice_audit": ipc_res,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
