"""Hardware, MUSA SDK, topology, and runtime diagnostic checks for MTT S4000."""

from __future__ import annotations

import ctypes
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CheckResult:
    name: str
    status: str  # PASS, WARN, FAIL, INFO
    summary: str
    details: dict[str, Any]


def _run(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return p.returncode, p.stdout.strip()
    except FileNotFoundError:
        return 127, f"command not found: {cmd[0]}"
    except Exception as exc:
        return 1, f"{type(exc).__name__}: {exc}"


def check_musa_devices() -> CheckResult:
    try:
        import torch
        import torch_musa  # noqa: F401
    except Exception as exc:
        return CheckResult("musa_devices", "FAIL", f"Failed to import torch_musa: {exc}", {})

    if not torch.musa.is_available():
        return CheckResult("musa_devices", "FAIL", "torch.musa.is_available() is False", {})

    count = torch.musa.device_count()
    gpus = []
    warnings = []
    for i in range(count):
        props = torch.musa.get_device_properties(i)
        cap = torch.musa.get_device_capability(i)
        free_b, total_b = torch.musa.mem_get_info(i)
        used_gib = (total_b - free_b) / (1024**3)
        free_gib = free_b / (1024**3)
        total_gib = total_b / (1024**3)
        if used_gib > 4.0:
            warnings.append(f"GPU {i} has {used_gib:.2f} GiB pre-occupied memory ({free_gib:.2f} GiB free)")
        gpus.append(
            {
                "id": i,
                "name": props.name,
                "arch": f"mp_{cap[0]}{cap[1]}",
                "capability": list(cap),
                "multi_processor_count": props.multi_processor_count,
                "total_gib": round(total_gib, 2),
                "free_gib": round(free_gib, 2),
                "used_gib": round(used_gib, 2),
            }
        )

    arch = gpus[0]["arch"] if gpus else "unknown"
    mps = gpus[0]["multi_processor_count"] if gpus else 0
    status = "WARN" if warnings else "PASS"
    summary = f"{count}x {gpus[0]['name']} ({arch}, {mps} MPs, {gpus[0]['total_gib']} GiB/card)"
    if warnings:
        summary += f" — {len(warnings)} GPU(s) with pre-occupied VRAM"
    return CheckResult(
        "musa_devices",
        status,
        summary,
        {
            "count": count,
            "bf16_supported": bool(torch.musa.is_bf16_supported()),
            "gpus": gpus,
            "warnings": warnings,
        },
    )


def check_topology() -> CheckResult:
    rc, out = _run(["mthreads-gmi", "topo", "-m"])
    if rc != 0:
        return CheckResult("topology", "WARN", "mthreads-gmi topo -m unavailable", {"output": out})

    lines = [ln for ln in out.splitlines() if ln.strip().startswith("GPU")]
    n_gpu = len(lines)
    gpu_cells = []
    for ln in lines:
        parts = ln.split()
        gpu_cells.extend(parts[1 : 1 + n_gpu])
    has_mtlink = any(c.startswith("MT") for c in gpu_cells)
    has_mpb = any(c == "MPB" for c in gpu_cells)
    has_node = any(c == "NODE" for c in gpu_cells)
    has_sys = any(c == "SYS" for c in gpu_cells)

    links = []
    if has_mtlink:
        links.append("MTLink")
    if has_mpb:
        links.append("PCIe-MPB")
    if has_node:
        links.append("PCIe-NODE")
    if has_sys:
        links.append("Cross-NUMA-SYS")

    summary = f"Detected interconnect fabric: {', '.join(links) if links else 'unknown'}"
    if not has_mtlink:
        summary += " (no MTLink detected; PCIe-only topology)"
    return CheckResult(
        "topology",
        "PASS" if has_mtlink else "INFO",
        summary,
        {
            "has_mtlink": has_mtlink,
            "has_mpb": has_mpb,
            "has_node": has_node,
            "has_sys": has_sys,
            "matrix": lines,
        },
    )


def check_p2p_matrix() -> CheckResult:
    try:
        import torch
        import torch_musa  # noqa: F401
        musart = ctypes.CDLL("/usr/local/musa/lib/libmusart.so")
        can_access = musart.musaDeviceCanAccessPeer
        can_access.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        can_access.restype = ctypes.c_int
    except Exception as exc:
        return CheckResult("p2p_access", "WARN", f"Unable to probe musaDeviceCanAccessPeer: {exc}", {})

    n = torch.musa.device_count()
    matrix = []
    p2p_pairs = 0
    total_pairs = n * (n - 1)
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append(1)
            else:
                val = ctypes.c_int(0)
                rc = can_access(ctypes.byref(val), i, j)
                ok = 1 if (rc == 0 and val.value == 1) else 0
                row.append(ok)
                p2p_pairs += ok
        matrix.append(row)

    status = "PASS" if p2p_pairs == total_pairs else ("INFO" if p2p_pairs > 0 else "WARN")
    return CheckResult(
        "p2p_access",
        status,
        f"P2P peer access enabled for {p2p_pairs}/{total_pairs} directed GPU pairs",
        {"p2p_pairs": p2p_pairs, "total_pairs": total_pairs, "matrix": matrix},
    )


def check_vmm_capability() -> CheckResult:
    """Probe MUSA driver Virtual Memory Management (muMemCreate / CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED)."""
    try:
        libmusa = ctypes.CDLL("libmusa.so")
        has_mem_create = hasattr(libmusa, "muMemCreate")
        has_mem_map = hasattr(libmusa, "muMemMap")
        has_addr_range = hasattr(libmusa, "muMemGetAddressRange_v2")
        vmm_supported = None
        if hasattr(libmusa, "muInit") and hasattr(libmusa, "muDeviceGetAttribute"):
            libmusa.muInit(0)
            val = ctypes.c_int(-1)
            # Attribute 102 is VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED in CUDA/MUSA driver API
            rc = libmusa.muDeviceGetAttribute(ctypes.byref(val), 102, 0)
            if rc == 0:
                vmm_supported = bool(val.value)
        summary = (
            f"libmusa VMM symbols: muMemCreate={has_mem_create}, muMemMap={has_mem_map}, "
            f"muMemGetAddressRange_v2={has_addr_range}, attr102={vmm_supported}"
        )
        return CheckResult(
            "vmm_ipc_probe",
            "PASS" if (has_mem_create and has_mem_map) else "INFO",
            summary,
            {
                "muMemCreate": has_mem_create,
                "muMemMap": has_mem_map,
                "muMemGetAddressRange_v2": has_addr_range,
                "attr_102_vmm_supported": vmm_supported,
            },
        )
    except Exception as exc:
        return CheckResult("vmm_ipc_probe", "WARN", f"Could not load libmusa.so: {exc}", {})


def check_sdk_and_frameworks() -> CheckResult:
    musa_home = os.environ.get("MUSA_HOME", "/usr/local/musa")
    rc_mcc, mcc_out = _run([os.path.join(musa_home, "bin", "mcc"), "--version"])
    rc_gmi, gmi_out = _run(["mthreads-gmi"])
    driver_line = next((ln.strip() for ln in gmi_out.splitlines() if "Driver Version" in ln), "unknown")

    libs = {}
    for pat in ("libmusart.so.*", "libmccl.so.*", "libmudnn.so.*", "libmublas.so.*", "libmupti.so.*"):
        matches = sorted(glob.glob(os.path.join(musa_home, "lib", pat)))
        libs[pat.split(".")[0]] = [os.path.basename(m) for m in matches]

    pkgs = {}
    for mod in ("torch", "torch_musa", "vllm", "triton", "transformers", "flash_attn", "sglang"):
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "installed")
        except Exception:
            pkgs[mod] = None

    return CheckResult(
        "sdk_and_frameworks",
        "PASS" if rc_mcc == 0 and pkgs.get("torch_musa") else "WARN",
        f"{driver_line} | torch={pkgs.get('torch')} | torch_musa={pkgs.get('torch_musa')} | vllm={pkgs.get('vllm')}",
        {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "musa_home": musa_home,
            "mcc_version": mcc_out.splitlines()[:2] if rc_mcc == 0 else mcc_out,
            "driver_line": driver_line,
            "libraries": libs,
            "packages": pkgs,
        },
    )


def check_host_resources() -> CheckResult:
    shm = shutil.disk_usage("/dev/shm") if os.path.exists("/dev/shm") else None
    shm_gib = round(shm.total / (1024**3), 1) if shm else 0.0
    shm_free_gib = round(shm.free / (1024**3), 1) if shm else 0.0

    mem_total_gib = 0.0
    mem_avail_gib = 0.0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    mem_total_gib = round(int(line.split()[1]) / (1024**2), 1)
                elif line.startswith("MemAvailable:"):
                    mem_avail_gib = round(int(line.split()[1]) / (1024**2), 1)
    except OSError:
        pass

    status = "PASS" if shm_gib >= 32 else "WARN"
    return CheckResult(
        "host_resources",
        status,
        f"CPU={os.cpu_count()} vCPU | RAM={mem_avail_gib}/{mem_total_gib} GiB avail | /dev/shm={shm_free_gib}/{shm_gib} GiB",
        {
            "cpu_count": os.cpu_count(),
            "ram_total_gib": mem_total_gib,
            "ram_avail_gib": mem_avail_gib,
            "shm_total_gib": shm_gib,
            "shm_free_gib": shm_free_gib,
        },
    )


def run_doctor() -> dict[str, Any]:
    checks = [
        check_musa_devices(),
        check_sdk_and_frameworks(),
        check_topology(),
        check_p2p_matrix(),
        check_vmm_capability(),
        check_host_resources(),
    ]
    return {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "checks": [asdict(c) for c in checks],
    }
