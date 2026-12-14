"""Resource checks are intentionally independent of the marketing GPU name."""

import ctypes
import importlib.metadata
import platform
import shutil
import subprocess
from functools import lru_cache

import psutil
import torch


def query(*args: str) -> str | None:
    try:
        return subprocess.check_output(
            args, text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def telemetry() -> dict:
    fields = "temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,memory.free,utilization.gpu,display_active,pstate,driver_version"
    data = query(
        "nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader", "-i", "0"
    )
    battery = psutil.sensors_battery()
    return {
        "ac": None if battery is None else battery.power_plugged,
        "power_plan": query("powercfg.exe", "/getactivescheme"),
        **dict(zip(fields.split(","), data.split(", ") if data else [], strict=False)),
    }


@lru_cache
def discover() -> dict:
    info = {
        "python": platform.python_version(),
        "os": platform.system() + " " + platform.release(),
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "tools": {
            name: bool(shutil.which(name))
            for name in [
                "nvcc",
                "nvidia-smi",
                "compute-sanitizer",
                "ncu",
                "nsys",
                "cuobjdump",
                "nvdisasm",
            ]
        },
        "nvcc": query("nvcc", "--version"),
        "cuda": torch.cuda.is_available(),
    }
    for name in ("triton", "nvidia-cublas-cu12", "nvidia-cuda-runtime-cu12"):
        try:
            info[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    if info["cuda"]:
        p = torch.cuda.get_device_properties(0)
        block = ctypes.c_int()
        # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, cuda.h
        if ctypes.CDLL("libcuda.so.1").cuDeviceGetAttribute(ctypes.byref(block), 1, 0):
            raise RuntimeError("cannot query device thread limit")
        info.update(
            name=p.name,
            cc=p.major * 10 + p.minor,
            sm=p.multi_processor_count,
            vram=p.total_memory,
            shared=p.shared_memory_per_block_optin,
            threads=block.value,
            warp=p.warp_size,
            regs=p.regs_per_multiprocessor,
            sm_threads=p.max_threads_per_multi_processor,
            sm_shared=p.shared_memory_per_multiprocessor,
            bf16=torch.cuda.is_bf16_supported(including_emulation=False),
            cudnn=torch.backends.cudnn.version(),
            driver=telemetry().get("driver_version"),
        )
    return info


def budget(free: int, requested: int, headroom: int = 1024, limit: int = 2048) -> None:
    if min(limit, headroom) <= 0 or requested < 0:
        raise ValueError("invalid memory policy")
    available = min(limit << 20, free - (headroom << 20))
    if requested > available:
        raise MemoryError(f"estimate {requested} exceeds available budget {available}")
