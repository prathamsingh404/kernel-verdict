"""Replay only a locally exported, digest-pinned residual_rms launch via CUDA Driver API."""

import ctypes as ct
import hashlib
import json
import os
import sys
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def replay(root: Path, expected_digest: str):
    raw = (root / "launch.json").read_bytes()
    if sha(raw) != expected_digest:
        raise ValueError("unexpected manifest digest")
    spec = json.loads(raw)
    m, n, threads, smem = (spec[k] for k in ("m", "n", "threads", "shared"))
    if not (
        1 <= m <= 65535
        and 1 < n <= 8192
        and threads in (32, 64, 128, 256)
        and 0 <= smem <= 49152
        and m * n <= 2**24
    ):
        raise ValueError("unsupported dimensions")

    def fetch(name):
        data = (root / name).read_bytes()
        if sha(data) != spec["files"][name]:
            raise ValueError("corrupt " + name)
        return data

    image = fetch("code.cubin")
    x, y = fetch("x.bin"), fetch("y.bin")
    size = 4 * m * n
    if len(x) != size or len(y) != size:
        raise ValueError("input size mismatch")
    lib = (
        ct.WinDLL("nvcuda.dll", winmode=0x800)
        if os.name == "nt"
        else ct.CDLL("libcuda.so.1")
    )

    def call(name, *args):
        code = getattr(lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with CUDA error {code}")

    call("cuInit", 0)
    uuid = ct.create_string_buffer(16)
    call("cuDeviceGetUuid_v2", uuid, 0)
    if sha(uuid.raw) != spec["gpu"]:
        raise ValueError("physical GPU mismatch")
    ctx, mod, kernel = ct.c_void_p(), ct.c_void_p(), ct.c_void_p()
    call("cuDevicePrimaryCtxRetain", ct.byref(ctx), 0)
    try:
        call("cuCtxSetCurrent", ctx)
        free, total = ct.c_size_t(), ct.c_size_t()
        call("cuMemGetInfo_v2", ct.byref(free), ct.byref(total))
        if free.value < 3 * size + (1 << 30):
            raise MemoryError("insufficient device headroom")
        call("cuModuleLoadData", ct.byref(mod), image)
        call("cuModuleGetFunction", ct.byref(kernel), mod, b"reduce_row")
        values = [ct.c_uint64() for _ in range(3)]
        for ptr in values:
            call("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(size))
        for ptr, host in zip(values[:2], (x, y), strict=True):
            call("cuMemcpyHtoD_v2", ptr, host, ct.c_size_t(size))
        # Leading dimension, followed by two unused Triton scratch pointers.
        params = [*values, ct.c_int(n), ct.c_uint64(0), ct.c_uint64(0)]
        argv = (ct.c_void_p * 6)(*(ct.addressof(p) for p in params))
        out = ct.create_string_buffer(size)
        for _ in range(2):
            call("cuMemsetD8_v2", values[2], 255, ct.c_size_t(size))
            call(
                "cuLaunchKernel", kernel, m, 1, 1, threads, 1, 1, smem, None, argv, None
            )
            call("cuCtxSynchronize")
            call("cuMemcpyDtoH_v2", out, values[2], ct.c_size_t(size))
            if sha(out.raw) != spec["output_sha256"]:
                raise ValueError("result mismatch")
        for ptr in values:
            call("cuMemFree_v2", ptr)
        call("cuModuleUnload", mod)
    finally:
        call("cuDevicePrimaryCtxRelease_v2", 0)
    report = {
        "candidate": spec["candidate"],
        "binary_sha256": sha(image),
        "output_sha256": sha(out.raw),
        "matched_launches": 2,
        "physical_gpu_match": True,
        "platform": sys.platform,
    }
    print(json.dumps(report), flush=True)
    (root / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), sys.argv[2])
