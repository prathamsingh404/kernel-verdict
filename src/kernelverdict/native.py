"""Build trusted CUDA source against the selected SM with no shell interpolation."""

import ctypes as ct
import hashlib
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch

from .hardware import discover


@lru_cache(maxsize=8)
def compile_add(source: bytes):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "add.cu").write_bytes(source)
        proc = subprocess.run(
            [
                "nvcc",
                "-shared",
                "-Xcompiler=-fPIC",
                "-Xptxas=-v",
                f"-arch=sm_{discover()['cc']}",
                "add.cu",
                "-o",
                "add.so",
            ],
            cwd=path,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr[-3000:])
        images = []
        if shutil.which("cuobjdump"):
            dump = subprocess.run(
                ["cuobjdump", "-xelf", "all", "add.so"],
                cwd=path,
                capture_output=True,
                timeout=30,
                check=False,
            )
            if dump.returncode == 0:
                images = sorted(
                    hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in path.glob("*.cubin")
                )
        fn = ct.CDLL(str(path / "add.so")).launch
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 5 + [ct.c_void_p]
        fn.restype = ct.c_int
    return fn, proc.stderr, tuple(images)


class CudaAdd:
    def __init__(self, source: Path | None = None):
        self.fn, self.log, self.images = compile_add(
            (source or Path(__file__).with_name("add.cu")).read_bytes()
        )

    def __call__(self, out, x, y, threads):
        status = self.fn(
            out.data_ptr(),
            x.data_ptr(),
            y.data_ptr(),
            *x.shape,
            *x.stride(),
            threads,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError(f"CUDA launch error {status}")
