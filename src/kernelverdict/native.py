"""Build trusted CUDA source against the selected SM with no shell interpolation."""

import ctypes as ct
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
        fn = ct.CDLL(str(path / "add.so")).launch
        fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 5 + [ct.c_void_p]
        fn.restype = ct.c_int
    return fn, proc.stderr


class CudaAdd:
    def __init__(self, source: Path | None = None):
        self.fn, self.log = compile_add(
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
