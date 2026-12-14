"""Trusted local submissions. Isolation here protects experiment continuity only."""

import hashlib
import sys
import types
from pathlib import Path

from .backend import Candidate
from .native import CudaAdd
from .space import Config


def submission(w, c: Config, path: Path):
    if not path.is_file() or path.stat().st_size > 262144:
        raise ValueError("expected small source file")
    if path.suffix == ".cu" and c.backend == "cuda":
        obj = Candidate(w, c)
        obj.native = CudaAdd(path)
        return obj
    if path.suffix != ".py" or c.backend != "triton":
        raise ValueError("incompatible submission")
    src = path.read_bytes()
    mod = types.ModuleType("submission_" + hashlib.sha256(src).hexdigest())
    mod.__file__ = str(path.resolve())
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)  # noqa: S102 - explicitly trusted submissions only

    class Submitted(Candidate):
        def __call__(self, out, *xs):
            self.kernel = mod.launch(out, xs, self.config)
            if not hasattr(self.kernel, "asm"):
                raise ValueError("return a compiled Triton kernel")

    return Submitted(w, c)
