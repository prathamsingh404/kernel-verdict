"""Allocating runtime wrapper with a separate instrumentable out ABI."""

import triton

from .contracts import Workload
from .hardware import discover
from .kernels import matmul, point, reduce_row
from .space import POINT, Config, constraint


class Candidate:
    def __init__(self, w: Workload, c: Config):
        if reason := constraint(w, c, discover(), False):
            raise ValueError(reason)
        self.workload = w
        self.config = c
        self.kernel = None
        self.native = None
        if c.backend == "cuda":
            from .native import CudaAdd

            self.native = CudaAdd()
        elif c.backend != "triton":
            raise ValueError(c.backend)

    def __call__(self, out, *xs):
        w, c = self.workload, self.config
        if self.native is not None:
            return self.native(out, *xs, c.tile)
        x = xs[0]
        y = xs[1] if len(xs) > 1 else x
        z = xs[2] if len(xs) > 2 else x
        kw = {"num_warps": c.warps, "num_stages": c.stages}
        if w.op in POINT:
            grid = (w.m, triton.cdiv(w.n, c.tile))
            self.kernel = point[grid](
                x, y, z, out, w.n, *x.stride(), w.op, c.tile, **kw
            )
        elif w.op == "matmul":
            grid = (triton.cdiv(w.m, c.tile), triton.cdiv(w.n, c.tile))
            self.kernel = matmul[grid](
                x, y, out, w.m, w.n, w.k, *x.stride(), *y.stride(), c.tile, **kw
            )
        else:
            self.kernel = reduce_row[(w.m,)](
                x, y, out, w.n, *x.stride(), w.op, c.tile, **kw
            )

    def run(self, *xs):
        out = xs[0].new_empty(self.workload.output)
        self(out, *xs)
        return out
