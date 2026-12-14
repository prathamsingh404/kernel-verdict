"""Projection graph with dispatch included in every measured invocation."""

from pathlib import Path

import torch

from .contracts import Workload, eager, oracle
from .dispatch import Dispatcher
from .evidence import write
from .profiling import profile_cohort
from .timing import benchmark, robust_win
from .workloads import make


class Project(torch.nn.Module):
    def __init__(self, op, route):
        super().__init__()
        self.op, self.route = op, route

    def forward(self, x, y, weight):
        return self.route(self.op, x, y) @ weight


@torch.no_grad()
def graph(
    w: Workload,
    root: Path,
    path: Path,
    strict=False,
    inductor=False,
    seed=142,
    repeats=11,
    batch=30,
    profile=False,
) -> dict:
    if w.op not in ("residual_rms", "swiglu", "add"):
        raise ValueError("graph requires residual_rms, swiglu or add")
    x, y = make(w, seed=seed)
    weight = make(Workload("silu", w.n, 128, w.dtype), seed=seed + 1)[0] / w.n**0.5
    xs = (x, y, weight)
    ref = oracle(w.op, x, y).to(x.dtype).double() @ weight.double()
    router = Dispatcher(root, strict)
    fns = {"eager": Project(w.op, eager), "routed": Project(w.op, router)}
    data = {"shape": list(x.shape), "op": w.op, "seed": seed, "errors": {}}
    if inductor:
        try:
            compiled = torch.compile(fns["eager"], fullgraph=True)
            compiled(*xs)
            fns["inductor"] = compiled
        except Exception as exc:
            data["compile_error"] = str(exc)[:500]
    for k, f in fns.items():
        out = f(*xs).double()
        delta = out - ref
        ratio = (delta.norm() / ref.norm().clamp_min(1e-20)).item()
        if (
            not torch.isfinite(out).all()
            or ratio > {"fp32": 1e-4, "fp16": 0.003, "bf16": 0.02}[w.dtype]
        ):
            raise ValueError(f"graph mismatch {k} {ratio}")
        data["errors"][k] = {"abs": delta.abs().max().item(), "relative_l2": ratio}
    data.update(benchmark(fns, xs, repeats, batch, seed))
    data["route"] = router.last
    data["improved"] = router.last != "eager" and robust_win(
        data["timings"]["eager"], data["timings"]["routed"]
    )
    if profile:
        profile_cohort(fns, xs, data["timings"], path.parent)
    write(path, data)
    return data
