"""Independent acceptance runs before any measurement."""

from collections.abc import Callable

import torch

from .contracts import TYPES, Workload, oracle
from .workloads import CASES, make


class Rejected(ValueError):
    pass


def compare(w: Workload, actual: torch.Tensor, ref: torch.Tensor) -> dict:
    if (
        actual.shape != w.output
        or actual.device != ref.device
        or actual.dtype != TYPES[w.dtype]
        or not actual.is_contiguous()
    ):
        raise Rejected("output ABI")
    out = actual.double()
    if not torch.isfinite(out).all() or not torch.isfinite(ref).all():
        raise Rejected("nonfinite or incomplete output")
    if not torch.count_nonzero(out) and torch.count_nonzero(ref.to(actual.dtype)):
        raise Rejected("blank output for representable reference")
    err = (out - ref).abs()
    peak = err.max().item()
    norm = (err.norm() / ref.norm().clamp_min(1e-20)).item()
    # Small absolute floors protect cancellations. Relative norm rejects blanket zeros.
    rel = {"fp32": 2e-5, "fp16": 1.5e-3, "bf16": 1e-2}[w.dtype]
    scale = ref.abs().amax().item()
    floor = 2e-6 if w.dtype != "fp16" else 1e-7
    if w.op in ("sum", "matmul", "layernorm", "residual_rms"):
        floor = max(floor, 2e-5 * max(1, scale))
    if torch.any(err > floor + rel * ref.abs()) or (norm > rel * 2 and scale > 1e-6):
        raise Rejected(f"numerical error max={peak:g} relative_l2={norm:g}")
    if w.op == "softmax" and (
        torch.any(out < 0) or torch.any((out.sum(1) - 1).abs() > rel)
    ):
        raise Rejected("probability invariant")
    return {"abs": peak, "relative_l2": norm}


def storage(t: torch.Tensor):
    return t.as_strided((t.untyped_storage().nbytes() // t.element_size(),), (1,), 0)


def verify(
    w: Workload,
    fn: Callable,
    seed: int = 42,
    device: str = "cuda",
    cases=CASES,
    **policy,
) -> dict:
    metrics = {}
    for case in cases:
        xs = make(w, case, seed, device, **policy)
        originals = [storage(t).clone() for t in xs]
        ref = oracle(w.op, *xs)
        if device == "cuda":
            torch.cuda.synchronize()
        old = None
        for _repeat in range(2):
            out = fn(*xs)
            if device == "cuda":
                torch.cuda.synchronize()
            if any(
                out.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
                for t in xs
            ):
                raise Rejected("input alias")
            if any(
                not torch.equal(storage(t), snap)
                for t, snap in zip(xs, originals, strict=False)
            ):
                raise Rejected("input mutation")
            if old is not None and not torch.equal(old, out):
                raise Rejected("nondeterministic")
            metrics[case] = compare(w, out, ref)
            old = out.clone()
    return metrics


def guarded(launch: Callable) -> Callable:
    """Check both output borders on every validation launch."""

    def run(*xs):
        w = launch.workload
        n = w.output[0] * w.output[1]
        raw = xs[0].new_full((n + 128,), -557.0)
        out = raw[64:-64].view(w.output)
        out.fill_(torch.nan)
        launch(out, *xs)
        if not torch.all(raw[:64] == -557.0) or not torch.all(raw[-64:] == -557.0):
            raise Rejected("output guard modified")
        return out

    return run
