"""Reproducible inputs with varied backing storage."""

import torch

from .contracts import TYPES, Workload
from .hardware import budget, discover

CASES = ("normal", "second", "zero", "tiny", "extreme", "constant", "alternating")


def layout_of(x: torch.Tensor) -> str:
    if x.ndim != 2:
        return "other"
    # Singleton dimensions make is_contiguous alone ambiguous. For two
    # rows a transpose also has column stride two, but row stride one.
    m, n = x.shape
    if x.stride() == (2 * n, 2):
        return "stride"
    if x.stride() == (1, m) and (m, n) != (1, 1):
        return "transpose"
    if x.is_contiguous():
        return "offset" if x.storage_offset() else "dense"
    return "other"


def make(
    w: Workload,
    case: str = "normal",
    seed: int = 42,
    device: str = "cuda",
    headroom: int = 1024,
    limit: int = 2048,
) -> tuple[torch.Tensor, ...]:
    if case not in CASES:
        raise ValueError(case)
    if device == "cuda":
        if w.dtype == "bf16" and not discover()["bf16"]:
            raise ValueError("native BF16 unavailable")
        budget(torch.cuda.mem_get_info()[0], w.estimate, headroom, limit)
    else:
        budget(16 << 30, w.estimate, headroom, limit)
    g = torch.Generator(device=device).manual_seed(seed + (case == "second"))
    result = []
    for i, (a, b) in enumerate(w.inputs):
        t = torch.randn((a, b), device=device, generator=g)
        if case == "zero":
            t.zero_()
        if case == "constant":
            t.fill_(0.75)
        if case == "tiny":
            t.mul_(1e-4)
        if case == "extreme":
            t.mul_(8).clamp_(-24, 24)
        if case == "alternating":
            t.fill_(1)
            t[:, ::2].neg_()
        if w.op == "rope" and i:
            if i == 1:
                angles = t[:, : b // 2].repeat(1, 2)
            t = angles.cos() if i == 1 else angles.sin()
        dtype = TYPES[w.dtype]
        if w.layout == "transpose":
            x = torch.empty((b, a), device=device, dtype=dtype).T
        else:
            step = 2 if w.layout == "stride" else 1
            off = int(w.layout == "offset")
            base = torch.full((step * a * b + off,), -73.0, device=device, dtype=dtype)
            x = base[off::step].view(a, b)
        result.append(x.copy_(t))
    return tuple(result)
