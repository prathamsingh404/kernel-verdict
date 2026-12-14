"""Finite configurations, validated before compilation or cache reuse."""

import random
from dataclasses import dataclass
from itertools import product

from .contracts import Workload

POINT = ("add", "silu", "fma", "rope", "swiglu")


@dataclass(frozen=True)
class Config:
    tile: int
    warps: int
    stages: int = 1
    backend: str = "triton"

    @property
    def name(self):
        return f"{self.backend}-{self.tile}-{self.warps}-{self.stages}"


def grid(w: Workload) -> list[Config]:
    if w.op == "matmul":
        return [
            Config(b, t, s) for b, t, s in product((32, 64, 128), (4, 8), (2, 3, 4))
        ]
    sizes = (128, 256, 512, 1024) if w.op in POINT else (1 << (w.n - 1).bit_length(),)
    choices = [Config(b, t) for t, b in product((4, 2, 8, 1), sizes)]
    if w.op == "add" and w.dtype == "fp32":
        choices += [Config(t * 32, t, 1, "cuda") for t in (4, 8)]
    return choices


def constraint(w: Workload, c: Config, hw: dict, prune: bool = True) -> str | None:
    if c not in grid(w):
        return "unknown configuration"
    if hw["cc"] < 80 or hw["warp"] != 32:
        return "unsupported architecture"
    if w.dtype == "bf16" and not hw["bf16"]:
        return "BF16 capability"
    if c.warps * hw["warp"] > hw["threads"]:
        return "thread limit"
    if w.op == "matmul":
        # Two tiles of K=32 per pipeline stage. The compiler may reuse stages.
        size = 4 if w.dtype == "fp32" else 2
        if prune and 2 * c.tile * 32 * size * c.stages > hw["shared"]:
            return "estimated shared memory"
    if prune and w.op in POINT and c.tile > max(128, w.n * 2):
        return "excess padding"
    return None


def schedule(w: Workload, hw: dict, method: str, seed: int, prune: bool = True):
    options = grid(w)
    if method == "random":
        random.Random(seed).shuffle(options)
    elif method == "analytical":
        options.sort(key=lambda c: abs(c.tile - min(w.n, 512)) + abs(c.warps - 4) * 16)
    elif method not in ("grid", "halving"):
        raise ValueError(method)
    return [(c, constraint(w, c, hw, prune)) for c in options]
