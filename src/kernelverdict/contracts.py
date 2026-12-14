"""Explicit rank-two contracts. No broadcasting or implicit casts at the ABI."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

OPS = (
    "add",
    "silu",
    "fma",
    "rmsnorm",
    "layernorm",
    "softmax",
    "swiglu",
    "rope",
    "sum",
    "matmul",
    "residual_rms",
)
TYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
LAYOUTS = ("dense", "offset", "stride", "transpose")
EPS = 1e-5


@dataclass(frozen=True)
class Workload:
    op: str
    m: int
    n: int
    dtype: str = "fp32"
    layout: str = "dense"
    k: int = 0

    def __post_init__(self):
        if self.op not in OPS or self.dtype not in TYPES or self.layout not in LAYOUTS:
            raise ValueError("unknown contract")
        if any(type(x) is not int for x in (self.m, self.n, self.k)) or not (
            1 <= self.m <= 65535 and 1 <= self.n <= 8192
        ):
            raise ValueError("invalid shape")
        if self.op == "rope" and self.n % 2:
            raise ValueError("RoPE requires even width")
        if not (1 <= self.k <= 8192 if self.op == "matmul" else self.k == 0):
            raise ValueError("invalid inner dimension")

    @property
    def inputs(self):
        if self.op == "matmul":
            return ((self.m, self.k), (self.k, self.n))
        arity = {"add": 2, "swiglu": 2, "fma": 3, "residual_rms": 2, "rope": 3}.get(
            self.op, 1
        )
        return ((self.m, self.n),) * arity

    @property
    def output(self):
        return (self.m, 1 if self.op == "sum" else self.n)

    @property
    def estimate(self):
        return 128 * (sum(a * b for a, b in self.inputs) + self.m * self.n) + 2**20


def eager(op: str, x: torch.Tensor, y=None, z=None) -> torch.Tensor:
    return _apply(op, x, y, z).contiguous()


def _apply(op: str, x: torch.Tensor, y=None, z=None) -> torch.Tensor:
    if op == "add":
        return x + y
    if op == "silu":
        return F.silu(x)
    if op == "fma":
        return torch.addcmul(z, x, y)
    if op == "swiglu":
        return (F.silu(x.float()) * y).to(x.dtype)
    if op == "matmul":
        return x @ y
    if op == "softmax":
        return torch.softmax(x, dim=-1)
    if op == "sum":
        return x.sum(dim=-1, keepdim=True)
    if op == "layernorm":
        return F.layer_norm(x, (x.shape[-1],), eps=EPS)
    if op in ("rmsnorm", "residual_rms"):
        a = x if op == "rmsnorm" else x.float() + y
        return F.rms_norm(a, (a.shape[-1],), eps=EPS).to(x.dtype)
    if op == "rope":
        a, b = x.float().chunk(2, -1)
        return (x.float() * y + torch.cat((-b, a), -1) * z).to(x.dtype)
    raise ValueError(op)


def oracle(op: str, *inputs: torch.Tensor) -> torch.Tensor:
    """Evaluate decomposed semantics in float64 without calling the backend."""
    x, *args = [t.double() for t in inputs]
    if op == "add":
        return x + args[0]
    if op == "fma":
        return x * args[0] + args[1]
    if op in ("silu", "swiglu"):
        a = x / (1 + (-x).exp())
        return a if op == "silu" else a * args[0]
    if op == "sum":
        return x.sum(1, keepdim=True)
    if op == "matmul":
        return torch.einsum("ik,kj->ij", x, args[0])
    if op == "softmax":
        a = (x - x.amax(1, keepdim=True)).exp()
        return a / a.sum(1, keepdim=True)
    if op == "rope":
        h = x.size(1) // 2
        r = x.roll(h, 1)
        r[:, :h].neg_()
        return x * args[0] + r * args[1]
    if op == "residual_rms":
        x = x + args[0]
    elif op == "layernorm":
        x = x - x.mean(1, keepdim=True)
    elif op != "rmsnorm":
        raise ValueError(op)
    return x / (x.square().mean(1, keepdim=True) + EPS).sqrt()
