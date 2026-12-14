"""Translate compatible workload metadata only. Never import benchmark code."""

import ast
from pathlib import Path

from .contracts import Workload


def kernelbench_softmax(source: Path, scale: tuple[int, int] | None = None) -> Workload:
    if source.name != "23_Softmax.py":
        raise ValueError("only L1 softmax is mapped")
    tree = ast.parse(source.read_text())
    sizes = {
        n.targets[0].id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and isinstance(n.value, ast.Constant)
    }
    if not any(
        isinstance(n, ast.Call)
        and ast.unparse(n.func) == "torch.softmax"
        and any(k.arg == "dim" and ast.unparse(k.value) == "1" for k in n.keywords)
        for n in ast.walk(tree)
    ):
        raise ValueError("expected row softmax")
    m, n = scale or (sizes["batch_size"], sizes["dim"])
    return Workload("softmax", m, n)


def flashinfer_shape(definition: dict, axes: dict, dtype: str) -> Workload:
    """Map dimensions only. Discard learned weights, quantization and other semantics."""
    op = definition["op_type"]
    if op not in ("rmsnorm", "fused_add_rmsnorm"):
        raise ValueError("unsupported family")

    def size(k):
        axis = definition["axes"][k]
        return axis["value"] if axis["type"] == "const" else axes[k]

    return Workload(
        "rmsnorm" if op == "rmsnorm" else "residual_rms",
        size("batch_size"),
        size("hidden_size"),
        dtype,
    )
