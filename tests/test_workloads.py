import pytest
import torch

from kernelverdict.contracts import LAYOUTS, Workload
from kernelverdict.workloads import layout_of, make


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout(layout):
    w = Workload("rope", 5, 8, layout=layout)
    x, y, z = make(w, device="cpu")
    assert layout_of(x) == layout
    assert torch.equal(x, make(w, device="cpu")[0])
    torch.testing.assert_close(y * y + z * z, torch.ones_like(x))
    assert not torch.equal(x, make(w, "second", device="cpu")[0])


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "m,n", [(1, 128), (2, 128), (127, 1), (127, 2), (2, 2), (1, 1)]
)
def test_exact_storage_recipe(m, n, layout):
    (x,) = make(Workload("silu", m, n, layout=layout), device="cpu")
    # Dense and transposed 1x1 tensors really have the same storage signature.
    expected = "dense" if (m, n, layout) == (1, 1, "transpose") else layout
    assert layout_of(x) == expected
