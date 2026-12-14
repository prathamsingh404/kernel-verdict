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
