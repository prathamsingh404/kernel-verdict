import pytest
import torch

from kernelverdict.contracts import Workload
from kernelverdict.verification import Rejected, guarded, verify

W = Workload("add", 4, 33)


@pytest.mark.parametrize(
    "bad",
    [
        lambda x, y: x,
        lambda x, y: x.add_(y).clone(),
        lambda x, y: torch.zeros_like(x),
        lambda x, y: (x + y).half(),
        lambda x, y: (x + y)[:, 1:],
        lambda x, y: (x + y).fill_(torch.nan),
    ],
)
def test_fault(bad):
    with pytest.raises(Rejected):
        verify(W, bad, device="cpu")


@pytest.mark.parametrize("overrun", [True, False])
def test_guard(overrun):
    def launch(out, x, y):
        out[:, :-1].copy_((x + y)[:, :-1])
        if overrun:
            out.as_strided((1,), (1,), 0).zero_()

    launch.workload = W
    with pytest.raises(Rejected, match="guard" if overrun else "incomplete"):
        verify(W, guarded(launch), device="cpu")


def test_tiny():
    x = torch.full((4, 33), 1e-6)
    assert torch.allclose(x, x * 0, atol=1e-5)
    with pytest.raises(Rejected):
        verify(W, lambda a, b: a * 0, device="cpu", cases=("tiny",))


def test_sub_micro_shortcut():
    from kernelverdict.verification import compare

    with pytest.raises(Rejected, match="blank output"):
        compare(
            W, torch.zeros(W.output), torch.full(W.output, 1e-7, dtype=torch.float64)
        )
