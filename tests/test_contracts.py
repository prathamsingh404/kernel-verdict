import pytest
import torch

from kernelverdict.contracts import OPS, Workload, eager, oracle


@pytest.mark.parametrize("op", OPS)
def test_eager(op):
    w = Workload(op, 7, 10, k=3 if op == "matmul" else 0)
    xs = [torch.randn(s) for s in w.inputs]
    ref = oracle(op, *xs)
    assert ref.shape == w.output
    torch.testing.assert_close(eager(op, *xs), ref.float(), atol=1e-5, rtol=1e-5)


def test_contract():
    for op, m, n in [
        ("rope", 1, 3),
        ("matmul", 2, 3),
        ("sum", 0, 1),
        ("unknown", 1, 1),
    ]:
        with pytest.raises(ValueError):
            Workload(op, m, n)


@pytest.mark.parametrize("op", OPS)
def test_dense_output(op):
    from kernelverdict.workloads import make

    w = Workload(op, 13, 66, layout="transpose", k=17 if op == "matmul" else 0)
    xs = make(w, device="cpu")
    assert eager(op, *xs).is_contiguous()
