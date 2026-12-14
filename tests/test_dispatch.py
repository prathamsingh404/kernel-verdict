import pytest
import torch

from kernelverdict.contracts import Workload
from kernelverdict.dispatch import Dispatcher, infer
from kernelverdict.workloads import make


def test_cpu(tmp_path):
    x = torch.randn(5, 3, requires_grad=True)
    d = Dispatcher(tmp_path)
    assert d("add", x, x).requires_grad and d.last == "eager"


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_fallback(tmp_path):
    from kernelverdict.evidence import fingerprint

    w = Workload("add", 7, 135)
    xs = make(w)
    assert infer("add", xs) == w
    assert infer("add", (xs[0], xs[1].T)) is None
    assert fingerprint(w, xs, False) != fingerprint(w, xs, True)
    path = tmp_path / (fingerprint(w, xs, False) + ".json")
    path.write_text("corrupt")
    d = Dispatcher(tmp_path)
    torch.testing.assert_close(d("add", *xs), xs[0] + xs[1])
    assert d.last == "eager"
