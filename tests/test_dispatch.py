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


def test_missing_decision_is_cached_until_refresh(tmp_path, monkeypatch):
    import kernelverdict.dispatch as dispatch

    w = Workload("rmsnorm", 777, 1024)
    route = Dispatcher(tmp_path)
    calls = []
    original = dispatch.load

    def observe(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(dispatch, "load", observe)
    key = "1" * 64
    for _ in range(3):
        assert route.lookup(w, key) is None
    assert len(calls) == 1 and route.lookup.cache_info().hits == 2
    (tmp_path / (key + ".json")).write_text("broken")
    assert route.lookup(w, key) is None and len(calls) == 1
    route.refresh()
    assert route.lookup(w, key) is None and len(calls) == 2
    assert route.lookup(w, key) is None and len(calls) == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("m,n", [(1, 31), (2, 31), (31, 1), (2, 2)])
def test_narrow_transpose(m, n):
    w = Workload("add", m, n, layout="transpose")
    xs = make(w)
    assert infer(w.op, xs) == w
    torch.testing.assert_close(Dispatcher()(w.op, *xs), xs[0] + xs[1])
