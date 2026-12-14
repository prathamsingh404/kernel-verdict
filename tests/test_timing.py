import pytest
import torch

from kernelverdict.timing import benchmark, robust_win, summary


def test_margin():
    def pair(a):
        return dict.fromkeys(("event_us", "wall_us"), summary(a))

    base = pair([99, 100, 101])
    assert robust_win(base, pair([80, 81, 82]))
    assert not robust_win(base, pair([60, 97, 140]))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_clock():
    x = torch.randn((256, 1024), device="cuda")
    data = benchmark({"a": torch.add, "b": torch.add}, (x, x), 5, 50)
    print(data["timings"])
    assert len(data["order"]) == 5
    assert all(t["wall_us"]["minimum"] > 0 for t in data["timings"].values())
