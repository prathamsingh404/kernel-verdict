import pytest

from kernelverdict.hardware import budget, discover


def test_budget():
    budget(4 << 30, 2 << 30)
    for free in (3 << 30, 2 << 30):
        with pytest.raises(MemoryError):
            budget(free, (2 << 30) + 1)
    with pytest.raises(MemoryError):
        budget(1 << 30, 1)
    assert "cuda" in discover()
