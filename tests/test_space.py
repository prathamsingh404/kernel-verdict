from kernelverdict.contracts import Workload
from kernelverdict.space import Config, constraint, schedule


def test_limits():
    w = Workload("matmul", 1024, 1024, k=128)
    hw = {"cc": 120, "warp": 32, "threads": 1024, "shared": 101376}
    assert constraint(w, Config(128, 4, 4), hw)
    assert constraint(w, Config(256, 4, 4), hw, False)
    assert schedule(w, hw, "random", 1) == schedule(w, hw, "random", 1)
    assert any(reason is None for _, reason in schedule(w, hw, "grid", 3))
