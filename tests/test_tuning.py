import pytest
import torch

from kernelverdict.contracts import Workload
from kernelverdict.evidence import load, write


def test_record(tmp_path):
    f = tmp_path / "record.json"
    write(f, {"tested": 1})
    assert load(f)["tested"] == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_search(tmp_path):
    from kernelverdict.tuning import Policy, tune

    w = Workload("rmsnorm", 128, 1024)
    data = tune(w, Policy(method="halving", repeats=3, budget=2), tmp_path / "run")
    print(data["timings"])
    assert len(data["screening"]) == 1 and data["winner"] == "eager"
    assert len(data["timings"]) == 2
