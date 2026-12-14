import pytest
import torch

from kernelverdict.contracts import Workload
from kernelverdict.profiling import logical_bytes, resources


def test_bytes():
    assert logical_bytes(Workload("add", 2, 5)) == 120


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_metadata(tmp_path):
    from kernelverdict.backend import Candidate
    from kernelverdict.space import grid
    from kernelverdict.workloads import make

    w = Workload("softmax", 32, 512)
    obj = Candidate(w, grid(w)[0])
    obj.run(*make(w))
    data = resources(obj, tmp_path)
    print(data)
    assert data["registers"] > 0 and (tmp_path / "code.ptx").exists()


def test_required_evidence():
    from kernelverdict.profiling import missing_evidence

    rows = {"eager": {"kernels": ["a"]}, "candidate": {"kernels": []}}
    assert missing_evidence(rows, True, True) == ["inductor", "profile/candidate"]
    assert not missing_evidence(rows, False, False)
    rows["candidate"] = {"kernels": ["b"], "profile_error": "lost records"}
    assert missing_evidence(rows, True, False) == ["profile/candidate"]
    rows["candidate"].pop("profile_error")
    assert not missing_evidence(rows, True, False)
