import pytest
import torch

from kernelverdict.contracts import OPS, Workload
from kernelverdict.space import grid
from kernelverdict.verification import guarded, verify

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
]


@pytest.mark.parametrize("op", [o for o in OPS if o != "matmul"])
def test_template(op):
    from kernelverdict.backend import Candidate

    w = Workload(op, 13, 130 if op == "rope" else 129, layout="stride")
    c = Candidate(w, grid(w)[0])
    report = verify(w, guarded(c))
    print(op, c.kernel.n_regs, max(v["abs"] for v in report.values()))
    assert len(report) == 7
