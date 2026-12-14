from pathlib import Path

import pytest
import torch

from kernelverdict.contracts import Workload
from kernelverdict.space import grid
from kernelverdict.verification import guarded, verify


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_external():
    from kernelverdict.external import submission

    w = Workload("add", 17, 131)
    candidate = submission(w, grid(w)[0], Path("examples/submitted_add.py"))
    verify(w, guarded(candidate))
    assert candidate.kernel.n_regs > 0
