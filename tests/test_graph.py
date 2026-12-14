import pytest
import torch

from kernelverdict.contracts import Workload


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_graph(tmp_path):
    from kernelverdict.integration import graph

    result = graph(
        Workload("residual_rms", 33, 127), tmp_path, tmp_path / "graph.json", repeats=3
    )
    assert result["route"] == "eager" and not result["improved"]
