import pytest

from kernelverdict.adapters import flashinfer_shape, kernelbench_softmax


def test_import(tmp_path):
    src = tmp_path / "23_Softmax.py"
    src.write_text(
        "batch_size=4096\ndim=393216\nraise RuntimeError()\ntorch.softmax(x,dim=1)"
    )
    with pytest.raises(ValueError):
        kernelbench_softmax(src)
    assert kernelbench_softmax(src, (128, 1024)).n == 1024
    definition = {
        "op_type": "rmsnorm",
        "axes": {
            "batch_size": {"type": "var"},
            "hidden_size": {"type": "const", "value": 4096},
        },
    }
    assert flashinfer_shape(definition, {"batch_size": 3}, "fp16").m == 3
