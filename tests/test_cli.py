import pytest

from kernelverdict.cli import parser
from kernelverdict.contracts import Workload
from kernelverdict.proposals import parse


def test_args():
    a = parser().parse_args(["tune", "sum", "--strict"])
    assert a.strict and a.budget == 4
    assert parse(Workload("sum", 1, 128), '["triton-128-4-1"]')
    with pytest.raises(ValueError):
        parse(Workload("sum", 1, 128), '["bad"]')


@pytest.mark.parametrize(
    "options",
    [
        ["--method", "llm"],
        ["--method", "llm", "--model", "m", "--order", "x"],
        ["--method", "llm", "--model", "m", "--trusted-source", "y"],
        ["--ollama-host", "windows"],
        ["--model", "m"],
    ],
)
def test_live_preflight(options):
    from kernelverdict.cli import validate

    with pytest.raises(ValueError):
        validate(parser().parse_args(["tune", "add", *options]))


def test_live_space():
    from kernelverdict.proposals import offer, validate_live
    from kernelverdict.tuning import Policy

    w = Workload("add", 17, 33)
    p = Policy(method="llm", budget=16)
    hw = {
        "name": "test GPU",
        "cc": 120,
        "sm": 20,
        "warp": 32,
        "threads": 1024,
        "sm_threads": 1536,
    }
    expected = offer(w, hw, p)
    assert expected["count"] == 5  # four 128-wide Triton choices and one CUDA
    assert "cuda-256-8-1" not in expected["choices"]
    assert "triton-256-4-1" not in expected["choices"]
    with pytest.raises(ValueError):
        validate_live(w, hw, p, None, ())
    assert offer(w, hw, Policy(method="llm", budget=1))["count"] == 1
