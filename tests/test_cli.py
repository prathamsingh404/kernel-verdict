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
