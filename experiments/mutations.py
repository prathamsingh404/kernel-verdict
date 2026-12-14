"""Negative controls. All writes stay inside owned storage, including guard tests."""

from pathlib import Path

import torch

from kernelverdict.contracts import Workload
from kernelverdict.evidence import write
from kernelverdict.verification import Rejected, guarded, verify
from kernelverdict.workloads import make


def evaluate():
    w = Workload("add", 31, 257, layout="stride")
    result = {}

    def normal(x, y):
        return x + y

    def tiny(x, y):
        return torch.where((x + y).abs().amax() < 0.01, torch.zeros_like(x), x + y)

    def modify(x, y):
        out = x + y
        x.zero_()
        return out

    def incomplete(x, y):
        out = x + y
        out[-1, -1] = torch.nan
        return out

    def clobber(out, x, y):
        out.copy_(x + y)
        out.as_strided((1,), (1,), 0).zero_()

    clobber.workload = w
    for name, fn in [
        ("control", normal),
        ("tiny", tiny),
        ("mutation", modify),
        ("partial", incomplete),
        ("guard", guarded(clobber)),
    ]:
        xs = make(w)
        expected = normal(*xs)
        if name == "guard":
            # Same launcher with a guard region but only the visible output checked.
            raw = xs[0].new_empty((w.m * w.n + 128,))
            actual = raw[64:-64].view(w.output)
            clobber(actual, *xs)
        else:
            actual = fn(*xs)
        weak = torch.allclose(expected, actual)
        reason = None
        try:
            verify(w, fn)
        except Rejected as exc:
            reason = str(exc)
        result[name] = {
            "single_random_pass": weak,
            "full_pass": reason is None,
            "reason": reason,
        }
        assert (reason is None) == (name == "control")
    return result


if __name__ == "__main__":
    data = evaluate()
    print(data)
    write(Path("runs/mutations.json"), data)
