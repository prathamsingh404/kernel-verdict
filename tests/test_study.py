"""Audit published measurements without assuming all future runs win."""

import json
from pathlib import Path

from kernelverdict.evidence import load
from kernelverdict.timing import robust_win, summary
from kernelverdict.workloads import CASES


def test_evidence():
    jobs = json.loads(Path("benchmarks/evaluation.json").read_text())
    for job in jobs:
        d = load(Path("results/study") / job["name"] / "record.json")
        assert d["workload"]["op"] == job["workload"]["op"]
        for name, t in d["timings"].items():
            for unit in ("wall_us", "event_us"):
                assert t[unit] == summary(t[unit]["samples"])
                assert len(t[unit]["samples"]) == d["policy"]["repeats"]
            if name in d["trials"]:
                tr = d["trials"][name]
                assert tr["status"] == "verified"
                assert set(tr["guarded"]) == set(tr["normal"]) == set(CASES)
        winner = d["winner"]
        if winner != "eager":
            assert robust_win(d["timings"]["eager"], d["timings"][winner])
    strict = load(Path("results/strict.json"))
    assert strict["winner"] == "eager" and list(strict["timings"]) == ["eager"]
    assert next(iter(strict["trials"].values()))["gate"] == "sanitizer"
