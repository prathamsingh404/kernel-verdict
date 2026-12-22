import pytest

from kernelverdict.timing import robust_win, summary


def timings(event, wall):
    return {"event_us": summary(event), "wall_us": summary(wall)}


@pytest.mark.parametrize("metric", ["event_us", "wall_us"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("median", float("nan")),
        ("mad", -1),
        ("mad", float("inf")),
        ("sample", 0),
        ("sample", float("nan")),
    ],
)
def test_invalid_evidence_cannot_win(metric, field, value):
    base = timings([100] * 10, [100] * 10)
    candidate = timings([50] * 10, [50] * 10)
    assert robust_win(base, candidate)
    if field == "sample":
        candidate[metric]["samples"][0] = value
    else:
        candidate[metric][field] = value
    assert not robust_win(base, candidate)


def test_paired_wins_required_on_both_clocks():
    base = timings([100] * 10, [100] * 10)
    assert robust_win(base, timings([50] * 10, [50] * 8 + [101] * 2))
    assert not robust_win(base, timings([50] * 10, [50] * 7 + [101] * 3))
    assert not robust_win(base, timings([50] * 9, [50] * 10))


def test_reversed_pairs_and_per_call_units(monkeypatch):
    from kernelverdict import timing

    class ClockEvent:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, end):
            return 0.1

    monkeypatch.setattr(timing.torch.cuda, "Event", ClockEvent)
    monkeypatch.setattr(timing.torch.cuda, "synchronize", lambda: None)
    clock = iter(range(0, 2_000_000, 100_000))
    monkeypatch.setattr(timing, "host_ns", lambda: next(clock))
    calls = []
    result = timing.benchmark(
        {"a": lambda: calls.append("a"), "b": lambda: calls.append("b")},
        (),
        repeats=4,
        batch=5,
    )
    for i in (0, 2):
        assert result["order"][i] == result["order"][i + 1][::-1]
    for name in ("a", "b"):
        assert calls.count(name) == 8 + 4 * 5
        for metric in ("event_us", "wall_us"):
            assert result["timings"][name][metric]["samples"] == [20.0] * 4
    with pytest.raises(ValueError):
        timing.benchmark({}, (), repeats=2)
