"""Hot data, equivalent allocating calls, balanced ordering and raw samples."""

import math
import random
import statistics as stats
import time
from collections.abc import Callable

import torch

HOST_CLOCK = (
    "CLOCK_MONOTONIC_RAW" if hasattr(time, "CLOCK_MONOTONIC_RAW") else "perf_counter_ns"
)


def host_ns():
    if HOST_CLOCK == "CLOCK_MONOTONIC_RAW":
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return time.perf_counter_ns()


def summary(values: list[float]) -> dict:
    if len(values) < 3 or min(values) <= 0:
        raise ValueError("insufficient timing resolution")
    med = stats.median(values)
    return {
        "median": med,
        "mad": stats.median(abs(x - med) for x in values),
        "minimum": min(values),
        "maximum": max(values),
        "samples": values,
    }


def benchmark(
    fns: dict[str, Callable],
    xs: tuple,
    repeats: int = 11,
    batch: int = 30,
    seed: int = 42,
) -> dict:
    if not 3 <= repeats <= 201 or not 1 <= batch <= 1000:
        raise ValueError("invalid timing budget")
    rng = random.Random(seed)
    samples = {name: {"event_us": [], "wall_us": []} for name in fns}
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for f in fns.values():
        for _ in range(8):
            f(*xs)
    start.record()
    end.record()
    torch.cuda.synchronize()
    order = []
    for i in range(repeats):
        names = list(fns)
        if i % 2 == 0:
            rng.shuffle(names)
        else:
            names = order[-1][::-1]
        order.append(names)
        for name in names:
            f = fns[name]
            torch.cuda.synchronize()
            t = host_ns()
            start.record()
            for _ in range(batch):
                f(*xs)
            end.record()
            end.synchronize()
            elapsed = host_ns() - t
            samples[name]["event_us"].append(start.elapsed_time(end) * 1000 / batch)
            samples[name]["wall_us"].append(elapsed / 1000 / batch)
    return {
        "host_clock": HOST_CLOCK,
        "batch": batch,
        "order": order,
        "timings": {
            k: {unit: summary(data) for unit, data in v.items()}
            for k, v in samples.items()
        },
    }


def robust_win(base: dict, test: dict, margin: float = 0.03) -> bool:
    for u in ("event_us", "wall_us"):
        b, t = base[u], test[u]
        n = len(b["samples"])
        if n < 9 or len(t["samples"]) != n:
            return False
        for series in (b, t):
            if not math.isfinite(series["mad"]) or series["mad"] < 0:
                return False
            if any(
                not math.isfinite(v) or v <= 0
                for v in (series["median"], *series["samples"])
            ):
                return False
        if any(s["mad"] > 0.12 * s["median"] for s in (b, t)):
            return False
        if t["median"] + t["mad"] >= (b["median"] - b["mad"]) * (1 - margin):
            return False
        if (
            sum(
                y < x * (1 - margin)
                for x, y in zip(b["samples"], t["samples"], strict=False)
            )
            < 0.8 * n
        ):
            return False
    return True
