"""Hot data, equivalent allocating calls, balanced ordering and raw samples."""

import random
import statistics as stats
import time
from collections.abc import Callable

import torch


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
    for _ in range(repeats):
        names = list(fns)
        rng.shuffle(names)
        order.append(names)
        for name in names:
            f = fns[name]
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            start.record()
            for _ in range(batch):
                f(*xs)
            end.record()
            end.synchronize()
            elapsed = time.perf_counter_ns() - t
            samples[name]["event_us"].append(start.elapsed_time(end) * 1000 / batch)
            samples[name]["wall_us"].append(elapsed / 1000 / batch)
    return {
        "batch": batch,
        "order": order,
        "timings": {
            k: {unit: summary(data) for unit, data in v.items()}
            for k, v in samples.items()
        },
    }


def robust_win(base: dict, test: dict, margin: float = 0.03) -> bool:
    return all(
        test[u]["median"] + test[u]["mad"]
        < (base[u]["median"] - base[u]["mad"]) * (1 - margin)
        for u in ("event_us", "wall_us")
    )
