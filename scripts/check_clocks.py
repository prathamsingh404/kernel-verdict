"""Cross-check host clocks against CUDA events over the same synchronized batches."""

import argparse
import fcntl
import time
from pathlib import Path

import torch

from kernelverdict.backend import Candidate
from kernelverdict.contracts import Workload
from kernelverdict.evidence import write
from kernelverdict.hardware import discover, telemetry
from kernelverdict.space import Config
from kernelverdict.timing import summary
from kernelverdict.workloads import make


@torch.no_grad()
def measure():
    w = Workload("residual_rms", 2048, 2048)
    cfg = Config(2048, 4)
    xs = make(w)
    fn = Candidate(w, cfg).run
    raw = time.CLOCK_MONOTONIC_RAW
    result = {
        "gpu": discover()["name"],
        "os": discover()["os"],
        "candidate": cfg.name,
        "before": telemetry(),
        "clock": time.get_clock_info("perf_counter").implementation,
        "batches": {},
    }
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(32):
        fn(*xs)
    start.record()
    end.record()
    for batch in (60, 600, 2000):
        samples = {"event_us": [], "perf_counter_us": [], "monotonic_raw_us": []}
        for _ in range(9):
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            r = time.clock_gettime_ns(raw)
            start.record()
            for _ in range(batch):
                fn(*xs)
            end.record()
            end.synchronize()
            dt_raw = time.clock_gettime_ns(raw) - r
            dt = time.perf_counter_ns() - t
            samples["perf_counter_us"].append(dt / 1000 / batch)
            samples["monotonic_raw_us"].append(dt_raw / 1000 / batch)
            samples["event_us"].append(start.elapsed_time(end) * 1000 / batch)
        rows = {key: summary(vals) for key, vals in samples.items()}
        result["batches"][str(batch)] = rows
        print(batch, {k: round(v["median"], 3) for k, v in rows.items()}, flush=True)
    result["after"] = telemetry()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new file")
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(args.out, measure())
