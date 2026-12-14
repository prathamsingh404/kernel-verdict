"""Test an exact route against a fitted fixed kernel on new inputs.

Fit with four RMSNorm shapes. Measure an equally weighted five-call sequence
including a fifth row count kept out of fitting. No production traffic weights.
"""

import argparse
import fcntl
import statistics
import tempfile
from pathlib import Path

import torch

from kernelverdict.backend import Candidate
from kernelverdict.contracts import Workload, eager, oracle
from kernelverdict.dispatch import Dispatcher, register
from kernelverdict.evidence import code_id, fingerprint, load, write
from kernelverdict.hardware import discover, telemetry
from kernelverdict.space import Config
from kernelverdict.timing import benchmark, robust_win
from kernelverdict.verification import compare
from kernelverdict.workloads import make

TRAIN = (1, 128, 1024, 4096)
HOLDOUT = 777


def fit(training):
    if len(training) != len(TRAIN):
        raise ValueError("incomplete training set")
    elapsed = []
    for d in training:
        row = {
            name: d["timings"][name]["wall_us"]["median"]
            for name, t in d["trials"].items()
            if t["status"] == "verified" and name in d["timings"]
        }
        elapsed.append(row)
    common = set.intersection(*(set(r) for r in elapsed))
    if not common:
        raise ValueError("no common verified kernels")
    scores = {k: statistics.mean(r[k] for r in elapsed) for k in sorted(common)}
    return min(scores, key=scores.get), scores


@torch.no_grad()
def evaluate(root: Path, cache: Path):
    ds = [load(root / f"shape-{m}" / "record.json") for m in TRAIN]
    fixed, scores = fit(ds)
    for record in ds:
        register(record, cache)
    # Read the fifth shape only after the fixed configuration has been chosen.
    ds.append(load(root / "holdout" / "record.json"))
    router = Dispatcher(cache)
    data = {
        "code": code_id(),
        "hardware": discover(),
        "before": telemetry(),
        "fit_rows": TRAIN,
        "holdout_rows": HOLDOUT,
        "fit_mean_wall_us": scores,
        "fixed": fixed,
        "shapes": [],
    }
    kernels = []
    inputs = []
    for m, d in zip((*TRAIN, HOLDOUT), ds, strict=True):
        w = Workload(**d["workload"])
        if (
            w != Workload("rmsnorm", m, 1024)
            or d["code"] != code_id()
            or d["source"]
            or d["policy"]["strict"]
        ):
            raise ValueError("unexpected workload, source or policy")
        trial = d["trials"][fixed]
        if trial["status"] != "verified" or fixed not in d["timings"]:
            raise ValueError("fixed kernel has no evidence for this shape")
        seed = 9021 + m
        (x,) = make(w, seed=seed)
        if d["key"] != fingerprint(w, (x,), False):
            raise ValueError("runtime mismatch")
        kernel = Candidate(w, Config(**trial["config"]))
        kernels.append(kernel)
        inputs.append(x)
        ref = oracle("rmsnorm", x)
        values = {
            "eager": eager("rmsnorm", x),
            "fixed": kernel.run(x),
            "routed": router("rmsnorm", x),
        }
        errors = {name: compare(w, value, ref) for name, value in values.items()}
        if ("eager" if m == HOLDOUT else d["winner"]) != router.last:
            raise ValueError("registered winner did not transfer to test inputs")
        data["shapes"].append(
            {
                "m": m,
                "seed": seed,
                "key": d["key"],
                "route": router.last,
                "errors": errors,
            }
        )

    def run_fixed(*xs):
        for k, x in zip(kernels, xs, strict=True):
            k.run(x)

    def run_eager(*xs):
        for x in xs:
            eager("rmsnorm", x)

    def run_routed(*xs):
        for x in xs:
            router("rmsnorm", x)

    data.update(
        benchmark(
            {"eager": run_eager, "fixed": run_fixed, "routed": run_routed},
            tuple(inputs),
            repeats=31,
            batch=60,
            seed=827,
        )
    )
    data["after"] = telemetry()
    rows = data["timings"]
    data["routed_win"] = {
        name: robust_win(rows[name], rows["routed"]) for name in ("eager", "fixed")
    }
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if args.out.exists():
        p.error("choose a fresh destination")
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=args.study) as cache:
            result = evaluate(args.study, Path(cache))
        write(args.out, result)
        print(result["fixed"], result["routed_win"])
        print(
            "5-call sequence, median wall us",
            {n: round(t["wall_us"]["median"], 2) for n, t in result["timings"].items()},
        )
