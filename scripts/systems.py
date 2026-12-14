"""Profile a fresh eager/routed projection with Nsight Systems on Linux.

Run the launcher, never pass --target directly. Full timelines remain local.
"""

import argparse
import fcntl
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path


def workload(run: Path, cache: Path, out: Path):
    import torch

    from kernelverdict.contracts import Workload, eager, oracle
    from kernelverdict.dispatch import Dispatcher
    from kernelverdict.evidence import code_id, fingerprint, load, write
    from kernelverdict.integration import Project
    from kernelverdict.workloads import make

    record = load(run / "record.json")
    if record["source"] or record["winner"] == "eager" or record["code"] != code_id():
        raise ValueError("expected a current promoted built-in candidate")
    w = Workload(**record["workload"])
    if w.op not in ("residual_rms", "swiglu", "add"):
        raise ValueError("requires a projection-compatible operation")
    policy = record["policy"]
    seed = policy["seed"] + 100
    with torch.no_grad():
        x, y = make(w, seed=seed)
        weight = make(Workload("silu", w.n, 128, w.dtype), seed=seed + 1)[0] / w.n**0.5
        xs = x, y, weight
        if fingerprint(w, (x, y), policy["strict"]) != record["key"]:
            raise ValueError("runtime mismatch")
        router = Dispatcher(cache, policy["strict"])
        fns = {"eager": Project(w.op, eager), "routed": Project(w.op, router)}
        ref = oracle(w.op, x, y).to(x.dtype).double() @ weight.double()
        for fn in fns.values():
            fn(*xs)
        if router.last != record["winner"]:
            raise ValueError("cache did not match the run")
        torch.cuda.synchronize()
        outputs = {}
        with torch.cuda.profiler.profile():
            for name, fn in fns.items():
                with torch.cuda.nvtx.range("kv." + name):
                    outputs[name] = fn(*xs)
                    torch.cuda.synchronize()
        errors = {}
        for name, value in outputs.items():
            err = (value.double() - ref).norm() / ref.norm().clamp_min(1e-20)
            if (
                not torch.isfinite(err)
                or err.item() > {"fp32": 1e-4, "fp16": 0.003, "bf16": 0.02}[w.dtype]
            ):
                raise ValueError("profiled result differs from projection oracle")
            errors[name] = err.item()
        if router.last != record["winner"]:
            raise ValueError("profiled route mismatch")
        write(
            out / "projection.json",
            {
                "key": record["key"],
                "code": record["code"],
                "workload": record["workload"],
                "seed": seed,
                "projection_width": 128,
                "strict": policy["strict"],
                "route": router.last,
                "relative_l2": errors,
            },
        )


def summarize(folder: Path, version: str):
    info = json.loads((folder / "projection.json").read_text())
    with sqlite3.connect(
        (folder / "trace.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        ranges = db.execute("""SELECT COALESCE(a.text, s.value),a.start,a.end
            FROM NVTX_EVENTS a LEFT JOIN StringIds s ON a.textId=s.id
            WHERE COALESCE(a.text,s.value) IN ('kv.eager','kv.routed') ORDER BY a.start""").fetchall()
        if [r[0] for r in ranges] != ["kv.eager", "kv.routed"]:
            raise ValueError("expected two labeled ranges")
        events = {}
        for label, start, end in ranges:
            rows = db.execute(
                """SELECT s.value,k.start,k.end,k.gridX,k.gridY,k.gridZ,
                  k.blockX,k.blockY,k.blockZ,k.registersPerThread,k.sharedMemoryExecuted,
                  k.staticSharedMemory,k.dynamicSharedMemory
                  FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName
                  WHERE k.start>=? AND k.end<=? ORDER BY k.start""",
                (start, end),
            ).fetchall()
            if not rows or any(r[2] <= r[1] for r in rows):
                raise ValueError("missing device launches for " + label)
            events[label] = {
                "range_ns": end - start,
                "kernels": [
                    {
                        "name": r[0],
                        "start_ns": r[1] - start,
                        "duration_ns": r[2] - r[1],
                        "grid": list(r[3:6]),
                        "block": list(r[6:9]),
                        "registers_per_thread": r[9],
                        "shared_memory_executed": r[10],
                        "static_shared_bytes": r[11],
                        "dynamic_shared_bytes": r[12],
                    }
                    for r in rows
                ],
            }
    info.update(nsys=version, ranges=events)
    (folder / "systems.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def profile(run: Path, cache: Path, out: Path):
    version = subprocess.check_output(
        ["nsys", "--version"], text=True, timeout=15
    ).strip()
    out.mkdir(parents=True, exist_ok=False)
    script = Path(__file__).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "trace"
        subprocess.run(
            [
                "nsys",
                "profile",
                "--sample=none",
                "--cpuctxsw=none",
                "--trace=cuda,nvtx",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                "--output",
                str(base),
                sys.executable,
                str(script),
                str(run),
                str(cache),
                str(out),
                "--target",
            ],
            check=True,
            timeout=300,
        )
        rep = base.with_suffix(".nsys-rep")
        shutil.copyfile(rep, out / rep.name)
        db = base.with_suffix(".sqlite")
        subprocess.run(
            ["nsys", "export", "--type=sqlite", "--output", str(db), str(rep)],
            check=True,
            timeout=120,
        )
        shutil.copyfile(db, out / db.name)
    return summarize(out, version)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--target", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.target:
        workload(a.run, a.cache, a.out)
    else:
        with (Path.home() / ".kernelverdict.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            profile(a.run, a.cache, a.out.resolve())
            print(a.out / "systems.json")
