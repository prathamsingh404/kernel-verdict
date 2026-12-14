"""Recompute the published GPU matrices without needing a live CUDA context."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from kernelverdict.contracts import Workload
from kernelverdict.diagnostics import complete
from kernelverdict.evidence import load
from kernelverdict.timing import robust_win, summary
from kernelverdict.tuning import Policy, select
from kernelverdict.workloads import CASES


def check(root, plan):
    rows = json.loads(plan.read_text())
    counts = dict(
        jobs=0, verified=0, pruned=0, promoted=0, tools=0, targets=0, activities=0
    )
    code = None
    for row in rows:
        folder = root / row["name"]
        record = load(folder / "record.json")
        p = Policy(**row["policy"])
        code = code or record["code"]

        def require(ok, reason, name=row["name"]):
            if not ok:
                raise ValueError(f"{name} — {reason}")

        require(
            record["code"] == code and not record["missing_evidence"],
            "source drift or missing evidence",
        )
        require(
            record["workload"] == asdict(Workload(**row["workload"]))
            and record["policy"] == asdict(p),
            "plan mismatch",
        )
        require(
            not (folder / "failure.json").exists() and record["hardware"]["cuda"],
            "failed run",
        )
        require(set(record["reference"]) == set(CASES), "missing baseline cases")
        require(
            bool(record["source"]) == bool(row.get("source")), "submission mismatch"
        )
        verified = set()
        for name, t in record["trials"].items():
            if t["status"] == "pruned":
                counts["pruned"] += 1
                continue
            require(t["status"] == "verified", "rejected trial")
            verified.add(name)
            require(
                set(t["guarded"]) == set(t["normal"]) == set(CASES), "case coverage"
            )
            if p.strict:
                diag = t["diagnostics"]
                images = t["resources"]["cubin_sha256"]
                source = (
                    hashlib.sha256(Path(row["source"]).read_bytes()).hexdigest()
                    if record["source"]
                    else None
                )
                scope = dict(
                    code=code,
                    workload=record["workload"],
                    config=t["config"],
                    seed=p.seed,
                    limit=p.limit,
                    headroom=p.headroom,
                    cubin_sha256=images,
                    source_sha256=source,
                )
                require(
                    images and diag["format"] == 2 and complete(diag, scope),
                    "incomplete sanitizer evidence",
                )
                counts["tools"] += len(diag["checks"])
                counts["targets"] += sum(
                    len(g["phases"]) for g in diag["checks"].values()
                )
        require(0 < len(verified) <= p.budget, "trial budget")
        counts["verified"] += len(verified)
        counts["jobs"] += 1
        counts["promoted"] += int(not record["source"] and record["winner"] != "eager")
        timings = record["timings"]
        finalists = [k for k in timings if k in verified]
        require(
            set(timings)
            == set(finalists) | {"eager"} | ({"inductor"} if p.inductor else set()),
            "unexpected timing",
        )
        require(
            len(finalists) == 1
            if p.method == "halving"
            else set(finalists) == verified,
            "missing finalists",
        )
        require(select(timings, finalists) == record["winner"], "promotion mismatch")
        runs = [record]
        if row.get("graph"):
            g = load(folder / "graph.json")
            require(
                g["route"] == record["winner"]
                and g["key"] == record["key"]
                and g["code"] == code,
                "route mismatch",
            )
            require(
                not g["missing_evidence"]
                and g["improved"]
                == (
                    g["route"] != "eager"
                    and robust_win(g["timings"]["eager"], g["timings"]["routed"])
                ),
                "graph gate",
            )
            runs.append(g)
        for data in runs:
            require(data["host_clock"] == "CLOCK_MONOTONIC_RAW", "host clock")
            require(
                len(data["order"]) == p.repeats
                and all(sorted(r) == sorted(data["timings"]) for r in data["order"]),
                "paired order",
            )
            for item in data["timings"].values():
                for unit in ("event_us", "wall_us"):
                    samples = item[unit]["samples"]
                    require(
                        len(samples) == p.repeats and summary(samples) == item[unit],
                        "timing mismatch",
                    )
                if p.profile:
                    a = item["activity"]
                    require(
                        a["backend"] == "cupti"
                        and not a["dropped"]
                        and a["events"]
                        and all(e["duration_ns"] > 0 for e in a["events"]),
                        "incomplete device activities",
                    )
                    counts["activities"] += len(a["events"])
    return {"code": code, **counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.root, args.plan), indent=2))
