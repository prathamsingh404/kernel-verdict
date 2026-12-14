"""Summarize paired medians and coverage from records, including missing jobs."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(plan, root):
    out = [
        "# GPU study",
        "",
        "All median intervals in µs. Best candidate uses wall median among finalists. Selected compares to eager using both clocks. Jobs include repeated shapes. External submissions are evaluation-only.",
        "",
        "| Job | Workload | Verified / tried | Best candidate | Eager GPU | Best GPU | Eager wall | Best wall | Selected |",
        "|---|---|---:|---|---:|---:|---:|---:|---|",
    ]
    measured = passed = attempts = promoted = pruned = 0
    shapes = []
    for row in plan:
        name = row["name"]
        path = root / name / "record.json"
        d = json.loads(path.read_text()) if path.exists() else {}
        if "winner" not in d:
            out.append(f"| {name} | incomplete | — | — | — | — | — | — | — |")
            continue
        w = d["workload"]
        desc = f"{w['op']} {w['m']}×{w['n']} {w['dtype']} {w['layout']}"
        timings = d["timings"]
        tried = [v for v in d["trials"].values() if v["status"] != "pruned"]
        good = sum(t["status"] == "verified" for t in tried)
        passed += good
        attempts += len(tried)
        pruned += len(d["trials"]) - len(tried)
        measured += int(good > 0)
        promoted += int(d["winner"] != "eager" and not d["source"])
        cand = {k: v for k, v in timings.items() if k in d["trials"]}
        best = min(cand, key=lambda k: cand[k]["wall_us"]["median"], default="—")
        values = [
            f"{timings[k][unit]['median']:.2f}" if k in timings else "—"
            for unit in ("event_us", "wall_us")
            for k in ("eager", best)
        ]
        out.append(
            f"| [{name}]({name}/record.json) | {desc} | {good}/{len(tried)} | {best} | "
            + " | ".join(values)
            + f" | {d['winner']} |"
        )
        if name.startswith("shape-") and cand:
            shapes.append({k: v["wall_us"]["median"] for k, v in cand.items()})
    out.extend(
        [
            "",
            f"At least one verified candidate in {measured}/{len(plan)} jobs. {passed}/{attempts} tested configurations passed the requested checks. {pruned} configurations pruned. The eager gate promoted a built-in candidate in {promoted} job(s). Counts include repeated trials and exclude pruned configurations from the tested denominator.",
        ]
    )
    if shapes and (common := set.intersection(*(set(s) for s in shapes))):
        fixed = min(sorted(common), key=lambda k: statistics.mean(s[k] for s in shapes))
        out.extend(
            [
                "",
                "## Shape sensitivity",
                "",
                f"Across {len(shapes)} RMSNorm rows the best fixed configuration was {fixed} at {statistics.mean(s[fixed] for s in shapes):.2f} µs mean wall time. Selecting the fastest observed candidate per row gives {statistics.mean(min(s.values()) for s in shapes):.2f} µs before routing overhead. This optimistic comparison reuses tuning data and does not establish a dispatch gain.",
            ]
        )
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan", type=Path)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    (a.root / "README.md").write_text(summarize(json.loads(a.plan.read_text()), a.root))
