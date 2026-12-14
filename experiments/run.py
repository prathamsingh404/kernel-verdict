"""Serial, local evaluation plan. Existing folders are never overwritten."""

import argparse
import fcntl
import json
import signal
from pathlib import Path


def run(plan: Path, root: Path, allow_source: bool = False):
    rows = json.loads(plan.read_text())
    if any(row.get("policy", {}).get("profile") for row in rows):
        from kernelverdict.activity import initialize

        initialize()
    from kernelverdict.contracts import Workload
    from kernelverdict.dispatch import register
    from kernelverdict.evidence import write
    from kernelverdict.integration import graph
    from kernelverdict.proposals import parse
    from kernelverdict.tuning import Policy, tune

    names = set()
    incomplete = []
    for row in rows:
        name = row["name"]
        if not name or name in (".", "..", "cache") or Path(name).name != name:
            raise ValueError("invalid job name")
        if row.get("source") and not allow_source:
            raise ValueError("inspect source first and pass --trusted-sources")
        if name in names or ("transfer" in row and row["transfer"] not in names):
            raise ValueError("duplicate name or invalid predecessor")
        names.add(name)
        Workload(**row["workload"])
        p = Policy(**row.get("policy", {}))
        if p.method == "llm":
            raise ValueError(
                "use kvbench tune --method llm in an isolated worker for live search"
            )
    root.mkdir(parents=True, exist_ok=False)
    previous = {}
    for row in rows:
        name = row["name"]
        w = Workload(**row["workload"])
        p = Policy(**row.get("policy", {}))
        source = Path(row["source"]) if "source" in row else None
        preferred = parse(w, Path(row["order"]).read_text()) if "order" in row else ()
        if "transfer" in row:
            earlier = previous[row["transfer"]]
            survivor = min(
                (k for k in earlier["timings"] if k in earlier["trials"]),
                key=lambda k: earlier["timings"][k]["wall_us"]["median"],
            )
            preferred = parse(w, json.dumps([survivor]))
        print(name, flush=True)
        signal.alarm(p.seconds)
        try:
            d = tune(w, p, root / name, source, preferred)
            previous[name] = d
            register(d, root / "cache")
            if d["missing_evidence"] or not any(
                v["status"] == "verified" for v in d["trials"].values()
            ):
                incomplete.append(name)
            print(
                d["winner"],
                {k: round(t["event_us"]["median"], 2) for k, t in d["timings"].items()},
                flush=True,
            )
            if row.get("graph"):
                g = graph(
                    w,
                    root / "cache",
                    root / name / "graph.json",
                    p.strict,
                    p.inductor,
                    p.seed + 100,
                    p.repeats,
                    30,
                    profile=p.profile,
                )
                if g["missing_evidence"]:
                    incomplete.append(name + "/graph")
                print("graph", g["route"], g["improved"], flush=True)
        except (MemoryError, RuntimeError) as exc:
            write(root / name / "failure.json", {"error": str(exc)})
            raise
        except ValueError as exc:
            write(root / name / "failure.json", {"error": str(exc)})
            incomplete.append(name)
            print(exc, flush=True)
        finally:
            signal.alarm(0)
    if incomplete:
        raise SystemExit("incomplete jobs: " + ", ".join(incomplete))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--trusted-sources", action="store_true")
    args = parser.parse_args()
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.plan, args.out, args.trusted_sources)
