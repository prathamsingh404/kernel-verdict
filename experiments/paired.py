"""Reproduce the equal-candidate, strict live-versus-grid comparison in fresh workers."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

METHODS = ("llm", "grid")


def run(root, model, host, batch):
    root.mkdir(parents=True, exist_ok=False)
    # Counterbalance the order between the original and long-batch series.
    for method in METHODS if batch == 60 else reversed(METHODS):
        folder = root / method
        common = [
            "residual_rms",
            "--m",
            "2048",
            "--n",
            "2048",
            "--batch",
            str(batch),
            "--repeats",
            "31",
            "--profile",
            "--inductor",
            "--strict",
            "--cache",
            str(folder / "cache"),
        ]
        cmd = [sys.executable, "-m", "kernelverdict.cli"]
        live = ["--model", model, "--ollama-host", host] if method == "llm" else []
        subprocess.run(
            cmd
            + [
                "tune",
                *common,
                "--budget",
                "2",
                "--seed",
                "42",
                "--seconds",
                "1200",
                "--method",
                method,
                *live,
                "--out",
                str(folder / "operator"),
            ],
            check=True,
        )
        subprocess.run(
            cmd
            + [
                "graph",
                *common,
                "--seed",
                "142",
                "--seconds",
                "900",
                "--out",
                str(folder / "graph"),
            ],
            check=True,
        )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit(root, batch=60):
    from kernelverdict.contracts import Workload
    from kernelverdict.dispatch import strict_trial
    from kernelverdict.evidence import load
    from kernelverdict.proposals import validate_live
    from kernelverdict.timing import robust_win, summary
    from kernelverdict.tuning import Policy, select
    from kernelverdict.workloads import CASES

    paired = {}
    previous = None
    for method in METHODS:
        folder = root / method
        op = load(folder / "operator" / "record.json")
        graph = load(folder / "graph" / "graph.json")
        policy = Policy(**op["policy"])
        w = Workload(**op["workload"])
        require(w == Workload("residual_rms", 2048, 2048), "wrong operator scope")
        require(
            policy
            == Policy(
                method=method,
                budget=2,
                seconds=1200,
                seed=42,
                batch=batch,
                repeats=31,
                strict=True,
                profile=True,
                inductor=True,
            ),
            "unequal policy",
        )
        require(
            graph["seed"] == 142
            and graph["strict"]
            and graph["projection_width"] == 128,
            "graph scope changed",
        )
        for k in ("code", "hardware", "key", "workload", "host_clock"):
            require(
                op[k] == graph[k] and (previous is None or op[k] == previous[k]),
                "mismatch: " + k,
            )
        previous = op
        names = list(op["trials"])
        require(len(names) == policy.budget, "incomplete candidate count")
        if method == "llm":
            prop = op["proposal"]
            validate_live(w, op["hardware"], policy, prop, tuple(names))
            require(
                op["preferred"] == names
                and op["worker_s"] > prop["with_preflight_s"] >= prop["elapsed_s"] > 0,
                "missing live timing evidence",
            )
            require(
                all(c["size_vram"] > 0 for c in prop["calls"]), "no GPU model residency"
            )
        else:
            from kernelverdict.space import grid

            require(
                "proposal" not in op
                and not op["preferred"]
                and names == [c.name for c in grid(w)][:2],
                "wrong fixed order",
            )
        for run, keys in (
            (op, ["eager", "inductor", *names]),
            (graph, ["eager", "inductor", "routed"]),
        ):
            require(
                not run["missing_evidence"] and set(keys) == set(run["timings"]),
                "incomplete evidence",
            )
            require(
                run["batch"] == policy.batch and len(run["order"]) == policy.repeats,
                "unmatched budget",
            )
            for row in run["order"]:
                require(sorted(row) == sorted(keys), "incomplete paired round")
            for t in run["timings"].values():
                activity = t["activity"]
                require(
                    "profile_error" not in t
                    and activity["backend"] == "cupti"
                    and not activity["dropped"]
                    and activity["events"]
                    and all(e["duration_ns"] > 0 for e in activity["events"]),
                    "missing GPU activity",
                )
                for clock in ("event_us", "wall_us"):
                    samples = t[clock]["samples"]
                    require(
                        len(samples) == policy.repeats and t[clock] == summary(samples),
                        "corrupt samples",
                    )
        for trial in op["trials"].values():
            require(
                trial["status"] == "verified" and strict_trial(op, trial),
                "incomplete sanitizer evidence",
            )
            require(
                set(trial["guarded"]) == set(trial["normal"]) == set(CASES),
                "incomplete numerical checks",
            )
        require(
            op["winner"] == select(op["timings"], names) == graph["route"],
            "selection did not transfer",
        )
        metric = {}
        for group, run, target in [
            ("operator", op, op["winner"]),
            ("graph", graph, "routed"),
        ]:
            rows = run["timings"]
            wins = {
                base: robust_win(rows[base], rows[target])
                for base in ("eager", "inductor")
            }
            if group == "graph":
                require(
                    wins == graph["comparisons"]
                    and graph["improved"]
                    == (graph["route"] != "eager" and wins["eager"]),
                    "wrong graph verdict",
                )
            elif target != "eager":
                require(wins == op["comparisons"][target], "wrong operator verdict")
            metric[group] = {
                "target": target,
                "robust_win": wins,
                "median_us": {
                    name: {
                        clock: row[clock]["median"] for clock in ("event_us", "wall_us")
                    }
                    for name, row in rows.items()
                },
            }
        best = min(names, key=lambda k: op["timings"][k]["wall_us"]["median"])
        paired[method] = {
            "batch": batch,
            "route": graph["route"],
            "trials": names,
            "best_candidate": best,
            "operator_worker_s": op["worker_s"],
            "proposal_s": op.get("proposal", {}).get("elapsed_s", 0),
            "graph_improved": graph["improved"],
            **metric,
        }
    return paired


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--batch", type=int, choices=[60, 300], default=60)
    parser.add_argument("--ollama-host", choices=("windows", "local"), default="local")
    parser.add_argument("--check-only", action="store_true")
    a = parser.parse_args()
    if not a.check_only:
        if not a.model:
            parser.error("provide the exact tag of an installed local model")
        run(a.out, a.model, a.ollama_host, a.batch)
    print(json.dumps(audit(a.out, a.batch), indent=2))
