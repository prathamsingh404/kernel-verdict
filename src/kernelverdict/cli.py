"""kvbench local experiment driver. One bounded worker per invocation."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(prog="kvbench")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    for action in ("tune", "graph"):
        q = sub.add_parser(action)
        q.add_argument("op")
        for key, default in (
            ("m", 128),
            ("n", 1024),
            ("k", 0),
            ("repeats", 11),
            ("batch", 30),
            ("seed", 142 if action == "graph" else 42),
            ("seconds", 300),
        ):
            q.add_argument("--" + key, type=int, default=default)
        q.add_argument("--dtype", default="fp32")
        q.add_argument("--layout", default="dense")
        q.add_argument("--out", type=Path)
        q.add_argument("--cache", type=Path, default=Path("runs/cache"))
        q.add_argument("--strict", action="store_true")
        q.add_argument("--inductor", action="store_true")
        q.add_argument("--profile", action="store_true")
        if action == "tune":
            for key, default in (("budget", 4), ("headroom", 1024), ("limit", 2048)):
                q.add_argument("--" + key, type=int, default=default)
            q.add_argument(
                "--method",
                choices=["grid", "random", "analytical", "halving", "llm"],
                default="grid",
            )
            q.add_argument("--no-prune", action="store_true")
            q.add_argument("--trusted-source", type=Path)
            q.add_argument(
                "--model", help="Exact installed Ollama model tag for --method llm"
            )
            q.add_argument(
                "--ollama-host",
                choices=["local", "windows"],
                help="Use windows to reach Windows loopback from WSL",
            )
            q.add_argument(
                "--order", type=Path, help="JSON list of configuration names"
            )
    return p


def validate(a):
    if not 1 <= a.seconds <= 3600:
        raise ValueError("seconds must be 1..3600")
    if a.command != "tune":
        return
    if a.method == "llm":
        if not a.model or a.order or a.trusted_source:
            raise ValueError(
                "llm requires --model and built-in choices, without --order"
            )
    elif a.model or a.ollama_host:
        raise ValueError("model options require --method llm")


def policy_from(a):
    from .tuning import Policy

    return Policy(
        budget=a.budget,
        seconds=a.seconds,
        seed=a.seed,
        method=a.method,
        repeats=a.repeats,
        batch=a.batch,
        prune=not a.no_prune,
        strict=a.strict,
        inductor=a.inductor,
        profile=a.profile,
        headroom=a.headroom,
        limit=a.limit,
    )


def live(a):
    # Keep Torch and its CUDA context out of the inference process.
    from .ollama_client import propose

    start = time.monotonic()
    offer = json.loads(
        subprocess.check_output(
            [sys.executable, "-m", "kernelverdict.proposals", *sys.argv[1:]],
            text=True,
            timeout=min(90, a.seconds),
        )
    )
    result = propose(a.ollama_host or "local", model=a.model, **offer)
    result["with_preflight_s"] = time.monotonic() - start
    print("live order", *result["order"], "model unloaded", flush=True)
    return result


def execute(a):
    validate(a)
    start = time.monotonic()
    folder = a.out or Path("runs") / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    if folder.exists():
        raise FileExistsError(folder)
    proposal = live(a) if a.command == "tune" and a.method == "llm" else None
    if a.profile:
        from .activity import initialize

        initialize()
    from .contracts import Workload
    from .dispatch import register
    from .evidence import write
    from .integration import graph
    from .tuning import tune

    w = Workload(a.op, a.m, a.n, a.dtype, a.layout, a.k)
    if a.command == "graph":
        folder.mkdir(parents=True, exist_ok=False)
        data = graph(
            w,
            a.cache,
            folder / "graph.json",
            a.strict,
            a.inductor,
            a.seed,
            a.repeats,
            a.batch,
            profile=a.profile,
        )
        print("route", data["route"], "graph improvement", data["improved"])
    else:
        preferred = tuple(proposal["order"]) if proposal else ()
        if a.order:
            from .proposals import parse

            preferred = parse(w, a.order.read_text())
        policy = policy_from(a)
        data = tune(w, policy, folder, a.trusted_source, preferred, proposal=proposal)
        data["worker_s"] = time.monotonic() - start
        write(folder / "record.json", data)
        register(data, a.cache)
        print("winner", data["winner"])
        for name, v in data["trials"].items():
            print(name, v["status"], v.get("reason", "")[:160])
    if a.profile:
        for key, row in data["timings"].items():
            print(
                "profile",
                key,
                row.get("profile_error", f"{len(row.get('kernels', []))} GPU kernels"),
            )
    print("artifacts", folder)
    for name, v in data["timings"].items():
        print(
            f"{name:24} GPU {v['event_us']['median']:.3f} us   wall {v['wall_us']['median']:.3f} us"
        )
    if a.command == "tune" and not any(
        t["status"] == "verified" for t in data["trials"].values()
    ):
        raise SystemExit(2)
    if data["missing_evidence"]:
        print("incomplete", *data["missing_evidence"], file=sys.stderr)
        raise SystemExit(3)


def main():
    a = parser().parse_args()
    if a.command == "doctor":
        from .hardware import discover, telemetry

        print(json.dumps({"runtime": discover(), "telemetry": telemetry()}, indent=2))
        return
    try:
        validate(a)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    import fcntl

    lock = Path.home() / ".kernelverdict.lock"
    with lock.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another experiment is active") from None
        env = dict(os.environ)
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
        proc = subprocess.Popen(
            [sys.executable, "-m", "kernelverdict.worker", *sys.argv[1:]],
            start_new_session=True,
            env=env,
        )
        try:
            raise SystemExit(proc.wait(timeout=a.seconds))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise SystemExit("worker interrupted or over budget") from None


if __name__ == "__main__":
    main()
