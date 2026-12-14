"""Bounded serial search. Only verified functions enter paired rounds."""

import shutil
import time
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch

from .backend import Candidate
from .contracts import Workload, eager
from .diagnostics import diagnose
from .evidence import code_id, fingerprint, write
from .external import submission
from .hardware import discover, telemetry
from .profiling import logical_bytes, missing_evidence, profile_cohort, resources
from .space import schedule
from .timing import benchmark, robust_win
from .verification import guarded, verify
from .workloads import make


@dataclass(frozen=True)
class Policy:
    budget: int = 4
    seconds: int = 300
    seed: int = 42
    method: str = "grid"
    repeats: int = 11
    batch: int = 30
    prune: bool = True
    strict: bool = False
    inductor: bool = False
    profile: bool = False
    headroom: int = 1024
    limit: int = 2048

    def __post_init__(self):
        if self.method not in ("grid", "random", "analytical", "halving", "llm"):
            raise ValueError("unknown search method")
        if (
            not 1 <= self.budget <= 32
            or self.limit < 1
            or self.headroom < 1
            or not 1 <= self.seconds <= 3600
            or not 3 <= self.repeats <= 201
            or not 1 <= self.batch <= 1000
        ):
            raise ValueError("invalid experiment budget")


def select(timings: dict, keys: list[str]) -> str:
    wins = [k for k in keys if robust_win(timings["eager"], timings[k])]
    return min(wins, key=lambda k: timings[k]["wall_us"]["median"], default="eager")


@torch.no_grad()
def tune(
    w: Workload,
    p: Policy,
    folder: Path,
    source: Path | None = None,
    preferred: tuple = (),
    *,
    proposal: dict | None = None,
) -> dict:
    start = time.monotonic()
    hw = discover()
    if not hw["cuda"]:
        raise RuntimeError("CUDA unavailable")
    if torch.cuda.current_device() != 0:
        raise ValueError("select a single GPU as cuda:0")
    if p.method == "llm":
        from .proposals import validate_live

        if source:
            raise ValueError("live ranking requires built-in kernels")
        validate_live(w, hw, p, proposal, preferred)
    elif proposal is not None:
        raise ValueError("unexpected live evidence")
    mem = {"headroom": p.headroom, "limit": p.limit}
    xs = make(w, seed=p.seed, **mem)
    folder.mkdir(parents=True, exist_ok=False)
    if source:
        dest = folder / ("source" + source.suffix)
        shutil.copyfile(source, dest)
        source = dest
    trials = {}
    data = {
        "workload": asdict(w),
        "policy": asdict(p),
        "hardware": hw,
        "before": telemetry(),
        "source": source.name if source else None,
        "code": code_id(),
        "key": fingerprint(w, xs, p.strict),
        "trials": trials,
        "preferred": list(preferred),
    }
    if proposal is not None:
        data["proposal"] = proposal
        write(folder / "proposal.json", proposal)
    fns = {"eager": partial(eager, w.op)}
    data["reference"] = verify(w, fns["eager"], p.seed, **mem)
    if p.inductor:
        try:
            compiled = torch.compile(fns["eager"], fullgraph=True)
            data["inductor"] = verify(w, compiled, p.seed, **mem)
            fns["inductor"] = compiled
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except Exception as exc:
            data["inductor_error"] = str(exc)[:1000]
    choices = schedule(
        w, hw, "grid" if p.method == "llm" else p.method, p.seed, p.prune
    )
    if p.method == "llm":
        choices = [(c, reason) for c, reason in choices if c.name in preferred]
    if source:
        choices = [
            (c, r)
            for c, r in choices
            if (source.suffix == ".cu") == (c.backend == "cuda")
        ]
    choices.sort(
        key=lambda item: (
            preferred.index(item[0].name)
            if item[0].name in preferred
            else len(preferred)
        )
    )
    if not choices:
        raise ValueError("no compatible configurations")
    tested = 0
    eligible = []
    for c, reason in choices:
        if tested >= p.budget or time.monotonic() - start > p.seconds:
            break
        entry = trials[c.name] = {"config": asdict(c)}
        if reason:
            entry.update(status="pruned", reason=reason)
            continue
        tested += 1
        gate = "compile"
        then = time.monotonic()
        try:
            obj = submission(w, c, source) if source else Candidate(w, c)
            obj.run(*xs)
            torch.cuda.synchronize()
            entry["first_ms"] = 1000 * (time.monotonic() - then)
            entry["resources"] = resources(obj, folder / c.name)
            gate = "verification"
            entry["guarded"] = verify(w, guarded(obj), p.seed, **mem)
            entry["normal"] = verify(w, obj.run, p.seed, **mem)
            gate = "sanitizer"
            entry["diagnostics"] = (
                diagnose(
                    w,
                    c,
                    source,
                    images=entry["resources"]["cubin_sha256"],
                    seed=p.seed,
                    **mem,
                )
                if p.strict
                else {"status": "not_requested"}
            )
            if p.strict and entry["diagnostics"]["status"] != "pass":
                raise ValueError("sanitizer unavailable or failed")
            entry["status"] = "verified"
            fns[c.name] = obj.run
            eligible.append(c.name)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except Exception as exc:
            entry.update(status="rejected", gate=gate, reason=str(exc)[-1800:])
            torch.cuda.synchronize()
        finally:
            write(folder / "record.json", data)
    if p.method == "halving":
        rounds = []
        while len(eligible) > 1:
            subset = {k: fns[k] for k in eligible}
            screen = benchmark(
                subset, xs, min(p.repeats, 3 + 2 * len(rounds)), p.batch, p.seed
            )
            rounds.append(screen)
            eligible.sort(key=lambda k: screen["timings"][k]["wall_us"]["median"])
            eligible = eligible[: (len(eligible) + 1) // 2]
        data["screening"] = rounds
    cohort = {
        k: v for k, v in fns.items() if k in ("eager", "inductor") or k in eligible
    }
    data.update(benchmark(cohort, xs, p.repeats, p.batch, p.seed))
    timings = data["timings"]
    for t in timings.values():
        t["logical_GBs"] = logical_bytes(w) / t["event_us"]["median"] / 1000
    winner = select(timings, eligible)
    data.update(winner=winner, after=telemetry(), elapsed_s=time.monotonic() - start)
    if p.profile:
        profile_cohort(cohort, xs, timings, folder)
    data["missing_evidence"] = missing_evidence(timings, p.profile, p.inductor)
    data["comparisons"] = {
        k: {
            base: robust_win(timings[base], timings[k])
            for base in ("eager", "inductor")
            if base in timings
        }
        for k in eligible
    }
    if data["missing_evidence"]:
        data["winner"] = "eager"
    data["with_profile_s"] = time.monotonic() - start
    write(folder / "record.json", data)
    return data
