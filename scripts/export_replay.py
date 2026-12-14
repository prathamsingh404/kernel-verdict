"""Export a verified, local FP32 residual RMSNorm launch for native Nsight replay."""

import argparse
import hashlib
import re
from pathlib import Path
from uuid import UUID

import torch

from kernelverdict.backend import Candidate
from kernelverdict.contracts import Workload
from kernelverdict.dispatch import strict_trial
from kernelverdict.evidence import code_id, fingerprint, load, write
from kernelverdict.space import Config
from kernelverdict.verification import compare, oracle
from kernelverdict.workloads import make


def export(run: Path, folder: Path, candidate: str | None = None):
    record = load(run / "record.json")
    w = Workload(**record["workload"])
    if (w.op, w.layout, w.dtype) != ("residual_rms", "dense", "fp32") or w.n <= 1:
        raise ValueError("replay supports only dense FP32 residual_rms with N>1")
    if record["source"] or record["code"] != code_id():
        raise ValueError("fresh built-in evidence required")
    name = candidate or record["winner"]
    if name not in record["trials"]:
        raise ValueError("choose a verified candidate explicitly")
    trial = record["trials"][name]
    config = Config(**trial["config"])
    if (
        trial["status"] != "verified"
        or config.name != name
        or config.backend != "triton"
    ):
        raise ValueError("requires verified built-in Triton")
    policy = record["policy"]
    if (
        not policy["profile"]
        or record.get("missing_evidence")
        or (policy["strict"] and not strict_trial(record, trial))
    ):
        raise ValueError("incomplete launch evidence")
    xs = make(
        w, seed=policy["seed"], headroom=policy["headroom"], limit=policy["limit"]
    )
    if fingerprint(w, xs, policy["strict"]) != record["key"]:
        raise ValueError("run belongs to another environment")
    fn = Candidate(w, config)
    actual = fn.run(*xs)
    errors = compare(w, actual, oracle(w.op, *xs))
    binary = fn.kernel.asm["cubin"]
    if binary != (run / name / "code.cubin").read_bytes() or trial["resources"].get(
        "cubin_sha256"
    ) != [hashlib.sha256(binary).hexdigest()]:
        raise ValueError("compiled binary changed")
    ptx = fn.kernel.asm["ptx"]
    entry = re.search(r"\.entry\s+reduce_row\(([^)]*)\)", ptx)
    if not entry or re.findall(r"\.param\s+\.(\w+)", entry[1]) != [
        "u64",
        "u64",
        "u64",
        "u32",
        "u64",
        "u64",
    ]:
        raise ValueError("unsupported Triton parameter ABI")
    metadata = fn.kernel.metadata
    if any(
        getattr(metadata, k, 0) for k in ("global_scratch_size", "profile_scratch_size")
    ):
        raise ValueError("scratch arguments unsupported")
    activity = record["timings"][name]["activity"]
    if activity["backend"] != "cupti" or activity["dropped"]:
        raise ValueError("requires complete CUPTI activities")
    events = activity["events"]
    if (
        len(events) != 1
        or events[0]["name"] != "reduce_row"
        or events[0]["grid"] != [w.m, 1, 1]
        or events[0]["block"] != [config.warps * 32, 1, 1]
    ):
        raise ValueError("CUPTI launch mismatch")
    if events[0]["dynamic_shared_bytes"] != metadata.shared:
        raise ValueError("shared memory mismatch")
    folder.mkdir(parents=True, exist_ok=False)
    files = {
        "code.cubin": binary,
        "x.bin": xs[0].cpu().numpy().tobytes(),
        "y.bin": xs[1].cpu().numpy().tobytes(),
    }
    for key, value in files.items():
        (folder / key).write_bytes(value)
    gpu = UUID(str(torch.cuda.get_device_properties(0).uuid))
    manifest = {
        "device": record["hardware"]["name"],
        "cc": f"{record['hardware']['cc'] / 10:.1f}",
        "candidate": name,
        "key": record["key"],
        "code": record["code"],
        "m": w.m,
        "n": w.n,
        "threads": config.warps * 32,
        "shared": metadata.shared,
        "error": errors,
        "gpu": hashlib.sha256(gpu.bytes).hexdigest(),
        "files": {k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        "output_sha256": hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest(),
    }
    write(folder / "launch.json", manifest)
    print(hashlib.sha256((folder / "launch.json").read_bytes()).hexdigest())


if __name__ == "__main__":
    import fcntl

    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--candidate")
    args = p.parse_args()
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        export(args.run, args.out, args.candidate)
