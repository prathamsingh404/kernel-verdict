"""Compiler resources and a lower-bound traffic model, outside benchmark loops."""

import hashlib
from pathlib import Path

import torch

from .contracts import TYPES, Workload
from .hardware import discover


def logical_bytes(w: Workload) -> int:
    return (sum(a * b for a, b in w.inputs) + w.output[0] * w.output[1]) * TYPES[
        w.dtype
    ].itemsize


def image_hashes(candidate) -> list[str]:
    if candidate.kernel is not None:
        return [hashlib.sha256(candidate.kernel.asm["cubin"]).hexdigest()]
    return list(candidate.native.images)


def resources(candidate, folder: Path) -> dict:
    k = candidate.kernel
    if k is None:
        return {
            "compiler": getattr(candidate.native, "log", None),
            "cubin_sha256": image_hashes(candidate),
        }
    folder.mkdir(parents=True, exist_ok=True)
    ptx = k.asm["ptx"]
    (folder / "code.ptx").write_text(ptx)
    (folder / "code.cubin").write_bytes(k.asm["cubin"])
    hw = discover()
    threads = candidate.config.warps * hw["warp"]
    smem = k.metadata.shared
    blocks = min(
        hw["regs"] // max(1, threads * k.n_regs),
        hw["sm_threads"] // threads,
        hw["sm_shared"] // max(1, smem),
    )
    return {
        "cubin_sha256": image_hashes(candidate),
        "registers": k.n_regs,
        "spills": k.n_spills,
        "shared": smem,
        "occupancy_upper": blocks * threads / hw["sm_threads"],
        "mma_sync": "mma.sync" in ptx,
        "vector_memory": ".v4." in ptx or ".v2." in ptx,
    }


def trace(fn, xs, path: Path):
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        fn(*xs)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(path))
    return [
        event.name
        for event in prof.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    ]


def profile_cohort(cohort, xs, timings, folder):
    """Collect one separate instrumented invocation per already timed callable."""
    from .activity import chrome_trace, collect, initialize
    from .evidence import write

    backend, _, failure = initialize()
    folder.mkdir(parents=True, exist_ok=True)
    for name, fn in cohort.items():
        dest = folder / (name + ".json")
        row = timings[name]
        try:
            if backend is not None:
                session = collect(fn, xs)
                write(dest, chrome_trace(session["events"]))
                row["activity"] = session
                row["kernels"] = [item["name"] for item in session["events"]]
            else:
                row["activity"] = {"backend": "torch", "cupti_unavailable": failure}
                row["kernels"] = trace(fn, xs, dest)
            if not row["kernels"]:
                raise RuntimeError("No CUDA activities returned")
        except Exception as exc:
            row["profile_error"] = str(exc)[:500]


def missing_evidence(timings, profile: bool, inductor: bool) -> list[str]:
    missing = []
    if inductor and "inductor" not in timings:
        missing.append("inductor")
    if profile:
        for name, row in timings.items():
            if "profile_error" in row or not row.get("kernels"):
                missing.append(f"profile/{name}")
    return missing
