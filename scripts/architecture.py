"""Separate PTX target acceptance from real-device attributes and executed SASS."""

import argparse
import ctypes
import fcntl
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

# Tiny syntax probes only. No valid input allocation or synchronization protocol.
# Never load these objects onto a GPU.
PROBES = {
    "mma_fp16": (
        "sm_80",
        """
    .reg .b32 a<4>, b<2>;
    .reg .f32 d<4>;
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {d0,d1,d2,d3}, {a0,a1,a2,a3}, {b0,b1}, {d0,d1,d2,d3};
    """,
    ),
    "tensor_map_2d": (
        "sm_90",
        """
    .reg .b32 dst, x, y, barrier;
    .reg .b64 desc;
    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes
        [dst], [desc, {x,y}], [barrier];
    """,
    ),
    "wgmma_fp16": (
        "sm_90a",
        """
    .reg .b32 frag<4>;
    .reg .f32 acc<4>;
    .reg .b64 descriptor;
    .reg .pred use_acc;
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16
        {acc0,acc1,acc2,acc3}, {frag0,frag1,frag2,frag3}, descriptor, use_acc, 1, 1, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    """,
    ),
    "tcgen05_tmem_alloc": (
        "sm_100a",
        """
    .reg .b32 slot;
    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [slot], 32;
    """,
    ),
}


def assemble(target, program):
    with tempfile.TemporaryDirectory() as tmp:
        src = (
            f".version 8.7\n.target {target}\n.address_size 64\n"
            ".visible .entry syntax_only() {\n" + program + "\nret;\n}\n"
        )
        (Path(tmp) / "syntax.ptx").write_text(src)
        p = subprocess.run(
            ["ptxas", "-O0", "-arch=" + target, "syntax.ptx", "-o", "syntax.cubin"],
            cwd=tmp,
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return {"accepted": p.returncode == 0, "diagnostic": p.stderr.strip()}


def targets():
    result = {}
    for name, (control, src) in PROBES.items():
        rows = {arch: assemble(arch, src) for arch in [control, "sm_120", "sm_120a"]}
        if not rows[control]["accepted"]:
            raise RuntimeError(f"invalid syntax control {name}: {rows[control]}")
        result[name] = rows
    return result


def disassemble(cubin):
    dump = subprocess.check_output(["nvdisasm", str(cubin)], text=True, timeout=30)
    ops = re.findall(
        r"^\s*/\*[a-fA-F0-9]+\*/\s+(?:@\S+\s+)?([A-Z][A-Z0-9_.]*)", dump, re.M
    )
    if not ops:
        raise RuntimeError("no instructions decoded")
    return {
        "sha256": hashlib.sha256(cubin.read_bytes()).hexdigest(),
        "static_opcodes": dict(sorted(Counter(ops).items())),
    }


def device():
    from kernelverdict.hardware import discover

    hw = discover()
    driver = ctypes.CDLL("libcuda.so.1")
    result = {
        k: hw[k]
        for k in (
            "name",
            "cc",
            "sm",
            "bf16",
            "regs",
            "sm_threads",
            "shared",
            "sm_shared",
            "threads",
        )
    }
    # CUdevice_attribute enum, CUDA 12.8 cuda.h
    for label, attr in [
        ("blocks_per_sm", 106),
        ("cluster_launch", 120),
        ("tensor_map_access", 127),
    ]:
        value = ctypes.c_int()
        if driver.cuDeviceGetAttribute(ctypes.byref(value), attr, 0):
            raise RuntimeError("driver attribute unavailable: " + label)
        result[label] = value.value
    return result


def inspect(run: Path):
    import torch

    from kernelverdict.backend import Candidate
    from kernelverdict.contracts import Workload
    from kernelverdict.evidence import code_id, fingerprint, load
    from kernelverdict.space import Config
    from kernelverdict.verification import verify

    data = load(run / "record.json")
    if data["code"] != code_id() or data["source"]:
        raise ValueError("requires a current built-in run")
    from kernelverdict.workloads import make

    w = Workload(**data["workload"])
    if (
        fingerprint(w, make(w, seed=data["policy"]["seed"]), data["policy"]["strict"])
        != data["key"]
    ):
        raise ValueError("runtime mismatch")
    result = {
        "key": data["key"],
        "code": data["code"],
        "workload": data["workload"],
        "images": {},
    }
    for name, t in data["trials"].items():
        if t["status"] != "verified" or t["config"]["backend"] != "triton":
            continue
        row = disassemble(run / name / "code.cubin")
        if [row["sha256"]] != t["resources"]["cubin_sha256"]:
            raise ValueError("binary changed")
        result["images"][name] = row
    if not result["images"]:
        raise ValueError("requires at least one verified Triton image")
    # Exercise native low-precision inputs on the actual GPU, including partial tiles.
    with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
        for dtype in ("fp16", "bf16"):
            work = Workload("matmul", 35, 37, dtype, "transpose", 41)
            c = Candidate(work, Config(32, 4, 2))
            errors = verify(work, c.run)
            binary = Path(tmp) / "matmul.cubin"
            binary.write_bytes(c.kernel.asm["cubin"])
            result[dtype] = {
                "m": 35,
                "n": 37,
                "k": 41,
                "layout": "transpose",
                "errors": errors,
                **disassemble(binary),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new file")
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = {
            "device": device(),
            "compile_only": targets(),
            "observed": inspect(args.run),
        }
        for tool in ("nvdisasm", "ptxas"):
            report[tool] = (
                subprocess.check_output([tool, "--version"], text=True)
                .strip()
                .splitlines()[-1]
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(args.out)
