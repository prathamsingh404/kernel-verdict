"""Run one fresh, instrumented CUDA process per tool, and verify its scope."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from .evidence import code_id, digest

TOOLS = ("memcheck", "initcheck", "racecheck", "synccheck")
CLEAN = "========= ERROR SUMMARY: 0 errors"
RACE_CLEAN = "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"


def clean_summary(tool: str, report: str) -> bool:
    """A successful exit alone is insufficient, e.g. on an unsupported host."""
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    expected = RACE_CLEAN if tool == "racecheck" else CLEAN
    summaries = [line for line in lines if "SUMMARY:" in line]
    return (
        tool in TOOLS
        and summaries == [expected]
        and lines[-1] == expected
        and not re.search(
            r"^=+\s+(?:Error|Warning):|No kernels were launched", report, re.M | re.I
        )
    )


def instrument(tool: str, command: list[str], timeout: float) -> dict:
    if tool not in TOOLS:
        raise ValueError("unknown sanitizer tool")
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "sanitizer.log"
        cmd = [
            "compute-sanitizer",
            "--tool",
            tool,
            "--error-exitcode",
            "42",
            "--require-cuda-init",
            "yes",
            "--log-file",
            str(log),
            *command,
        ]
        try:
            p = subprocess.run(
                cmd,
                timeout=timeout,
                text=True,
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
                env={**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"},
            )
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "seconds": round(time.monotonic() - start, 3)}
        report = log.read_text(errors="replace") if log.is_file() else ""
    return {
        "status": "pass"
        if p.returncode == 0 and clean_summary(tool, report)
        else "failed",
        "returncode": p.returncode,
        "seconds": round(time.monotonic() - start, 3),
        "log": report[-4096:],
        "target": p.stdout[-1024:],
    }


def source_digest(path: Path | None) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path else None


def phases(w, tool):
    # initcheck can retain per-allocation metadata even after cudaFree. Bound
    # the peak without skipping any case or changing allocator behaviour.
    if tool == "initcheck" and w.estimate >= 768 << 20:
        return ("guarded", "normal")
    return ("both",)


def marker(scope, tool, phase):
    return "KV_VERIFIED " + digest([scope, tool, phase])


def passed(check, tool, expected_marker):
    return (
        check.get("status") == "pass"
        and check.get("returncode") == 0
        and clean_summary(tool, check.get("log", ""))
        and check.get("target", "").splitlines().count(expected_marker) == 1
    )


def diagnose(
    w,
    c,
    source: Path | None = None,
    *,
    images: list[str],
    seed: int = 42,
    headroom: int = 1024,
    limit: int = 2048,
    timeout: float = 180,
) -> dict:
    if not shutil.which("compute-sanitizer"):
        return {"status": "missing"}
    if not images:
        return {"status": "missing_device_image"}
    version = subprocess.check_output(
        ["compute-sanitizer", "--version"], text=True, timeout=10
    )
    scope = {
        "cubin_sha256": images,
        "workload": asdict(w),
        "config": asdict(c),
        "seed": seed,
        "headroom": headroom,
        "limit": limit,
        "source_sha256": source_digest(source),
        "code": code_id(),
    }
    checks = {}
    result = {
        "format": 2,
        "status": "failed",
        "scope": scope,
        "version": version.strip().splitlines()[-1],
        "checks": checks,
    }
    for tool in TOOLS:
        group = checks[tool] = {"status": "failed", "phases": {}}
        for phase in phases(w, tool):
            payload = json.dumps(
                [scope, str(source.resolve()) if source else None, tool, phase]
            )
            check = instrument(
                tool,
                [sys.executable, "-m", "kernelverdict.diagnostics", payload],
                timeout,
            )
            group["phases"][phase] = check
            if not passed(check, tool, marker(scope, tool, phase)):
                if check["status"] == "pass":
                    check["status"] = "incomplete"
                return result
        group["status"] = "pass"
    result["status"] = "pass"
    return result


def complete(result: dict, expected: dict | None = None) -> bool:
    """Do not accept partial evidence when reloading strict cache records."""
    if result.get("status") != "pass" or not result.get("scope"):
        return False
    if expected is not None and result["scope"] != expected:
        return False
    from .contracts import Workload

    checks = result.get("checks", {})
    scope = result["scope"]
    w = Workload(**scope["workload"])
    for tool in TOOLS:
        c = checks.get(tool, {})
        if "format" not in result:
            # Historical control records. New dispatch requires format 2.
            if not passed(c, tool, "KV_VERIFIED " + digest(scope)):
                return False
            continue
        parts = c.get("phases", {})
        if (
            result["format"] != 2
            or c.get("status") != "pass"
            or set(parts) != set(phases(w, tool))
            or not all(
                passed(check, tool, marker(scope, tool, phase))
                for phase, check in parts.items()
            )
        ):
            return False
    return True


if __name__ == "__main__":
    from .backend import Candidate
    from .contracts import Workload
    from .external import submission
    from .profiling import image_hashes
    from .space import Config
    from .verification import guarded, verify

    scope, path, tool, phase = json.loads(sys.argv[1])
    src = Path(path) if path else None
    if scope["code"] != code_id() or scope["source_sha256"] != source_digest(src):
        raise RuntimeError("source changed during validation")
    w, c = Workload(**scope["workload"]), Config(**scope["config"])
    candidate = submission(w, c, src) if src else Candidate(w, c)
    options = {key: scope[key] for key in ("seed", "headroom", "limit")}
    if tool not in TOOLS or phase not in phases(w, tool):
        raise ValueError("unsupported verification phase")
    for label, fn in (("guarded", guarded(candidate)), ("normal", candidate.run)):
        if phase in ("both", label):
            verify(w, fn, **options)
            if image_hashes(candidate) != scope["cubin_sha256"]:
                raise RuntimeError(f"different {label} GPU binary")
    print(marker(scope, tool, phase), flush=True)
