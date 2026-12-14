"""Exercise each sanitizer with a clean kernel and a matched diagnostic control."""

import fcntl
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from kernelverdict.diagnostics import instrument
from kernelverdict.evidence import write

EXPECTED = {
    "memcheck": "Invalid __global__ read",
    "initcheck": "Uninitialized __global__ memory read",
    "racecheck": "Race reported",
    "synccheck": "Barrier error detected",
}


def check():
    if not shutil.which("compute-sanitizer"):
        raise SystemExit("compute-sanitizer unavailable")
    record = {
        "version": subprocess.check_output(
            ["compute-sanitizer", "--version"], text=True
        ).splitlines()[-1],
        "tools": {},
    }
    with tempfile.TemporaryDirectory() as d:
        app = str(Path(d) / "control")
        fixture = Path(__file__).resolve().parents[1] / "tests/fixtures/diagnostics.cu"
        subprocess.run(
            ["nvcc", "-arch=native", "-lineinfo", str(fixture), "-o", app],
            check=True,
            timeout=60,
        )
        for tool, message in EXPECTED.items():
            clean = instrument(tool, [app, "clean"], 60)
            entry = record["tools"][tool] = {
                "clean": clean["status"],
                "clean_summary": clean.get("log", "").strip().splitlines()[-1:],
                "pass": False,
            }
            if (
                clean["status"] != "pass"
                or "control completed clean" not in clean["target"]
            ):
                continue
            bad = instrument(tool, [app, tool], 60)
            lines = bad.get("log", "").splitlines()
            entry.update(
                fault_returncode=bad.get("returncode"),
                expected=message,
                fault_summary=lines[-1:],
                detected=any(message in line for line in lines),
            )
            entry["pass"] = (
                entry["detected"]
                and bad.get("returncode") == 42
                and bad["status"] == "failed"
            )
    record["pass"] = all(s["pass"] for s in record["tools"].values())
    return record


if __name__ == "__main__":
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = check()
        write(Path("runs/sanitizer-controls.json"), record)
        print(json.dumps(record, indent=2))
        if not record["pass"]:
            raise SystemExit(1)
