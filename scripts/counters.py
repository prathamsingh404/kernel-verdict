"""Native Nsight driver for a local, pinned residual_rms replay. Stdlib only.

Use a Windows administrator terminal for the profiler if access is restricted.
The tool never changes profiling permissions, clock settings or power limits.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

METRICS = {
    "gpu__time_duration.sum": "ns",
    "dram__bytes_op_read.sum": "byte",
    "dram__bytes_op_write.sum": "byte",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "%",
}


def parse(text: str, launch: dict) -> dict:
    if "==ERROR==" in text:
        raise ValueError("Nsight reported an error")
    lines = [line for line in text.splitlines() if line.startswith('"')]
    rows = list(csv.DictReader(lines))
    if len(rows) != 2:
        raise ValueError("expected units and a single profiled launch")
    units, row = rows
    if (
        row["Kernel Name"] != "reduce_row"
        or row["device__attribute_display_name"]
        != launch.get("device", row["device__attribute_display_name"])
        or row["CC"] != launch.get("cc", row["CC"])
        or row["Block Size"] != f"({launch['threads']}, 1, 1)"
        or row["Grid Size"] != f"({launch['m']}, 1, 1)"
    ):
        raise ValueError("kernel or geometry mismatch")
    counts = {}
    for name, unit in METRICS.items():
        if units[name] != unit:
            raise ValueError(f"unexpected unit for {name}")
        # ncu emits regional thousands groupings even with CSV and base units.
        raw = row[name]
        if unit == "%" and "," in raw:
            raise ValueError("use a decimal-point locale")
        if unit != "%" and not re.fullmatch(
            r"(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,2}(?:,[0-9]{2})*,[0-9]{3})",
            raw,
        ):
            raise ValueError("malformed integer counter")
        value = raw.replace(",", "")
        val = float(value) if unit == "%" else int(value)
        if not math.isfinite(val) or val < 0:
            raise ValueError("invalid counter")
        counts[name] = {"value": val, "unit": unit}
    if (
        not 0
        < counts["sm__warps_active.avg.pct_of_peak_sustained_active"]["value"]
        <= 100
        or counts["gpu__time_duration.sum"]["value"] == 0
    ):
        raise ValueError("implausible profile")
    return {
        "metrics": counts,
        "kernel": row["Kernel Name"],
        "device": row["device__attribute_display_name"],
        "cc": row["CC"],
        "grid": row["Grid Size"],
        "block": row["Block Size"],
    }


def summarize(root: Path, pin: str, version: str):
    raw = (root / "launch.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("wrong launch digest")
    launch = json.loads(raw)
    replay = json.loads((root / "replay.json").read_text())
    if not (
        replay["physical_gpu_match"]
        and replay["matched_launches"] == 2
        and replay["output_sha256"] == launch["output_sha256"]
        and replay["binary_sha256"] == launch["files"]["code.cubin"]
        and replay["candidate"] == launch["candidate"]
    ):
        raise ValueError("incomplete native replay")
    report = parse((root / "counters.csv").read_text(encoding="utf-8-sig"), launch)
    report.update(
        replay,
        source=launch["code"],
        key=launch["key"],
        ncu=version,
        input_sha256=[launch["files"][k] for k in ("x.bin", "y.bin")],
        logical_bytes=12 * launch["m"] * launch["n"],
        clock_control="none",
        cache_control="none",
    )
    (root / "counters.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("digest")
    p.add_argument("--ncu", default=shutil.which("ncu"))
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    if not args.ncu:
        p.error("provide --ncu with the full path to NVIDIA Nsight Compute CLI")
    folder = args.root.resolve()
    version = (
        subprocess.check_output([args.ncu, "--version"], text=True, timeout=15)
        .strip()
        .splitlines()[-1]
    )
    if not args.summarize_only:
        csv_file = folder / "counters.csv"
        if csv_file.exists():
            p.error("select a fresh export folder")
        cmd = [
            args.ncu,
            "--config-file",
            "off",
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--kernel-name",
            "reduce_row",
            "--launch-skip",
            "1",
            "--launch-count",
            "1",
            "--metrics",
            ",".join(METRICS),
            "--csv",
            "--page",
            "raw",
            "--print-units",
            "base",
            "--log-file",
            str(csv_file),
            sys.executable,
            "-I",
            "-S",
            str(Path(__file__).with_name("replay.py")),
            str(folder),
            args.digest,
        ]
        subprocess.run(cmd, check=True, timeout=180)
    print(json.dumps(summarize(folder, args.digest, version), indent=2))
