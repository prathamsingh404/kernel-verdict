"""Require a fresh child and positive tool evidence for strict mode."""

import json
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

TOOLS = ("memcheck", "initcheck", "racecheck", "synccheck")


def diagnose(w, c, source: Path | None = None) -> dict:
    if not shutil.which("compute-sanitizer"):
        return {"status": "missing"}
    payload = json.dumps([asdict(w), asdict(c), str(source) if source else None])
    logs = {}
    for tool in TOOLS:
        cmd = [
            "compute-sanitizer",
            "--tool",
            tool,
            "--error-exitcode",
            "42",
            sys.executable,
            "-m",
            "kernelverdict.diagnostics",
            payload,
        ]
        p = subprocess.run(
            cmd,
            timeout=180,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=False,
        )
        logs[tool] = p.stdout[-4096:]
        ok = (
            "ERROR SUMMARY: 0 errors" in p.stdout
            if tool != "racecheck"
            else "RACECHECK SUMMARY: 0 hazards" in p.stdout
        )
        if p.returncode or "verified" not in p.stdout or not ok:
            return {"status": "failed", "logs": logs}
    return {"status": "pass", "logs": logs}


if __name__ == "__main__":
    from .backend import Candidate
    from .contracts import Workload
    from .external import submission
    from .space import Config
    from .verification import guarded, verify

    a, b, path = json.loads(sys.argv[1])
    w, c = Workload(**a), Config(**b)
    obj = submission(w, c, Path(path)) if path else Candidate(w, c)
    verify(w, guarded(obj))
    verify(w, obj.run)
    print("verified")
