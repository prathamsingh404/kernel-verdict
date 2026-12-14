"""CPU-only timing of repeated dispatcher lookups for the same missing record."""

import argparse
import json
import tempfile
from pathlib import Path

from kernelverdict.contracts import Workload
from kernelverdict.dispatch import Dispatcher
from kernelverdict.evidence import code_id
from kernelverdict.timing import HOST_CLOCK, host_ns, summary


def sample(location: Path):
    with tempfile.TemporaryDirectory(dir=location) as tmp:
        d = Dispatcher(Path(tmp))
        w = Workload("rmsnorm", 777, 1024)

        def probe():
            try:
                found = d.lookup(w, "0" * 64)
            except FileNotFoundError:
                # Older releases received this exception in Dispatcher.__call__.
                found = None
            if found is not None:
                raise RuntimeError("expected an empty cache")

        probe()
        times = []
        for _ in range(5):
            t = host_ns()
            for _ in range(100):
                probe()
            times.append((host_ns() - t) / 100_000)
        return {
            "cache": d.lookup.cache_info()._asdict(),
            "us_per_lookup": summary(times),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("supply a new destination")
    result = {
        "host_clock": HOST_CLOCK,
        "code": code_id(),
        "temp": sample(Path(tempfile.gettempdir())),
        "checkout": sample(Path.cwd()),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print({key: result[key]["us_per_lookup"]["median"] for key in ("temp", "checkout")})
