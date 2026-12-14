"""Save live model choices as a reusable order. This never runs model-generated code."""

import argparse
import json
from pathlib import Path

from kernelverdict.ollama_client import propose

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("context")
    p.add_argument("names", nargs="+")
    p.add_argument("--ollama-host", choices=("local", "windows"), default="local")
    p.add_argument("--count", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    log = a.out.with_suffix(".log.json")
    if a.out.exists() or log.exists():
        p.error("refusing to overwrite an earlier request")
    result = propose(
        a.ollama_host,
        model=a.model,
        choices=a.names,
        context=a.context,
        count=a.count if a.count is not None else len(a.names),
        seed=a.seed,
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(result, indent=2) + "\n")
    a.out.write_text(json.dumps(result["order"]) + "\n")
