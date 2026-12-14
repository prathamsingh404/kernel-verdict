"""Content identifiers bind local evidence to code, scope and toolchain."""

import hashlib
import json
import os
import tempfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .hardware import discover


def digest(obj) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


@lru_cache
def code_id() -> str:
    here = Path(__file__).parent
    return digest(
        {f.name: f.read_text() for f in here.iterdir() if f.suffix in (".py", ".cu")}
    )


def fingerprint(w, xs, strict):
    return scope_key(
        w,
        tuple((t.stride(), t.storage_offset(), t.data_ptr() % 16) for t in xs),
        strict,
    )


@lru_cache(maxsize=256)
def scope_key(w, signature, strict):
    return digest(
        [
            code_id(),
            discover(),
            asdict(w),
            strict,
            signature,
        ]
    )


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")
    os.replace(f.name, path)


def load(path: Path) -> dict:
    return json.loads(path.read_text())
