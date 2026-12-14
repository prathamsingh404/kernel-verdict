"""Exact-match dispatch for local, trusted, immutable run records."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import torch

from .contracts import TYPES, Workload, eager
from .diagnostics import complete
from .evidence import code_id, digest, fingerprint, load, write
from .profiling import image_hashes
from .space import Config
from .timing import robust_win
from .workloads import layout_of, make


def register(data: dict, root: Path):
    if data.get("source") or data["code"] != code_id():
        return
    record = {"data": data, "sha256": digest(data)}
    write(root / (data["key"] + ".json"), record)


def strict_trial(d: dict, trial: dict) -> bool:
    policy = d["policy"]
    images = trial["resources"].get("cubin_sha256")
    if not images or d["source"] or trial["diagnostics"].get("format") != 2:
        return False
    expected = {
        "workload": d["workload"],
        "config": trial["config"],
        "code": d["code"],
        "source_sha256": None,
        "cubin_sha256": images,
        **{key: policy[key] for key in ("seed", "headroom", "limit")},
    }
    return complete(trial["diagnostics"], expected)


def infer(op, xs):
    x = xs[0]
    if (
        x.ndim != 2
        or x.device != torch.device("cuda:0")
        or torch.cuda.current_device() != 0
    ):
        return None
    if (
        torch.cuda.is_current_stream_capturing()
        or torch.cuda.current_stream() != torch.cuda.default_stream()
    ):
        return None
    dtype = next((k for k, v in TYPES.items() if x.dtype == v), None)
    m, n = x.shape
    w = Workload(
        op,
        m,
        xs[1].shape[1] if op == "matmul" else n,
        dtype,
        layout_of(x),
        n if op == "matmul" else 0,
    )
    if len(xs) != len(w.inputs):
        return None
    for a, shape in zip(xs, w.inputs, strict=True):
        if (
            type(a) is not torch.Tensor
            or a.requires_grad
            or a.is_neg()
            or a.is_conj()
            or a.shape != shape
            or a.dtype != x.dtype
            or a.device != x.device
        ):
            return None
        if op != "matmul" and a.stride() != x.stride():
            return None
    return w


class Dispatcher:
    def __init__(self, root: Path = Path("runs/cache"), strict: bool = False):
        self.root = root
        self.strict = strict
        self.last = "eager"
        self.lookup = lru_cache(maxsize=128)(self._read)

    def refresh(self):
        self.lookup.cache_clear()

    def _read(self, w, key):
        # A missing record is a cacheable eager route. lru_cache does not
        # remember exceptions, so handle misses inside the cached function.
        try:
            record = load(self.root / (key + ".json"))
        except (FileNotFoundError, ValueError):
            return None
        d = record["data"]
        if (
            record["sha256"] != digest(d)
            or d["key"] != key
            or d["code"] != code_id()
            or d["source"]
            or d["workload"] != asdict(w)
            or d["policy"]["strict"] != self.strict
            or d.get("missing_evidence")
        ):
            return None
        name = d["winner"]
        if name == "eager":
            return None
        trial = d["trials"][name]
        if trial["status"] != "verified" or (
            self.strict and not strict_trial(d, trial)
        ):
            return None
        if not robust_win(d["timings"]["eager"], d["timings"][name]):
            return None
        c = Config(**trial["config"])
        if c.name != name:
            return None
        from .backend import Candidate

        try:
            obj = Candidate(w, c)
        except (RuntimeError, OSError):
            return None
        try:
            if self.strict:
                # Specialize on fresh scratch data once, before using the caller's inputs.
                options = {k: d["policy"][k] for k in ("seed", "headroom", "limit")}
                probe = make(w, **options)
                if fingerprint(w, probe, True) != key:
                    return None
                obj.run(*probe)
                torch.cuda.synchronize()
                if image_hashes(obj) != trial["resources"]["cubin_sha256"]:
                    return None
            return obj
        except (MemoryError, torch.cuda.OutOfMemoryError):
            return None

    def __call__(self, op, *xs):
        # Autocast changes operator contracts independently of stored tensor dtype.
        self.last = "eager"
        try:
            if torch.is_autocast_enabled("cuda"):
                return eager(op, *xs)
            w = infer(op, xs)
            if w:
                key = fingerprint(w, xs, self.strict)
                obj = self.lookup(w, key)
                if obj is not None:
                    out = obj.run(*xs)
                    self.last = obj.config.name
                    return out
        except (
            ValueError,
            KeyError,
            TypeError,
            OSError,
            IndexError,
            ImportError,
            AttributeError,
        ):
            pass
        return eager(op, *xs)
