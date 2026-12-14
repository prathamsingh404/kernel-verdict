"""Independent CUDA kernel tracing. Load the CUPTI 13 binding before importing Torch."""

from functools import lru_cache
from importlib.metadata import version


@lru_cache
def initialize():
    # cuda-pathfinder binds to the first loaded CUPTI. Torch cu128 ships v12,
    # so resolve the optional profiler's own v13 soname in a fresh worker first.
    try:
        from cupti import cupti

        api = cupti.get_version()
        if not hasattr(cupti, "activity_register_callbacks_v2"):
            raise RuntimeError("CUPTI subscriber API unavailable")
        return cupti, api, None
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        return None, None, str(exc)[:300]


def event(record):
    name = record.name
    if isinstance(name, bytes):
        name = name.decode(errors="replace")
    return {
        "name": name,
        "start_ns": int(record.start),
        "duration_ns": int(record.end - record.start),
        "correlation_id": int(record.correlation_id),
        "device": int(record.device_id),
        "stream": int(record.stream_id),
        "grid": [int(record.grid_x), int(record.grid_y), int(record.grid_z)],
        "block": [int(record.block_x), int(record.block_y), int(record.block_z)],
        "registers_per_thread": int(record.registers_per_thread),
        "static_shared_bytes": int(record.static_shared_memory),
        "dynamic_shared_bytes": int(record.dynamic_shared_memory),
    }


def collect(fn, xs):
    c, api, error = initialize()
    if c is None:
        raise RuntimeError(error)
    import torch

    rows, errors = [], []

    def request():
        return 8 << 20, 0

    def receive(records):
        # Copy fields while the native buffer is still valid.
        try:
            rows.extend(
                event(r) for r in records if r.kind == c.ActivityKind.CONCURRENT_KERNEL
            )
        except Exception as exc:
            errors.append(str(exc))

    params = c.SubscriberParams()
    params.struct_size = c.SUBSCRIBER_PARAMS_SIZE
    params.subscriber_name = "kernelverdict"
    torch.cuda.synchronize()
    handle = c.subscribe_v2(None, None, params.ptr)
    kind = c.ActivityKind.CONCURRENT_KERNEL
    try:
        c.activity_register_callbacks_v2(handle, request, receive)
        c.activity_enable_v2(handle, kind, 0)
        try:
            fn(*xs)
            torch.cuda.synchronize()
            c.activity_flush_all(1)
        finally:
            c.activity_disable_v2(handle, kind, 0)
        drops = c.activity_get_num_dropped_records_v2(handle, 0, 0)
    finally:
        c.unsubscribe(handle)
    if (
        errors
        or drops
        or not rows
        or any(r["duration_ns"] <= 0 or not r["start_ns"] for r in rows)
    ):
        raise RuntimeError(
            f"incomplete CUDA trace ({len(rows)} launches, {drops} drops, {errors})"
        )
    rows.sort(key=lambda e: e["start_ns"])
    start = rows[0]["start_ns"]
    for r in rows:
        r["start_ns"] -= start
    return {
        "backend": "cupti",
        "api": api,
        "binding": version("cupti-python"),
        "dropped": drops,
        "events": rows,
    }


def chrome_trace(rows):
    return {
        "traceEvents": [
            {
                "name": r["name"],
                "cat": "kernel",
                "ph": "X",
                "ts": r["start_ns"] / 1000,
                "dur": r["duration_ns"] / 1000,
                "pid": r["device"],
                "tid": r["stream"],
                "args": {
                    k: v
                    for k, v in r.items()
                    if k not in ("name", "start_ns", "duration_ns")
                },
            }
            for r in rows
        ],
        "displayTimeUnit": "ns",
    }
