"""Single device copy and empty-launch proxies. Run separately from tuning."""

import fcntl
from pathlib import Path

import torch
import triton
import triton.language as tl

from kernelverdict.evidence import write
from kernelverdict.hardware import budget, discover, telemetry
from kernelverdict.timing import benchmark


@triton.jit
def store(out):
    tl.store(out, 1.0)


def calibrate():
    budget(torch.cuda.mem_get_info()[0], 512 << 20)
    x = torch.randn(16 * 1024**2, device="cuda")
    y = torch.empty_like(x)

    def copy():
        return y.copy_(x)

    def launch():
        store[(1,)](y)

    data = {"hardware": discover(), "before": telemetry()}
    data.update(benchmark({"copy": copy, "one_store": launch}, (), 15, 100))
    copy()
    torch.testing.assert_close(x, y, rtol=0, atol=0)
    launch()
    assert y[0].item() == 1
    data["after"] = telemetry()
    data["copy_GBs"] = (
        2 * x.nbytes / data["timings"]["copy"]["event_us"]["median"] / 1000
    )
    return data


if __name__ == "__main__":
    with (Path.home() / ".kernelverdict.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data = calibrate()
        print(data["copy_GBs"], data["timings"]["one_store"]["event_us"])
        write(Path("runs/calibration.json"), data)
