import pytest
import torch

from kernelverdict.contracts import OPS, Workload
from kernelverdict.space import grid
from kernelverdict.verification import guarded, verify

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA"),
]


@pytest.mark.parametrize("op", [o for o in OPS if o != "matmul"])
def test_template(op):
    from kernelverdict.backend import Candidate

    w = Workload(op, 13, 130 if op == "rope" else 129, layout="stride")
    c = Candidate(w, grid(w)[0])
    report = verify(w, guarded(c))
    print(op, c.kernel.n_regs, max(v["abs"] for v in report.values()))
    assert len(report) == 7


@pytest.mark.parametrize("dtype", ["fp32", "fp16", "bf16"])
def test_gemm(dtype):
    from kernelverdict.backend import Candidate

    if dtype == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip()
    w = Workload("matmul", 35, 37, dtype, "transpose", 41)
    c = Candidate(w, grid(w)[0])
    report = verify(w, guarded(c))
    print(
        dtype,
        c.kernel.n_regs,
        c.kernel.metadata.shared,
        max(v["abs"] for v in report.values()),
        [s.strip()[:70] for s in c.kernel.asm["ptx"].splitlines() if "mma.sync" in s][
            :1
        ],
    )


def test_nvcc():
    import shutil

    from kernelverdict.backend import Candidate

    if not shutil.which("nvcc"):
        pytest.skip("nvcc")
    w = Workload("add", 31, 257, layout="offset")
    c = Candidate(w, grid(w)[-1])
    with torch.cuda.stream(torch.cuda.Stream()):
        print(verify(w, guarded(c)), c.native.log)


def test_streams():
    from kernelverdict.backend import Candidate
    from kernelverdict.workloads import make

    w = Workload("add", 37, 511)
    pair = [make(w, seed=i) for i in range(2)]
    candidate = Candidate(w, grid(w)[0])
    streams = [torch.cuda.Stream() for _ in pair]
    torch.cuda.synchronize()
    outputs = []
    for stream, args in zip(streams, pair, strict=True):
        with torch.cuda.stream(stream):
            outputs.append(candidate.run(*args))
    torch.cuda.synchronize()
    for out, args in zip(outputs, pair, strict=True):
        torch.testing.assert_close(out, args[0] + args[1])
