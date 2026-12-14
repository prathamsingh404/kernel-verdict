"""Compile a masked Triton vector add and verify every element."""

import torch
import triton
import triton.language as tl


@triton.jit
def add(x, y, z, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = i < n
    tl.store(z + i, tl.load(x + i, valid, 0.0) + tl.load(y + i, valid, 0.0), valid)


if __name__ == "__main__":
    x = torch.arange(257, device="cuda", dtype=torch.float32)
    y = x.flip(0)
    z = torch.full_like(x, torch.nan)
    k = add[(3,)](x, y, z, x.numel(), 128)
    torch.cuda.synchronize()
    torch.testing.assert_close(z, x + y, atol=0, rtol=0)
    print(
        torch.__version__,
        triton.__version__,
        torch.cuda.get_device_properties(0),
        k.n_regs,
        (z - x - y).abs().max().item(),
    )
