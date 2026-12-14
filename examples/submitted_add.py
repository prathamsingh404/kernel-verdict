import triton
import triton.language as tl


@triton.jit
def vector(X, Y, OUT, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    tl.store(OUT + i, tl.load(X + i, mask, 0.0) + tl.load(Y + i, mask, 0.0), mask)


def launch(out, xs, config):
    x, y = xs
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("dense only")
    return vector[(triton.cdiv(x.numel(), config.tile),)](
        x,
        y,
        out,
        x.numel(),
        config.tile,
        num_warps=config.warps,
        num_stages=config.stages,
    )
