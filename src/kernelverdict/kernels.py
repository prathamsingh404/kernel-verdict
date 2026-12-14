"""Specialized masked templates. All user tensor strides are in elements."""

import triton
import triton.language as tl


@triton.jit
def point(X, Y, Z, OUT, n: tl.constexpr, rs, cs, OP: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * B + tl.arange(0, B)
    idx = row * rs + col * cs
    mask = col < n
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    if OP == "silu":
        val = x * tl.sigmoid(x)
    else:
        y = tl.load(Y + idx, mask, 0.0).to(tl.float32)
        if OP == "add":
            val = x + y
        elif OP == "swiglu":
            val = x * tl.sigmoid(x) * y
        else:
            z = tl.load(Z + idx, mask, 0.0).to(tl.float32)
            if OP == "rope":
                first = col < n // 2
                other = tl.where(first, col + n // 2, col - n // 2)
                twin = tl.load(X + row * rs + other * cs, mask, 0.0).to(tl.float32)
                val = x * y + tl.where(first, -twin, twin) * z
            else:
                val = x * y + z
    tl.store(OUT + row * n + col, val, mask)


@triton.jit
def reduce_row(X, Y, OUT, n: tl.constexpr, rs, cs, OP: tl.constexpr, B: tl.constexpr):
    r = tl.program_id(0)
    i = tl.arange(0, B)
    idx = r * rs + i * cs
    mask = i < n
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    if OP == "sum":
        tl.store(OUT + r, tl.sum(x, 0))
    else:
        if OP == "softmax":
            a = tl.where(mask, x, -float("inf"))
            ex = tl.exp(a - tl.max(a, 0))
            val = ex / tl.sum(ex, 0)
        else:
            if OP == "residual_rms":
                x += tl.load(Y + idx, mask, 0.0).to(tl.float32)
            if OP == "layernorm":
                x = tl.where(mask, x - tl.sum(x, 0) / n, 0.0)
            val = x * tl.rsqrt(tl.sum(x * x, 0) / n + 1.0e-5)
        tl.store(OUT + r * n + i, val, mask)


@triton.jit
def matmul(X, Y, OUT, M, N, K, xm, xk, yk, yn, B: tl.constexpr):
    m = tl.program_id(0) * B + tl.arange(0, B)
    n = tl.program_id(1) * B + tl.arange(0, B)
    k = tl.arange(0, 32)
    acc = tl.zeros((B, B), tl.float32)
    for t in range(tl.cdiv(K, 32)):
        p = k + t * 32
        a = tl.load(
            X + m[:, None] * xm + p[None, :] * xk,
            (m[:, None] < M) & (p[None, :] < K),
            0.0,
        )
        b = tl.load(
            Y + p[:, None] * yk + n[None, :] * yn,
            (p[:, None] < K) & (n[None, :] < N),
            0.0,
        )
        acc = tl.dot(a, b, acc, input_precision="ieee")
    tl.store(
        OUT + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N)
    )
