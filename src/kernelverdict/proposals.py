"""Reorder only existing choices. Never execute model output."""

import json

from .space import grid


def parse(w, text: str) -> tuple[str, ...]:
    names = json.loads(text)
    allowed = {c.name for c in grid(w)}
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n in allowed for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("invalid proposal list")
    return tuple(names)


def offer(w, hw, p):
    from .space import POINT, schedule

    choices = [
        c.name for c, skip in schedule(w, hw, "grid", p.seed, p.prune) if not skip
    ]
    if not choices:
        raise ValueError("no eligible choices for this GPU")
    mapping = (
        "one square output tile per block with K steps of 32"
        if w.op == "matmul"
        else "a tile of a row per block"
        if w.op in POINT
        else "one block per row"
    )
    context = (
        f"{hw['name']}, compute capability {hw['cc'] / 10:.1f}, {hw['sm']} SMs, "
        f"{hw['sm_threads']} threads per SM. {w.op}, {w.dtype}, {w.layout}, "
        f"M={w.m}, N={w.n}, K={w.k}, {mapping}."
    )
    return {
        "choices": choices,
        "count": min(len(choices), p.budget),
        "seed": p.seed,
        "context": context,
    }


def validate_live(w, hw, p, result, preferred):
    expected = offer(w, hw, p)
    if (
        not result
        or result["choices"] != expected["choices"]
        or len(preferred) != expected["count"]
        or len(result["calls"]) != len(preferred)
        or parse(w, json.dumps(result["order"])) != preferred
        or result["unload"] != "unload"
        or not result["idle_before"]
        or not result["idle_after"]
    ):
        raise ValueError("incomplete live proposal evidence")
    remaining = expected["choices"].copy()
    for name, call in zip(preferred, result["calls"], strict=True):
        req = call["request"]
        if (
            name not in remaining
            or req["model"] != result["model"]
            or expected["context"] not in req["prompt"]
            or req["options"]["seed"] != p.seed
            or req["format"]["properties"]["choice"]["enum"] != remaining
            or json.loads(call["response"]["response"]) != {"choice": name}
        ):
            raise ValueError("live choice outside the verified search space")
        remaining.remove(name)


if __name__ == "__main__":
    import torch

    from .cli import parser, policy_from, validate
    from .contracts import Workload
    from .hardware import budget, discover

    a = parser().parse_args()
    validate(a)
    w = Workload(a.op, a.m, a.n, a.dtype, a.layout, a.k)
    policy = policy_from(a)
    hw = discover()
    if not hw["cuda"]:
        raise RuntimeError("CUDA unavailable")
    budget(torch.cuda.mem_get_info()[0], w.estimate, policy.headroom, policy.limit)
    print(json.dumps(offer(w, hw, policy)))
