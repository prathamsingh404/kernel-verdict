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
