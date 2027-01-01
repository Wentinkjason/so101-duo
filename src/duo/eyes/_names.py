"""Who is who: a thing keeps its name from look to look, also when somebody has moved it."""
from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import replace
from math import hypot, inf

import numpy as np
from scipy.optimize import linear_sum_assignment

from duo.world import Thing


def partners(found: Sequence[Thing], known: Sequence[Thing], within: float = inf) -> dict[int, int]:
    """-> {place in `found`: place in `known`}: which of them are most likely the same. Of one kind, no more than `within` mm apart,
    and settled for all at once, so that two never claim the same one."""
    pairs = {}
    for kind in dict.fromkeys(t.kind for t in found):
        mine, its = [i for i, t in enumerate(found) if t.kind == kind], [j for j, t in enumerate(known) if t.kind == kind]
        far = np.array([[hypot(found[i].x - known[j].x, found[i].z - known[j].z, found[i].foot - known[j].foot) for j in its] for i in mine])
        if far.size:
            # By the root of the distance: one that stayed where it was is worth more than two that moved a little.
            for a, b in zip(*linear_sum_assignment(np.sqrt(far)), strict=True):
                if far[a, b] <= within:
                    pairs[mine[a]] = its[b]
    return pairs


def named(found: Sequence[Thing], known: Sequence[Thing], taken: Collection[str] = ()) -> list[Thing]:
    """The same things, each with the name of its partner among the known ones. Whoever has none gets the next number that is neither
    known nor `taken`, from the left to the right: "cube 1", "log 7"."""
    pairs, used = partners(found, known), {*taken, *(t.name for t in known)}
    out = list(found)
    for i in sorted(range(len(found)), key=lambda i: found[i].x):
        if i in pairs:
            out[i] = replace(found[i], name=known[pairs[i]].name)
            continue
        n = 1
        while f"{found[i].kind} {n}" in used:
            n += 1
        out[i] = replace(found[i], name=f"{found[i].kind} {n}")
        used.add(out[i].name)
    return out
