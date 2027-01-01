"""Two rides at once: which may go when.

Lay one ride along one side of a table and the other along the other side; a cell is bad when the arms would be too near with one
here and the other there (room.Arms.too_near). If no cell is bad, both may fly whenever they like. If some are, the one who goes
second is given gates: "not past your row 40 before the other has passed its row 75". The loop keeps the gates while it flies, so
it doesn't matter whether either of them is held up.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from duo.motion import Gate
from duo.pacing import DT


def gates(bad: np.ndarray, step: int, other: str | Sequence[tuple[str, int]], *, slip: float = 0.05) -> tuple[Gate, ...] | None:
    """bad[i, j] = at row i*step of the first ride and row j*step of the second they are too near. -> gates for the second ride,
    as few as do the job, each with `slip` seconds to spare. () = free to go. None = not even one after the other.

    `other` is the name of the first ride; or, for a whole job, of each of its rides in turn with its number of rows.

    The first gate holds the second ride back for just so long that, when nobody is held up, it finds all the others open and
    never has to stand still on its way."""
    must = _must_be_past(bad)
    if must is None:
        return None
    more = np.flatnonzero(np.diff(np.r_[0, must]) > 0)         # the places where it has to wait for more than it had to before
    if not len(more):
        return ()
    stand, past = np.maximum(more - 1, 0) * step, must[more] * step
    late = max(0, int((past - stand).max()) + round(slip / DT))
    found = [(0, late)] if late else []
    for row, after in zip(stand.tolist(), past.tolist()):
        if found and after <= found[-1][0] + late:             # by then the other one is past that anyway: one gate does for both
            found[-1] = found[-1][0], max(found[-1][1], after)
        else:
            found.append((row, after))
    return tuple(_gate(row, after, other) for row, after in found)


def who_first(bad: np.ndarray, step: int, seconds: tuple[float, float]) -> int:
    """Which of the two should go first so that both are done soonest: 0 or 1."""
    def both_done(bad: np.ndarray, first: float, second: float) -> float:
        must = _must_be_past(bad)
        if must is None:
            return np.inf
        late = max(0, (must - np.maximum(np.arange(len(must)) - 1, 0)).max()) if must[-1] else 0
        return max(first, late * step * DT + second)

    return 0 if both_done(bad, *seconds) <= both_done(bad.T, *seconds[::-1]) else 1


def _must_be_past(bad: np.ndarray) -> np.ndarray | None:
    """For each place on the second ride, which place the first one must have come past before the second may be there. None = there is
    a place that is never free: the first one comes to rest in the way."""
    last = (bad * np.arange(1, len(bad) + 1)[:, None]).max(0)
    return None if last.max() == len(bad) else np.maximum.accumulate(last)


def _gate(row: int, past: int, other: str | Sequence[tuple[str, int]]) -> Gate:
    """The gate that holds a ride on `row` until the other one is past that one of its rows, whichever of its rides that is in."""
    if isinstance(other, str):
        return Gate(row, other, past)
    for name, rows in other:
        if past < rows - 1:
            return Gate(row, name, past)
        past -= rows
    return Gate(row, other[-1][0])
