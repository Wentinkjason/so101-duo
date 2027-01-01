"""Both arms to a beat: a handful of figures, each a few joint poses on the count, blended into one motion and checked against
each other pose by pose before anything moves."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from duo.duo import Duo


@dataclass(frozen=True)
class Figure:
    """One figure: where each arm is on which count."""

    name: str
    counts: tuple[float, ...]
    left: np.ndarray
    """(k, 5) rad"""
    right: np.ndarray


def figures() -> dict[str, Figure]:
    """All there are."""
    raise NotImplementedError


def perform(duo: Duo, *, bpm: float = 116.0, beats: int = 32, order: Sequence[str] = ()) -> None:
    """order = names of figures; () = a good mix. A beat the arms can't keep is refused, not flown late."""
    raise NotImplementedError
