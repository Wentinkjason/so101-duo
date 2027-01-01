"""A pen in the jaws, paper on the desk. Lines are flown with the same smooth rides as everything else; the height of the pen is
held by the desk's own touch map."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from duo.duo import Duo

Line = np.ndarray
"""(n, 2) mm on the paper, x right, y up, 0 in the paper's lower left corner"""


def read_svg(path: str) -> list[Line]:
    """The lines of a drawing made elsewhere. Curves come out as points half a millimetre apart."""
    raise NotImplementedError


def order_lines(lines: Sequence[Line]) -> list[Line]:
    """So that the pen travels least in the air; a line may be drawn from either end."""
    raise NotImplementedError


def perform(duo: Duo, lines: Sequence[Line] | str, *, size: float = 100.0) -> None:
    """Find the paper, take the pen out of its stand, draw (at most `size` mm across), put the pen back. lines = a path to an svg,
    or the lines themselves."""
    raise NotImplementedError
