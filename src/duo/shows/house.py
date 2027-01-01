"""A log cabin: two walls on edge, two across on top of them, a roof of two, a ridge, and a small block for a chimney."""
from __future__ import annotations

import math

from duo.config import Config
from duo.shows.tower import site
from duo.world import Desk, Place, height

WALL = 27.0
"""mm from the middle to a wall's middle: a log laid across two of them has 10 mm over at each end"""
ROOF = 23.0
"""mm from the middle to each half of the roof: 21 mm between the two, enough for the finger that lets go of the second one"""


def drawing(desk: Desk, config: Config, *, chimney: bool = True) -> list[Place]:
    """Seven logs (and the small block, if there is one), on the nearest spot with room for it. The front wall comes before the
    back one and the far half of the roof before the near one: the thumb needs 26 mm beside what it lets go of."""
    log, away = config.kinds["log"], math.pi / 2
    wall, board = height(log, "edge"), height(log, "flat")
    top = 2 * wall + 2 * board
    parts = [Place(-WALL, 0.0, away, 0.0, "edge", "log", "left wall"),
             Place(WALL, 0.0, away, 0.0, "edge", "log", "right wall"),
             Place(0.0, WALL, 0.0, wall, "edge", "log", "front wall", ("left wall", "right wall")),
             Place(0.0, -WALL, 0.0, wall, "edge", "log", "back wall", ("left wall", "right wall")),
             Place(-ROOF, 0.0, away, 2 * wall, "flat", "log", "left roof", ("front wall", "back wall")),
             Place(ROOF, 0.0, away, 2 * wall, "flat", "log", "right roof", ("front wall", "back wall")),
             Place(0.0, 0.0, 0.0, 2 * wall + board, "flat", "log", "ridge", ("left roof", "right roof"))]
    small = [t for t in desk.things if t.kind == "small" and t.sure >= 0.5]
    if chimney and small:
        parts.append(Place(20.0, 0.0, 0.0, top, small[0].up, "small", "chimney", ("ridge",)))
    return site(desk, config, parts)
