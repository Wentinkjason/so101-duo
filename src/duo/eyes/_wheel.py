"""The turning holder: where it stands and how its pockets point, from the marker in its middle and the blocks that sit in it."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import cos, hypot, pi, sin
from typing import Any

import numpy as np

from duo.eyes.camera import CameraMap
from duo.eyes.tags import stands, turn
from duo.world import Kind, Solid

NAME = "wheel"
"""what it is called among the fixed things"""
SEATED = 9.0
"""mm: a block no farther than this from the circle of the pockets sits in one"""


def wheel(read: Sequence[tuple[int, np.ndarray]], where: CameraMap, kinds: Sequence[Kind], numbers: Mapping[str, Any]) -> Solid | None:
    """`read`: markers with their corners; `numbers`: [desk.wheel] of duo.toml. None = its marker doesn't show.

    Its yaw is where the first pocket points, counted from +x. All pockets look alike, so that is a number between 0 and one pocket.
    It is as high as its pockets' walls: whoever wants to reach in between them needs to know more than this.

    The blocks count for more than the marker. They sit 67 mm out and say how it is turned to half a degree; the marker is a loose
    coin, and lies a millimetre or two off the middle."""
    corners = next((c for number, c in read if number == numbers.get("tag")), None)
    if corners is None:
        return None
    floor, out, pocket = float(numbers["high"]), float(numbers["pocket_at"]), 2 * pi / int(numbers["pockets"])
    square = where.to_desk(corners, floor)
    (x, z), turned = square.mean(0), turn(square) % pocket
    by_tag = {k.tag: k for k in kinds if k.tag is not None}
    sitting = np.array([(t.x, t.z) for number, c in read if number in by_tag for t in [stands(c, where, by_tag[number], floor)]
                        if abs(hypot(t.x - x, t.z - z) - out) < SEATED])
    if len(sitting) >= 2:
        for _ in range(4):                        # which pocket each is in, then the circle that fits them best
            away = np.arctan2(sitting[:, 1] - z, sitting[:, 0] - x)
            turned = float(np.angle(np.exp(1j * away * 2 * pi / pocket).sum())) * pocket / (2 * pi)
            at = turned + pocket * np.round((away - turned) / pocket)
            x, z = (sitting - out * np.column_stack([np.cos(at), np.sin(at)])).mean(0)
    wide = 2 * float(numbers["radius"])
    return Solid(NAME, float(x), float(z), turned % pocket, wide, wide, 0.0, float(numbers["pocket_wall"]), True, holds=True)


def sits_in(holder: Solid, x: float, z: float) -> bool:
    """Is this spot over the holder?"""
    return hypot(x - holder.x, z - holder.z) < holder.long / 2


def pockets(holder: Solid, numbers: Mapping[str, Any]) -> np.ndarray:
    """(n, 2) the middles of its pockets, x and z, in the order of their yaw."""
    n, out = int(numbers["pockets"]), float(numbers["pocket_at"])
    return np.array([(holder.x + out * cos(a), holder.z + out * sin(a)) for a in (holder.yaw + 2 * pi * k / n for k in range(n))])
