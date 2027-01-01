"""Blocks with a printed marker on top: ArUco, dictionary 4x4_50."""
from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from math import atan2, hypot, pi

import cv2
import numpy as np

from duo.eyes._names import named
from duo.eyes.camera import CameraMap
from duo.world import Kind, Thing, height

LARGER = 2
"""times the picture is enlarged before it is read: the smallest marker is 25 pixels wide, four pixels a cell"""
WAYS = ("gray", "sharp", "blue")
"""blue, because red print on white all but vanishes in gray under a warm lamp"""
SPOTS = 12
"""places along a side where its edge is looked for"""
SAME_PX = 8.0
"""a marker read twice within this distance is one marker"""
STAYED = 12.0
"""mm: this near to where it was, a block still stands on what it stood on"""


def markers(image: np.ndarray, search: tuple[int, int, int, int], ways: Sequence[str] = WAYS) -> list[tuple[int, np.ndarray]]:
    """Every marker in that part of the picture: (number, its four corners (4, 2) in pixels). Tried in gray, sharpened, and in
    blue alone: a small marker is read in half of the pictures one way and in all of them with the three together."""
    left, up, right, down = search
    part = image[max(0, up):down, max(0, left):right]
    gray, found = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY), []
    for way in ways:
        large = cv2.resize(part[:, :, 0] if way == "blue" else gray, None, fx=LARGER, fy=LARGER, interpolation=cv2.INTER_CUBIC)
        if way == "sharp":
            large = cv2.addWeighted(large, 2.5, cv2.GaussianBlur(large, (0, 0), 2.4), -1.5, 0)
        corners, numbers, _ = _reader().detectMarkers(large)
        for its, number in zip(corners, () if numbers is None else numbers.ravel().tolist()):
            its = (its.reshape(4, 2).astype(float) + 0.5) / LARGER - 0.5
            if all(number != n or hypot(*(its.mean(0) - other.mean(0))) > SAME_PX for n, other in found):
                found.append((number, its))
    return [(number, along_its_sides(gray, its) + (max(0, left), max(0, up))) for number, its in found]


def along_its_sides(gray: np.ndarray, corners: np.ndarray, reach: float = 3.0) -> np.ndarray:
    """(4, 2) a marker's corners once more, from where the lines along its four sides cross. A single corner of a small print is rounded
    off and can be a pixel out; a whole side can't."""
    along, off = np.linspace(0.12, 0.88, SPOTS), np.arange(-reach - 0.5, reach + 0.51, 0.25)
    a, b = corners, np.roll(corners, -1, 0)
    way = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
    out = np.column_stack([way[:, 1], -way[:, 0]])
    at = a[:, None] + along[:, None] * (b - a)[:, None]                                        # (4, SPOTS, 2)
    line = at[:, :, None] + off[:, None] * out[:, None, None]
    shades = cv2.remap(gray, line[..., 0].reshape(-1, len(off)).astype(np.float32), line[..., 1].reshape(-1, len(off)).astype(np.float32), cv2.INTER_LINEAR)
    steps = np.clip(np.diff(shades.reshape(4, SPOTS, -1).astype(float), axis=2), 0, None) ** 2        # from black to white, going outward
    edge = (steps * (off[:-1] + 0.125)).sum(2) / np.maximum(steps.sum(2), 1e-9)
    sides = []
    for k in range(4):
        slope, start, good = 0.0, float(np.median(edge[k])), steps[k].sum(1) > 0.2 * np.median(steps[k].sum(1))
        for _ in range(2):                        # twice, the second time without the spots that lie off the line
            good = good & (np.abs(edge[k] - start - slope * along) < 0.8)
            if good.sum() < 4:
                return corners
            slope, start = np.polyfit(along[good], edge[k][good], 1)
        p, q = a[k] + out[k] * start, b[k] + out[k] * (start + slope)
        sides.append(np.cross([*p, 1.0], [*q, 1.0]))
    found = np.array([np.cross(sides[k - 1], sides[k]) for k in range(4)])
    return found[:, :2] / found[:, 2:]


def find(image: np.ndarray, where: CameraMap, kinds: Sequence[Kind], search: tuple[int, int, int, int],
         known: Sequence[Thing] = ()) -> list[Thing]:
    """The blocks these markers belong to. A marker says which kind and how it is turned. Two blocks of a kind are told apart by
    where they were.

    How high a block stands is taken from `known`: one that hasn't moved still stands on what it stood on. Else it stands on the
    desk; `look` knows better when there is something under it."""
    return named(placed(markers(image, search), where, kinds, known), known)


def placed(read: Sequence[tuple[int, np.ndarray]], where: CameraMap, kinds: Sequence[Kind], known: Sequence[Thing] = ()) -> list[Thing]:
    """The same from markers that have been read already. The blocks have no names yet."""
    by_tag = {k.tag: k for k in kinds if k.tag is not None}
    found = []
    for number, corners in read:
        kind = by_tag.get(number)
        if kind is None:
            continue
        up = marked_side(kind)
        feet = [t.foot for t in known if t.kind == kind.name and t.up == up
                and hypot(*(where.to_desk(corners, t.foot + height(kind, up)).mean(0) - (t.x, t.z))) < STAYED]
        found.append(stands(corners, where, kind, feet[0] if feet else 0.0))
    return found


def stands(corners: np.ndarray, where: CameraMap, kind: Kind, foot: float) -> Thing:
    """The block under a marker with these corners (4, 2), pixels, if its underside is `foot` mm over the desk. It has no name yet."""
    up = marked_side(kind)
    square = where.to_desk(corners, foot + height(kind, up))
    x, z = square.mean(0)
    return Thing(kind.name, "", float(x), float(z), half_turn(turn(square) - kind.tag_turn), foot, up)


def marked_side(kind: Kind) -> str:
    """Which way up a block lies when its marker shows: the marker is on the one side that is square."""
    return "flat" if kind.size[0] == kind.size[1] else "end"


def turn(square: np.ndarray) -> float:
    """Which way the upper edge of a marker points, rad, from all four corners (4, 2) on the desk: right, then down."""
    right, down = square[1] + square[2] - square[0] - square[3], square[2] + square[3] - square[0] - square[1]
    return atan2(right[1] - down[0], right[0] + down[1])


def half_turn(yaw: float) -> float:
    """A box turned end for end is the same box: between -90 and 90 degrees."""
    return float((yaw + pi / 2) % pi - pi / 2)


@lru_cache(maxsize=1)
def _reader() -> cv2.aruco.ArucoDetector:
    how = cv2.aruco.DetectorParameters()
    how.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), how)
