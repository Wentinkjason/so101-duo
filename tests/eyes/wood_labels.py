"""The labelled pictures of bare logs in tests/data/wood, and how an answer is marked against them.

Half of the pictures ("tune") may be used to set numbers, the other half ("held") only to see how good the eyes are. No job the
arms did is in both halves, but the three towers on the right stood there all day and are.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from math import cos, degrees, hypot, radians, sin
from pathlib import Path

import cv2
import numpy as np

from duo.eyes.camera import CameraMap
from duo.world import Kind, Thing, height

DATA = Path(__file__).parents[1] / "data" / "wood"
LOG = Kind("log", (75.0, 25.0, 15.0))
LAMPS = ((-0.36, 1.6), (2.3, 0.6))
"""where shadows fall on that desk, mm of x and z for a mm of height, as docs/duo.example.toml has it"""
SAME_PX, SAME_DEG = 11.0, 15.0
"""an answer this near to a label, in the picture, means that log"""


@dataclass(frozen=True)
class Label:
    """One log somebody looked at."""

    thing: Thing
    u: float
    v: float
    """the middle of its top, pixels"""
    turn: float
    """of its length in the picture, rad"""
    full: bool
    """nothing lies on it and nothing hides any of it"""
    shows: float
    """0..1, by eye"""
    foot_sure: bool
    """False for the two far towers: nobody knows for certain how many layers they have"""
    extra: bool
    """leans, stands on its end or runs out of the picture: right when found, no mistake when not"""


@dataclass(frozen=True)
class Picture:
    file: str
    half: str
    where: CameraMap
    labels: tuple[Label, ...]

    @cached_property
    def image(self) -> np.ndarray:
        return cv2.imread(str(DATA / self.file))


@dataclass
class Marks:
    """How good the answers to some pictures were."""

    pictures: int = 0
    full: int = 0
    """logs that are fully visible"""
    found: int = 0
    wrong_face: int = 0
    partly: int = 0
    """logs that show by 40 % or more, but not fully"""
    partly_found: int = 0
    invented: list[tuple[str, str]] = field(default_factory=list)
    """(picture, name)"""
    missed: list[tuple[str, str]] = field(default_factory=list)
    off: list[float] = field(default_factory=list)
    """mm, as told"""
    off_flat: list[float] = field(default_factory=list)
    """mm, had its height been right"""
    turned: list[float] = field(default_factory=list)
    """degrees"""
    feet: list[tuple[float, float, bool]] = field(default_factory=list)
    """(told, true, is the label sure)"""

    def add(self, picture: Picture, things: Sequence[Thing], *, extra: Sequence[Thing] = ()) -> None:
        """`extra`: answers the eyes themselves are not sure of. They may find a log, but don't count as invented."""
        told = [*things, *extra]
        places = [in_picture(picture.where, t) for t in told]
        pairs = match(places, picture.labels)
        self.pictures += 1
        for j, label in enumerate(picture.labels):
            i = pairs.get(j)
            if not label.full:
                if label.shows >= 0.4 and not label.extra:
                    self.partly, self.partly_found = self.partly + 1, self.partly_found + (i is not None)
                continue
            self.full += 1
            if i is None:
                self.missed.append((picture.file, label.thing.name))
                continue
            self.found += 1
            thing, true = told[i], label.thing
            self.wrong_face += thing.up != true.up
            self.off.append(hypot(thing.x - true.x, thing.z - true.z))
            x, z = picture.where.to_desk(np.array(places[i][:2]), true.foot + height(LOG, true.up))
            self.off_flat.append(hypot(x - true.x, z - true.z))
            self.turned.append(degrees(apart(places[i][2], label.turn)))
            self.feet.append((thing.foot, true.foot, label.foot_sure))
        self.invented += [(picture.file, t.name) for i, t in enumerate(things) if i not in pairs.values()]

    def __str__(self) -> str:
        feet = np.array([abs(a - b) for a, b, sure in self.feet if sure])
        def spread(values: list[float]) -> str:
            return " / ".join(f"{q:.1f}" for q in np.percentile(values, [50, 95])) if values else "-"
        return (f"{self.pictures} pictures: found {self.found} of {self.full} fully visible logs ({100 * self.found / max(1, self.full):.1f} %), "
                f"{self.wrong_face} with the wrong side up; {self.partly_found} of {self.partly} partly hidden ones; invented "
                f"{len(self.invented)} ({len(self.invented) / max(1, self.pictures):.2f} a picture). Off by (half are under / 95 % are under) "
                f"{spread(self.off)} mm as told, {spread(self.off_flat)} mm had the height been right, {spread(self.turned)} degrees. "
                f"Foot within 8 mm: {100 * np.mean(feet < 8) if len(feet) else 0:.0f} % of {len(feet)}")


def pictures(half: str) -> list[Picture]:
    """"tune" or "held"."""
    out = []
    for f in json.loads((DATA / "labels.json").read_text(encoding="utf-8"))["frames"]:
        if f["half"] == half:
            where = CameraMap.hanging_straight(*f["map"])
            out.append(Picture(f["file"], half, where, tuple(_label(where, b) for b in f["logs"])))
    return out


def _label(where: CameraMap, b: dict) -> Label:
    thing = Thing("log", b["id"], b["x"], b["z"], radians(b["yaw"]), b["foot"], b["up"])
    return Label(thing, *in_picture(where, thing)[:3], bool(b["full"]) and b["up"] != "end", b["vis"], b.get("foot_sure", True),
                 b["up"] == "end" or bool(b.get("lean")) or bool(b.get("cut")))


def in_picture(where: CameraMap, thing: Thing) -> tuple[float, float, float, str]:
    """Where the middle of its top shows, which way its length points there, and which side is up."""
    way, top = np.array([cos(thing.yaw), sin(thing.yaw)]) * 30, thing.foot + height(LOG, thing.up)
    a, b = where.to_pixel(np.array([[thing.x, thing.z] - way, [thing.x, thing.z] + way]), top)
    return float(a[0] + b[0]) / 2, float(a[1] + b[1]) / 2, float(np.arctan2(b[1] - a[1], b[0] - a[0])), thing.up


def apart(a: float, b: float) -> float:
    """Between two turns of something that looks the same turned end for end, rad."""
    d = (a - b) % np.pi
    return min(d, np.pi - d)


def match(places: Sequence[tuple[float, float, float, str]], labels: Sequence[Label]) -> dict[int, int]:
    """-> {label: answer}, the nearest pairs first."""
    near = []
    for i, (u, v, turn, up) in enumerate(places):
        for j, label in enumerate(labels):
            off, deg = hypot(u - label.u, v - label.v), degrees(apart(turn, label.turn))
            if off < SAME_PX and deg < SAME_DEG:
                near.append((off + 0.3 * deg + 4 * (up != label.thing.up), i, j))
    out: dict[int, int] = {}
    for _, i, j in sorted(near):
        if j not in out and i not in out.values():
            out[j] = i
    return out
