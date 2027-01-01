"""For calibrate.camera: everything in a picture that has straight sides, or is round, and a known size. All of it as points in pixels:
what each belongs to is known, where that lies isn't."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from duo.config import Config
from duo.eyes import tags
from duo.eyes._box import sides
from duo.eyes._scene import Scene, like_a_log
from duo.eyes.camera import CameraMap
from duo.world import Solid, Thing, height

PLACES, WIDTH = 90, 2.0
"""spots along an edge of the desk where it is looked for, and pixels between the five lines at each of them that are averaged"""
CLEAR, STRONG = 6.0, 25.0
"""shades a pixel: what is weaker than the first is no edge, and what is stronger than the second counts no more than that: the cable on
the desk shows more sharply than the desk's own edge"""
PULL = 6.0
"""shades that a line has to be stronger to count as the desk's edge when it lies as far as can be from where that was expected: many desks
have two, one on each side of a dark rim, and it should be the same one every time"""
SHOWS = 0.45
"""this much of an edge of the desk has to be seen for it to count"""


@dataclass
class Seen:
    """One picture."""

    size: tuple[int, int]
    """(h, w) of it"""
    blocks: list[Thing]
    sides: np.ndarray
    """(blocks, 20, 6) from eyes._box.sides"""
    edges: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    """(n, 3): which edge of the desk, and the pixel"""
    marks: dict[int, np.ndarray] = field(default_factory=dict)
    """number -> the (4, 2) corners of each marker that is stuck to the desk"""
    tagged: dict[str, np.ndarray] = field(default_factory=dict)
    """name of a block -> the corners of the marker on it"""
    holder: Solid | None = None
    """the turning holder"""
    rim: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    """(n, 2) where its rim shows"""


def look(image: np.ndarray, config: Config, where: CameraMap, hidden: np.ndarray, reach: float) -> Seen:
    """What can be measured in this picture. `where`: the map as it is believed to be; `reach`: how many pixels off the desk's edges may be."""
    gray, size = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), image.shape[:2]
    things, _, holder = Scene(image, [], config, where, None, hidden, hidden).everything()
    # A pile may be told higher than it is, and what it says about the camera would be wrong: only what lies on the desk, or in the holder.
    blocks, tagged = [t for t in things if t.sure >= 0.5 and (t.foot == 0 or t.foot < 20 and not like_a_log(config.kinds[t.kind]))], {}
    read = tags.markers(image, (0, 0, size[1], size[0]))
    for t in blocks:
        kind = config.kinds[t.kind]
        if kind.tag is not None and t.up == tags.marked_side(kind):
            for number, corners in read:
                if number == kind.tag and np.hypot(*(where.to_desk(corners, t.foot + height(kind, t.up)).mean(0) - (t.x, t.z))) < 5:
                    tagged[t.name] = corners
    others = {k.tag for k in config.kinds.values()} | {config.desk.wheel.get("tag")}
    return Seen(size, blocks, sides(image, where, blocks, config.kinds, hidden), desk_edges(gray, where, np.array(config.desk.outline, float), hidden, reach),
                {n: c for n, c in read if n not in others}, tagged, holder,
                np.zeros((0, 2)) if holder is None else _rim(gray, where, holder, float(config.desk.wheel["high"]), hidden))


def desk_edges(gray: np.ndarray, where: CameraMap, corners: np.ndarray, hidden: np.ndarray, reach: float) -> np.ndarray:
    """(n, 3): points of the desk's edges, each with the number of its edge: 0 is the one from the first corner to the second. Each is
    looked for as one straight line, `reach` pixels to both sides of where it is believed to be."""
    found, (h, w), middle = [], gray.shape, where.to_pixel(corners.mean(0))
    across, along = np.arange(-reach - 1, reach + 1.01, 0.5), np.linspace(0.03, 0.97, PLACES)
    for k, (a, b) in enumerate(zip(where.to_pixel(corners), where.to_pixel(np.roll(corners, -1, 0)), strict=True)):
        way = (b - a) / np.hypot(*(b - a))
        out = np.array([way[1], -way[0]]) * np.sign((a - middle) @ (way[1], -way[0]))
        spots = (a + along[:, None] * (b - a))[:, None, None] + across[:, None, None] * out + np.arange(-2, 3)[:, None] * WIDTH * way
        u, v = spots[:, len(across) // 2, 2].astype(int).T
        good = ((spots > 2) & (spots < (w - 3, h - 3))).all((1, 2, 3))
        good[good] &= ~hidden[v[good], u[good]]
        if good.sum() < PLACES / 3:
            continue
        t, n = along[good], int(good.sum())
        its = spots[good].reshape(n, -1, 2).astype(np.float32)
        shades = cv2.remap(gray, its[..., 0], its[..., 1], cv2.INTER_LINEAR).reshape(n, -1, 5).mean(2)
        steep = np.abs(shades[:, 2:] - shades[:, :-2])                       # of every two places a pixel apart
        line = _straight(np.minimum(steep, STRONG), t)
        peaks = line + np.array([-2, 2])[:, None]
        for _ in range(3):                          # the edge at each spot is the steepest place near the line, and the line goes through those
            window = (np.arange(steep.shape[1]) >= peaks[0][:, None]) & (np.arange(steep.shape[1]) <= peaks[1][:, None])
            at = (steep * window).argmax(1)
            there = (steep * window).max(1) > CLEAR
            if there.sum() < SHOWS * n:
                break
            slope, start = np.polyfit(t[there], at[there], 1)
            peaks = start + slope * t + np.array([-2, 2])[:, None]
        if there.sum() < SHOWS * n:
            continue
        near = np.clip(at[there][:, None] + np.arange(-3, 4), 0, steep.shape[1] - 1)          # and between two places the middle of what is steep
        weight = steep[there][np.arange(len(near))[:, None], near] ** 2
        off = across[0] + 0.5 + 0.5 * (weight * near).sum(1) / weight.sum(1)
        found.append(np.column_stack([np.full(len(off), k), a + t[there][:, None] * (b - a) + off[:, None] * out]))
    return np.concatenate(found) if found else np.zeros((0, 3))


def _straight(steep: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(n,) where in every row the line runs that has most steep places within a pixel of it, of all lines from one end to the other."""
    n, steps = steep.shape
    near, ends, best, line = cv2.dilate(steep.astype(np.float32), np.ones((1, 5), np.uint8)), np.arange(steps), -np.inf, np.zeros(n)
    far = np.abs(ends - (steps - 1) / 2) / ((steps - 1) / 2)              # from the middle, where it was expected: 0 to 1
    for first in ends:
        path = np.rint(first + (ends[:, None] - first) * t).astype(int)
        score = near[np.arange(n), path].mean(1) - PULL * (far[first] + far) / 2
        if score.max() > best:
            best, line = score.max(), first + (int(score.argmax()) - first) * t
    return line


def _rim(gray: np.ndarray, where: CameraMap, disc: Solid, high: float, hidden: np.ndarray) -> np.ndarray:
    """(n, 2) pixels on the rim of a disc that is darker or brighter than the desk."""
    angle, off = np.radians(np.arange(0, 360, 2.5)), np.arange(-8, 8.01, 0.5)
    way, middle = np.column_stack([np.cos(angle), np.sin(angle)]), np.array([disc.x, disc.z])
    at = where.to_pixel(middle + way * disc.long / 2, high)
    out = where.to_pixel(middle + way * (disc.long / 2 + 1), high) - at
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    spots = (at[:, None] + off[:, None] * out[:, None]).astype(np.float32)
    steep = np.abs(np.diff(cv2.blur(cv2.remap(gray, spots[..., 0], spots[..., 1], cv2.INTER_LINEAR), (3, 1)), axis=1))
    k = np.clip(steep.argmax(1), 1, steep.shape[1] - 2)
    before, here, after = steep[np.arange(len(k))[:, None], k[:, None] + (-1, 0, 1)].T
    u, v = np.clip(at.astype(int), 0, np.array(gray.shape[::-1]) - 1).T
    good = (here > CLEAR) & (here >= before) & (here >= after) & ~hidden[v, u]
    fine = k + 0.5 * (before - after) / np.minimum(before - 2 * here + after, -1e-6)
    return (at + (off[0] + 0.25 + 0.5 * fine)[:, None] * out)[good]
