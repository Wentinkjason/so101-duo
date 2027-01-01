"""The same blocks with a blank side up: white, no marker, but of a known size and with a shadow.

The search is not "what is this white shape?" but "which way of laying all my blocks explains this picture best?": every shape
gets a mark for every block it could be, and the marks are settled all at once (an assignment), so that two shapes never claim
the same block and a lamp's shine doesn't become one.

White is what is less yellow than the desk and not much darker than it. So this needs a desk that isn't white itself, and a block
that lies on a sheet of white paper isn't seen.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import hypot, pi

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from duo.eyes._box import Laid, lay
from duo.eyes._names import named
from duo.eyes._outlines import _desk_colour
from duo.eyes.camera import CameraMap
from duo.world import Kind, Thing, corners, height, outline

SURE, MAYBE, DOUBT = 4.4, 2.6, 3.4
"""marks: from the first on a block is sure, below the second it is not one; from the third on it is worth telling. 5.4 is the best there is"""
ONE_MORE = 4.2
"""the mark from which on something white is told of although all the blocks it could be have been found"""
LESS_YELLOW, AS_RED, AS_LIGHT = 4, 10, 0.75
"""how white differs from the desk: shades less yellow at least, shades more or less red at most, and this much of its brightness"""
LARGEST = 4.0
"""a white shape larger than so many of the largest block is a sheet of paper or a wall"""
WAS_HERE = 0.5
"""what it adds to a mark when a block of that kind lay within 10 mm of there a look ago"""
GLARE = 0.5
"""pixels by which a white block's edges lie farther apart than they should"""
BLEED = 2.2
"""pixels by which a white shape looks larger all round than it is: cameras keep colour less sharp than light"""
STARTS = 6
"""places in a shape where a block is tried"""


@dataclass(frozen=True)
class Shape:
    """Something white that is all in one piece."""

    mask: np.ndarray
    """(h, w) of half the picture's size, cut out round it"""
    left: int
    up: int
    """where that was cut out, pixels of the half-size picture"""
    area: float
    """mm^2, if it lay on the desk"""

    def box(self, more: int = 0) -> tuple[int, int, int, int]:
        """left, top, right, bottom in the whole picture, `more` pixels wider"""
        h, w = self.mask.shape
        return 2 * self.left - more, 2 * self.up - more, 2 * (self.left + w) + more, 2 * (self.up + h) + more

    @property
    def is_a_frame(self) -> bool:
        """Is it as wide as it is long, and not white in the middle? Then there may be a marker in it that nobody has read."""
        ys, xs = np.nonzero(self.mask)
        a, b = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[1]
        return 0.7 < (a + 1) / (b + 1) < 1.4 and 0.2 < len(xs) / ((a + 1) * (b + 1)) < 0.8


def find(image: np.ndarray, where: CameraMap, kinds: Sequence[Kind], search: tuple[int, int, int, int], *,
         known: Sequence[Thing] = (), hidden: np.ndarray | None = None) -> list[Thing]:
    """Everything white that is one of these blocks, lying any way a block can lie. `known` = what has been found already (by its
    marker, or a look ago); what remains unexplained comes back with sure < 0.5: something to go round."""
    by_name = {k.name: k for k in kinds}
    covered = shapes_of(known, where, by_name, image.shape[:2], 2.0)
    if hidden is not None:
        covered |= hidden
    have = Counter(t.kind for t in known)
    left = {k.name: k.count - have[k.name] if k.count is not None else 99 for k in kinds if k.tag is not None}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return named(settle(gray, where, by_name, shapes(white(image, search), where, search, covered), left), (), {t.name for t in known})


def fit(image: np.ndarray, where: CameraMap, guess: Thing, kind: Kind) -> tuple[Thing, float]:
    """Move, turn and weigh one guess until the block's drawn sides lie on the picture's edges. -> (the block, how well it
    fits: 4.4 and more is sure, under 2.6 is not it)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laid = lay(gray, where, [guess], {kind.name: kind}, reach=6.0)[0]
    return laid.thing, mark(laid)


def mark(laid: Laid) -> float:
    """How well a block explains what is seen, 0 to 5.4: how much of its rim has an edge, how clear those are, whether it has the right
    size, and the right height by where its foot shows."""
    clear, off = float(np.minimum(laid.steps / 12, 1).sum()), float(np.abs(laid.larger - GLARE).max())
    return max(0.0, 4 * laid.rim + 0.25 * clear + 0.8 * (laid.feet - 0.5) - max(0.0, off - 0.7))


def sureness(points: float) -> float:
    """A mark as `Thing.sure`: 0.5 at SURE, nothing at MAYBE."""
    return float(np.clip(0.5 * (points - MAYBE) / (SURE - MAYBE), 0.02, 0.97))


def white(image: np.ndarray, search: tuple[int, int, int, int]) -> np.ndarray:
    """(h, w) of half this part of the picture's size, uint8: 1 = white."""
    light, red, yellow, desk = _beside_the_desk(image, search)
    return ((yellow < -LESS_YELLOW) & (np.abs(red) < AS_RED) & (light > AS_LIGHT * desk)).astype(np.uint8)


def unlike_desk(image: np.ndarray, search: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (h, w) each, of half this part of the picture's size: how many times as bright as the bare desk round there every place is, and how many
    shades redder and yellower."""
    light, red, yellow, desk = _beside_the_desk(image, search)
    return tuple(cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.3) for c in (light / desk, red, yellow))


def _beside_the_desk(image: np.ndarray, search: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """-> (h, w) each: how bright, and how much redder and yellower than the desk every place is, and how bright the desk is round there."""
    left, up, right, down = search
    small = cv2.resize(image[up:down, left:right], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    light, red, yellow = (c.astype(np.int16) for c in cv2.split(cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 0.8), cv2.COLOR_BGR2LAB)))
    at_red, at_yellow = _desk_colour(light, red, yellow)
    bare = ((np.abs(red - at_red) < 5) & (np.abs(yellow - at_yellow) < 5) & (light > 40)).astype(np.float32)
    middle = float(np.median(light[bare > 0][::7])) if bare.any() else 150.0
    # How bright the desk is round every place: no lamp lights all of it alike.
    far = [cv2.boxFilter(cv2.resize(a, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), -1, (41, 41), normalize=False,
                         borderType=cv2.BORDER_CONSTANT) for a in (bare * light, bare)]
    desk = cv2.resize((far[0] + 5 * middle) / (far[1] + 5), (light.shape[1], light.shape[0]), interpolation=cv2.INTER_LINEAR)
    return light, red - at_red, yellow - at_yellow, desk


def shapes(mask: np.ndarray, where: CameraMap, search: tuple[int, int, int, int], covered: np.ndarray, least: float = 300.0) -> list[Shape]:
    """The pieces of what `white` gave that aren't under `covered` (h, w of the whole picture), at least `least` mm^2 large."""
    left, up, right, down = search
    free = cv2.resize(covered[up:down, left:right].astype(np.uint8), (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST) == 0
    count, which, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask & free, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    mm2 = (2 / where.scale()) ** 2
    return [Shape(which[v:v + h, u:u + w] == i, left // 2 + int(u), up // 2 + int(v), float(n * mm2))
            for i, (u, v, w, h, n) in enumerate(stats[:count].tolist()) if i and n * mm2 >= least]


def settle(gray: np.ndarray, where: CameraMap, kinds: Mapping[str, Kind], found: Sequence[Shape], left: Mapping[str, int],
           before: Sequence[Thing] = (), hidden: np.ndarray | None = None) -> list[Thing]:
    """Which of the blocks that are `left` (kind -> how many) lie where. Every shape is tried with every face, and all are settled at
    once. What a block doesn't explain of a shape is a shape of its own, and it goes on with that. Nameless. A shape that looks like a
    block of a kind of which none is left comes back as not sure."""
    left, out = Counter(left), []
    faces = [(k, up) for k in kinds.values() if k.name in left for up in _ways(k)]
    largest = max((outline(k, up)[0] * outline(k, up)[1] for k, up in faces), default=0.0)
    found = [s for s in found if s.area < LARGEST * largest]
    while found:
        best = _tried(gray, where, kinds, found, faces, sum(left.values()) > 1, before, hidden)
        rows = [kind for kind, n in left.items() for _ in range(min(n, len(found)))]
        gain = np.array([[best[j][kind][0] - DOUBT if kind in best[j] else -1.0 for j in range(len(found))] for kind in rows]).reshape(len(rows), len(found))
        done, rest = {int(j): rows[i] for i, j in zip(*linear_sum_assignment(-np.maximum(gain, 0)), strict=True) if gain[i, j] > 0}, []
        for j, shape in enumerate(found):
            if j not in done:
                points, t = max(best[j].values(), key=lambda f: f[0], default=(0.0, None))
                if points > ONE_MORE:
                    out.append(replace(t, sure=0.3))
                continue
            points, t = best[j][done[j]]
            rival = max((p for kind, (p, _) in best[j].items() if kind != t.kind), default=0.0)
            out.append(replace(t, sure=min(sureness(points), 1.0 if points > rival + 0.3 and not shape.is_a_frame else 0.45)))
            left[t.kind] -= 1
            rest += _rest(shape, shapes_of([t], where, kinds, gray.shape, 2.0))
        found = rest
    return out


def _tried(gray: np.ndarray, where: CameraMap, kinds: Mapping[str, Kind], found: Sequence[Shape], faces: Sequence[tuple[Kind, str]],
           several: bool, before: Sequence[Thing], hidden: np.ndarray | None) -> list[dict[str, tuple[float, Thing]]]:
    """For each shape: the best way for each kind to explain it -> {kind: (mark, where it would lie)}, those worth telling."""
    guesses = [(j, g) for j, s in enumerate(found) for g in _guesses(s, where, faces, several)]
    best: list[dict[str, tuple[float, Thing]]] = [{} for _ in found]
    for (j, _), laid in zip(guesses, lay(gray, where, [g for _, g in guesses], kinds, reach=4.0, behind=hidden), strict=True):
        t = laid.thing
        points = mark(laid) + _was_here(t, before)
        if not found[j].is_a_frame:                 # a marker that can't be read is no reason to forget the block it is on
            points -= 4 * max(0.0, 0.9 - _inside(found[j], where, kinds[t.kind], t))
        if points > max(DOUBT, best[j].get(t.kind, (0.0, t))[0]):
            best[j][t.kind] = points, t
    return best


def _rest(shape: Shape, explained: np.ndarray, least: int = 60) -> list[Shape]:
    """What is left of a shape outside of `explained`, piece by piece."""
    h, w = shape.mask.shape
    there = explained[2 * shape.up:2 * (shape.up + h):2, 2 * shape.left:2 * (shape.left + w):2]
    mask = shape.mask.copy()
    mask[:there.shape[0], :there.shape[1]] &= ~there
    count, which, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    return [Shape(which[v:v + b, u:u + a] == i, shape.left + int(u), shape.up + int(v), shape.area * n / shape.mask.sum())
            for i, (u, v, a, b, n) in enumerate(stats) if i and n >= least]


def shapes_of(things: Sequence[Thing], where: CameraMap, kinds: Mapping[str, Kind], size: tuple[int, int], pad: float = 0.0) -> np.ndarray:
    """(h, w) yes or no: where these things show, tops and sides, `pad` mm wider all round."""
    mask = np.zeros(size, np.uint8)
    for t in things:
        kind = kinds[t.kind]
        rim = [where.to_pixel(corners(kind, t, pad), y) for y in (t.foot, t.foot + height(kind, t.up))]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate(rim).astype(np.float32)).round().astype(np.int32), 1)
    return mask > 0


def _ways(kind: Kind) -> list[str]:
    """The ways it can lie that look different from above."""
    seen, out = set(), []
    for up in ("flat", "edge", "end"):
        looks = (outline(kind, up), height(kind, up), kind.round and up == "flat")
        if looks not in seen:
            seen.add(looks)
            out.append(up)
    return out


def _guesses(shape: Shape, where: CameraMap, faces: Sequence[tuple[Kind, str]], several: bool) -> list[Thing]:
    """Where in this shape each of these faces could lie. A shape that is just as large as a block's top, or as its top and the sides the
    camera sees together, is one guess. `several`: when no single block explains it, it may be two that touch, and several places and
    turns are tried."""
    ys, xs = np.nonzero(shape.mask)
    uv = np.column_stack([2 * (xs + shape.left) + 0.5, 2 * (ys + shape.up) + 0.5]).astype(np.float32)
    (u, v), (a, b), tilt = cv2.minAreaRect(uv)
    turn, out, parts = float(np.radians(tilt) + (pi / 2 if b > a else 0.0)), [], []
    disc = len(uv) * 4 / (pi * cv2.minEnclosingCircle(uv)[1] ** 2)          # 1 for a disc, 0.64 for a square
    for kind, up in faces:
        high, ratio = height(kind, up), 0.0
        if disc > 0.88 and not (kind.round and up == "flat") or disc < 0.75 and kind.round and up == "flat" and not several:
            continue
        for low in (high, 0.0):                     # its top alone, when its sides lie in the shade; or all of it
            x, z = where.to_desk(np.array((u, v)), (high + low) / 2)
            whole = Thing(kind.name, "", float(x), float(z), turn, 0.0, up)
            rim = np.concatenate([where.to_pixel(corners(kind, whole), y) for y in (low, high)]).astype(np.float32)
            (wide, long), full = sorted(cv2.minAreaRect(rim)[1]), cv2.contourArea(cv2.convexHull(rim))
            full *= pi / 4 if kind.round and up == "flat" else 1.0
            ratio = len(uv) * 4 / (full + 2 * BLEED * (wide + long + 2 * BLEED))
            if 0.7 < ratio < 1.3 and abs(max(a, b) - 2 * BLEED - long) < 0.15 * long + 2 and abs(min(a, b) - 2 * BLEED - wide) < 0.15 * wide + 2:
                out.append(whole)
        if ratio >= 1.4:
            parts.append((kind, up, high, whole))
    if several and parts and not out:
        deep = cv2.distanceTransform(np.pad(shape.mask.astype(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1] * 2
        for kind, up, high, whole in parts:
            for at in _deep(deep, shape, 0.5 * outline(kind, up)[1] * where.scale(high) - 4):
                x, z = where.to_desk(np.array(at, float), high)
                out += [replace(whole, x=float(x), z=float(z), yaw=t) for t in _turns(shape, where, kind, up, x, z)]
    return out


def _deep(deep: np.ndarray, shape: Shape, least: float) -> list[tuple[float, float]]:
    """Up to STARTS places in a shape that are at least so many pixels away from its rim, far from each other."""
    ys, xs = np.nonzero(deep >= least)
    if not len(xs):
        return []
    picked, far = [int(np.argmax(deep[ys, xs]))], np.full(len(xs), np.inf)
    while len(picked) < STARTS:
        far = np.minimum(far, np.hypot(xs - xs[picked[-1]], ys - ys[picked[-1]]))
        if far.max() < 5:
            break
        picked.append(int(far.argmax()))
    return [(2 * (xs[i] + shape.left) + 0.5, 2 * (ys[i] + shape.up) + 0.5) for i in picked]


def _turns(shape: Shape, where: CameraMap, kind: Kind, up: str, x: float, z: float) -> list[float]:
    """Up to two turns at which this face lies in the shape and the shape ends where the face does, on half of its rim at least."""
    long, wide = outline(kind, up)
    a, b = (g.ravel() for g in np.meshgrid(np.linspace(-0.42, 0.42, 7) * long, np.linspace(-0.42, 0.42, 5) * wide))
    if kind.round and up == "flat":
        turns, ways = np.zeros(1), np.arange(0, 2 * pi, pi / 8)
        inner = np.hypot(a, b) < 0.45 * long
        a, b, rim = a[inner], b[inner], np.column_stack([np.cos(ways), np.sin(ways)]) * (long / 2 + 5)
    else:
        turns, along = np.arange(0, pi / 2 if long == wide else pi, pi / 18), np.array([-0.7, -0.25, 0.25, 0.7]) / 2
        rim = np.array([(s * (long / 2 + 5), t * wide) for s in (-1, 1) for t in along] + [(t * long, s * (wide / 2 + 5)) for s in (-1, 1) for t in along])
    n = len(a)
    a, b = np.r_[a, rim[:, 0]], np.r_[b, rim[:, 1]]
    c, s = np.cos(turns)[:, None], np.sin(turns)[:, None]
    white = _white_at(shape, where.to_pixel(np.stack([x + c * a - s * b, z + s * a + c * b], -1), height(kind, up)))
    inside, beyond = white[:, :n].mean(1), white[:, n:].mean(1)
    good = np.where((inside > 0.85) & (beyond < 0.55), inside - beyond, -1.0)
    first = int(good.argmax())
    apart = np.abs((turns - turns[first] + 0.5 * pi) % (pi / 2 if long == wide else pi) - (0.5 * pi) % (pi / 2 if long == wide else pi))
    second = int(np.where(apart > 0.3, good, -1.0).argmax())
    return [float(turns[k]) for k in dict.fromkeys((first, second)) if good[k] > -1.0]


def _white_at(shape: Shape, uv: np.ndarray) -> np.ndarray:
    """(...) are these pixels (..., 2) in the shape?"""
    i, j = (uv[..., 1] / 2).astype(int) - shape.up, (uv[..., 0] / 2).astype(int) - shape.left
    there = (i >= 0) & (j >= 0) & (i < shape.mask.shape[0]) & (j < shape.mask.shape[1])
    there[there] = shape.mask[i[there], j[there]]
    return there


def _inside(shape: Shape, where: CameraMap, kind: Kind, t: Thing) -> float:
    """How much of this block's top is white, 0..1."""
    a, b, c, _ = corners(kind, t, -3.0)
    along, across = (g.reshape(-1, 1) for g in np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 7)))
    if kind.round and t.up == "flat":
        inner = np.hypot(along - 0.5, across - 0.5)[:, 0] < 0.5
        along, across = along[inner], across[inner]
    return float(_white_at(shape, where.to_pixel(b + across * (a - b) + along * (c - b), t.foot + height(kind, t.up))).mean())


def _was_here(t: Thing, before: Sequence[Thing]) -> float:
    return WAS_HERE if any(o.kind == t.kind and hypot(o.x - t.x, o.z - t.z) < 10 for o in before) else 0.0
