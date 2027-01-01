"""Eyes for wood, step four: how high does each log lie? The hard part, with one camera straight above.

Five things say something about it, none of them everything:

    who lies on whom     where two outlines cross, the one whose edge goes through unbroken is on top. A log lies on the highest
                         of those under it. Right to the millimetre, but only for what can be seen: not when a log is buried
    its shadow           a log 15 mm higher throws a shadow 25 mm longer. Where the desk is dark and where it is bright again tells to
                         a few mm how high the top is: if the lamps are in duo.toml, and as far as there is bare desk to fall on
    how long it looks    nearer to the lens looks larger: 1 px for 15 mm. One log alone is good to about 10 mm
    the wall under it    away from the spot under the lens the camera also sees what a log stands on: ends and sides, one layer
                         under the other, down to the desk. Bare desk is smooth, a wall isn't. How far down it stays rough is how
                         high the log lies
    what was known       a look ago

Logs that touch are settled as one heap: first who lies on whom, then how high the whole heap stands. What is under it and can't be seen
is flat logs and logs on edge, so that may be 15, 25, 30, 40, 45 mm and so on. When more than one height is possible the higher one is
told: who believes a tower is lower than it is runs into it, and who believes it is higher goes round it.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import cos, sin

import cv2
import numpy as np
from numba import njit

from duo.eyes._outlines import LONG, POINTS, THICK, WIDE, Lens, Picture, between, corners, covers, place, pool, shared
from duo.eyes._wood_choose import Guesses, through

LEVELS = np.array(sorted({15.0 * flat + 25.0 * edge for flat in range(9) for edge in range(5) if 15 * flat + 25 * edge <= 120}))
"""mm: what a heap may stand on without anybody seeing it: logs that lie flat or on edge, in any number"""
RAISED, WITH_EDGE = (0.02, 0.12, 0.35, 0.6), 0.35
"""how likely that is before looking: for a log with nothing round it, for one that touches none, for some side by side, and when one is seen
to lie on another: who builds two layers builds more. Twice as high is half as likely, and what takes a log on edge is less likely than
flat ones alone"""
CROWD, CROWDED, LINES = (0.3, 0.6), 0.9, 60
"""where more than this much of what lies round a heap is full of lines although no log was found there, it is part of something larger: then
it is this likely that something is under it, too. A line: brightness that changes by so much from one pixel of the half-size picture to
the next but one, each way added up"""
HIGHER = (0.7, 0.7, 0.8, 0.95)
"""how sure it has to be that a log lies no higher than it is told to, in the same four cases. The last goes for everything that is a tower,
too: nobody reaches in there, and too high does no harm"""
SELDOM = 0.05
"""how seldom a log may lie lower than the least that is told"""
STAYS = 0.1
"""a heap that hasn't moved is as high as it was if that is still this likely"""
TOWER, BLUR = 40.0, (1.0, 0.03)
"""mm: a heap whose top is this far up is a tower. And by how much all of this may be wrong together, mm and as a share of the height: a
lamp doesn't hang exactly where duo.toml has it"""
EVEN = 0.12
"""of two logs that cross, the edges of both look as unbroken as each other's: 0 is the same, 1 as different as can be"""
TOUCH = 12.0
"""px^2: two logs that share less than this, seen from straight above, don't touch"""
BAND, BANDS = 7.5, 22
"""a wall is looked at in this many bands of so many mm"""
NEAR = 110.0
"""px: nearer than this to the spot under the lens no wall shows"""
ROUGH, WALL, WALL_MOST = 1.1, 0.35, 6.0
"""shades a pixel: bare desk is smoother than this, a wall rougher; what the wall counts, and the most it can say against a height"""
LONGER, CLEAR_LONG, FAINT_LONG, CLEAR_WIDE, FAINT_WIDE = 3.4, 10.0, 23.0, 16.0, 60.0
"""mm: how much too high a log seems from its size; and how exact its height is from how long it looks, and how wide, when its ends and
sides are clear (10 shades a pixel) and when they are faint (3)"""
ASIDE, LONG_ASIDE, WIDE_ASIDE, LONG_MOST, WIDE_MOST = 250.0, 1.65, 2.7, 8.0, 4.0
"""px: farther than this from the spot under the lens sizes are less exact by these factors; and the most they can say against a height"""
SIDE_FACE = 0.73
"""so much of a side face that shows is taken for the top: then it looks wider than it is"""
SHADE, SHADE_MOST, FADES = 2.2, 7.5, 170.0
"""what 15 mm of shadow say for or against a height, and the most all of it can; and mm: a shadow longer than this has no edge any more"""
SHOWS = 0.25
"""a lamp's shadows count in full from here on: 1 = there is shade beside the logs wherever it should be, 0 = there is none, because the lamp
is off, or dimmed, or another light is stronger"""
CELL, DARK, CELLS = 4, (0.935, 0.045), 25
"""px: shadows are looked at in squares so large; a square has so much of the brightness round there, give or take, where light and shade
meet; and this many squares are as good as more"""


@dataclass(frozen=True)
class Height:
    """How high one log lies. Other logs are given as places in the list."""

    foot: float
    """mm"""
    sure: float
    """0..1: how likely it is that it lies there, give or take half a log's thickness"""
    likely: float
    """mm: where it lies most likely. `foot` is told on the high side"""
    least: float
    """mm: it lies lower than this once in twenty times"""
    on: tuple[int, ...]
    """what it lies on; the buried ones count on after the others"""
    over: tuple[int, ...]
    """what hides part of it"""
    shadow: bool
    """did its shadow, or that of the heap it is in, say anything?"""


@dataclass(frozen=True)
class Buried:
    """A log that was known, and is still there, but others lie on it and hide most of it."""

    box: np.ndarray
    """(3,) its outline in the working picture"""
    foot: float
    edge: bool


def heights(picture: Picture, guesses: Guesses, taken: Sequence[int], known: Sequence[float | None] = (),
            buried: Sequence[Buried] = (), lamps: Sequence[np.ndarray] = ()) -> list[Height]:
    """`known`: for each of them the foot it had a look ago, or None. `lamps`: where each lamp throws a shadow, (2,) pixels of the working
    picture for every mm of height."""
    g, lens, n = guesses, guesses.lens, len(taken)
    if not n:
        return []
    at = np.asarray(taken)
    boxes, faces, long, wide = g.boxes[at], g.faces[at], g.long[at], g.wide[at]
    high = np.where(faces == THICK, WIDE, THICK)
    known = [*known, *[None] * (n - len(known))]
    under, beside, even = _crossings(boxes, long, wide, g.pieces[at], g.at[at], known)
    foot, on = _stack(boxes, faces, high, under, lens, buried, known)
    for upper, lower in even:                       # when nobody can tell which of the two is on top, the lower pile is the likelier one
        turned = [[k for k in below if (i, k) != (upper, lower)] + ([upper] if i == lower else []) for i, below in enumerate(under)]
        its = _stack(boxes, faces, high, turned, lens, buried, known)
        if its[0].sum() < foot.sum() - 6:
            under, (foot, on) = turned, its
    known = [foot[i] if any(k >= n for k in on[i]) else known[i] for i in range(n)]
    heaps, tops = _heaps(boxes, faces, foot, on, beside, lens.scale), foot + high
    wall, deep = np.zeros((n, BANDS + 1)), np.zeros(n)
    crowd = pool.submit(_crowd, picture, boxes, long, wide)
    walls = pool.submit(_walls, picture.gray, picture.wood, picture.paper, boxes, long, wide, g.tops[at], lens.below, lens.height, wall, deep)
    says, spread = _by_size(picture, g, at)
    shade = _by_shadow(picture, lens, boxes, faces, long, wide, tops, heaps, lamps)
    walls.result()

    def speaks(i: int, levels: np.ndarray) -> np.ndarray:
        """How well each of these heights goes with what is seen of this log: 0 or less, log odds."""
        top, out = tops[i] + levels, np.zeros(len(levels))
        for k, most in ((0, LONG_MOST), (1, WIDE_MOST)):
            out -= np.minimum(0.5 * ((says[i, k] - LONGER - top) / spread[i, k]) ** 2, most)
        if deep[i] > 0:
            out += np.maximum(WALL * (np.interp((top + 2.5 / deep[i]) / BAND, np.arange(BANDS + 1), wall[i]) - wall[i].max()), -WALL_MOST)
        return out

    out: list[Height | None] = [None] * n
    for heap, dark, said in zip(heaps, *shade, strict=True):
        before = [k - foot[i] for i in heap if (k := known[i]) is not None]
        levels = np.array(sorted({*LEVELS, *(max(0.0, k) for k in before)}))
        seen = sum(speaks(i, levels) for i in heap) + np.interp(levels, LEVELS, dark)
        like = 3 if foot[heap].max() > 0 else 2 if len(heap) > 1 else 1 if any(heap[0] in pair for pair in beside) else 0
        raised = max(RAISED[like], CROWDED * float(np.interp(crowd.result()[heap].max(), CROWD, (0, 1))))
        base, sure, likely, least = _told(levels, seen, before, float(tops[heap].max()), raised, HIGHER[3 if raised > RAISED[3] else like])
        for i in heap:
            out[i] = Height(float(foot[i]) + base, sure, float(foot[i]) + likely, float(foot[i]) + least, tuple(on[i]), tuple(k for k in range(n) if i in under[k]), bool(said))
    return out


def _told(levels: np.ndarray, seen: np.ndarray, before: Sequence[float], top: float, raised: float, higher: float) -> tuple[float, float, float, float]:
    """-> which of these levels a heap is said to stand on, and how sure that is; the likeliest one; and the one it is under once in twenty times. `seen`: what the picture says for each (log odds); `before`:
    what each of its logs said a look ago; `top`: of the whole heap if it stood on the desk, mm; `raised`: how likely it is before looking that
    something is under it; `higher`: how sure it has to be that it stands no higher than told."""
    often = np.where(np.isin(levels, LEVELS) & (levels % 15 > 0), WITH_EDGE, 1.0) / np.maximum(levels, 1.0)
    score = seen + np.log(np.where(levels == 0, 1 - raised, raised * often / often[levels > 0].sum()))
    for k in before:
        score = score - 0.5 * np.minimum(((k - levels) / 4) ** 2, 9.0)
    near = np.exp(-0.5 * ((levels[:, None] - levels) / (BLUR[0] + BLUR[1] * (top + levels))) ** 2)
    share = (near / near.sum(0)) @ np.exp(score - score.max())
    share /= share.sum()
    higher = HIGHER[3] if top + levels[int(share.argmax())] >= TOWER else higher
    j = min(int(np.searchsorted(np.cumsum(share), higher)), len(levels) - 1)
    if before:                                      # as high as a look ago if that can be: or it would go up a little with every look
        at = int(np.abs(levels - np.median(before)).argmin())
        j = at if share[np.abs(levels - levels[at]) <= THICK / 2].sum() > STAYS else j
    about = (share * (np.abs(levels[:, None] - levels) <= THICK / 2)).sum(1)          # give or take half a log
    return float(levels[j]), float(about[j]), float(levels[int(about.argmax())]), float(levels[int(np.searchsorted(np.cumsum(share), SELDOM))])


def _crossings(boxes: np.ndarray, long: np.ndarray, wide: np.ndarray, pieces: np.ndarray, at: np.ndarray,
               known: Sequence[float | None]) -> tuple[list[list[int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """-> for each log those it lies over in the picture; all pairs that are near each other; and those (upper, lower) for which the
    picture says next to nothing. Of two that haven't moved the one that was higher a look ago still is, whatever this picture says: or
    one bad look would lift a heap, and it would never come down."""
    n = len(boxes)
    under, near, even = [[] for _ in range(n)], [], []
    shapes = [corners(boxes[i], long[i], wide[i]) for i in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            if np.hypot(*(boxes[a, :2] - boxes[b, :2])) > 100:
                continue
            near.append((a, b))
            if shared(shapes[a], shapes[b]) < 0.16 * min(long[a] * wide[a], long[b] * wide[b]):
                continue
            if known[a] is not None and known[b] is not None and abs(known[a] - known[b]) > 6:
                upper, lower = (a, b) if known[a] > known[b] else (b, a)
            else:
                (its, m), (other, k) = through(boxes[b], long[b], wide[b], at[a], pieces[a]), through(boxes[a], long[a], wide[a], at[b], pieces[b])
                its, other = its if m else 0.45, other if k else 0.45
                upper, lower = (a, b) if its >= other else (b, a)
                if abs(its - other) < EVEN:
                    even.append((upper, lower))
            under[upper].append(lower)
    return under, near, even


def _flat(box: np.ndarray, face: float, top: float, lens: Lens) -> np.ndarray:
    """(4, 2) an outline as it would look from straight above, in pixels of the desk top: what stands high shows too far out."""
    box = np.array([*(lens.below + (box[:2] - lens.below) * (lens.height - top) / lens.height), box[2]])
    return corners(box, LONG / 2 * lens.scale, face / 2 * lens.scale)


def _stack(boxes: np.ndarray, faces: np.ndarray, high: np.ndarray, under: list[list[int]], lens: Lens, buried: Sequence[Buried],
           known: Sequence[float | None]) -> tuple[np.ndarray, list[list[int]]]:
    """-> feet, if the lowest of every heap lies on the desk, and what each lies on."""
    n = len(boxes)
    foot, on, busy = np.full(n, np.nan), [[] for _ in range(n)], set()

    def settle(a: int) -> float:
        if np.isnan(foot[a]):
            busy.add(a)
            below = [(b, boxes[b], faces[b], settle(b) + high[b]) for b in under[a] if b not in busy]
            if known[a] is None:
                below += [(n + k, b.box, THICK if b.edge else WIDE, b.foot + (WIDE if b.edge else THICK)) for k, b in enumerate(buried)]
            tops = {b: top for b, box, face, top in below
                    if shared(_flat(boxes[a], faces[a], top + high[a], lens), _flat(box, face, top, lens)) > TOUCH}
            busy.discard(a)
            foot[a] = max([0.0, *tops.values()])
            on[a] = [b for b, top in tops.items() if top > foot[a] - 6]
        return foot[a]

    for a in range(n):
        settle(a)
    return foot, on


def _heaps(boxes: np.ndarray, faces: np.ndarray, foot: np.ndarray, on: list[list[int]], beside: list[tuple[int, int]], scale: float) -> list[list[int]]:
    """Logs that stand or fall together: those that touch, and two that lie side by side, a finger apart: one layer of a tower."""
    part = list(range(len(boxes)))

    def root(i: int) -> int:
        while part[i] != i:
            i = part[i]
        return i

    def one_layer(a: int, b: int) -> bool:
        turned = abs((boxes[a, 2] - boxes[b, 2] + np.pi / 2) % np.pi - np.pi / 2)
        (x, y), c, s = (boxes[b, :2] - boxes[a, :2]) / scale, cos(boxes[a, 2]), sin(boxes[a, 2])
        return (foot[a] == foot[b] and faces[a] == faces[b] == WIDE and turned < np.radians(18)
                and WIDE - 1 < abs(y * c - x * s) < 2.5 * WIDE and abs(x * c + y * s) < 28)

    for a, b in [(a, b) for a, lower in enumerate(on) for b in lower if b < len(boxes)] + [pair for pair in beside if one_layer(*pair)]:
        part[root(a)] = root(b)
    return [[i for i in range(len(boxes)) if root(i) == r] for r in sorted({root(i) for i in range(len(boxes))})]


def _crowd(picture: Picture, boxes: np.ndarray, long: np.ndarray, wide: np.ndarray) -> np.ndarray:
    """(n,) how much of what lies round each log, a finger wide, is full of lines and belongs to no log that was found, 0..1."""
    half = cv2.resize(picture.plain, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    lines = cv2.absdiff(cv2.Sobel(half, cv2.CV_16S, 1, 0), 0) + cv2.absdiff(cv2.Sobel(half, cv2.CV_16S, 0, 1), 0) > LINES
    lines = cv2.dilate(lines.astype(np.uint8), np.ones((3, 3), np.uint8))
    free, out = picture.wood[:half.shape[0], :half.shape[1]].copy(), np.zeros(len(boxes))
    for box, a, b in zip(boxes, long, wide, strict=True):
        cv2.fillConvexPoly(free, (corners(box, a + 6, b + 6) / 2).round().astype(np.int32), 0)
    for i, (box, a, b) in enumerate(zip(boxes, long, wide, strict=True)):
        rim = (corners(box, a + 34, b + 34) / 2).round().astype(np.int32)
        (left, up), (right, down) = np.maximum(rim.min(0), 0), np.minimum(rim.max(0) + 1, (half.shape[1], half.shape[0]))
        ring = np.zeros((max(0, down - up), max(0, right - left)), np.uint8)
        if ring.size:
            cv2.fillConvexPoly(ring, rim - (left, up), 1)
            ring &= free[up:down, left:right] > 0
            if ring.sum() > 50:
                out[i] = lines[up:down, left:right][ring > 0].mean()
    return out


def _by_size(picture: Picture, g: Guesses, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (n, 2) how high each top is from how long it looks, and from how wide, mm; and how exact that is, infinite when one of the two
    sides doesn't show."""
    lens, boxes = g.lens, g.boxes[at]
    off, clear = _sides(picture.gray, boxes, g.long[at], g.wide[at], (g.hidden[at] | g.spoken[at])[:, :16])
    u, v, c, s = *(lens.below - boxes[:, :2]).T, np.cos(boxes[:, 2]), np.sin(boxes[:, 2])
    facing = np.maximum(0, np.abs(v * c - u * s) - g.wide[at]) * THICK / (lens.height - THICK)        # px of a long side that show beside the top
    size = np.column_stack([2 * g.long[at] + off[:, 2] + off[:, 3], 2 * g.wide[at] + off[:, 0] + off[:, 1] - SIDE_FACE * facing])
    true = np.column_stack([np.full(len(at), LONG), g.faces[at]]) * lens.scale
    clear = np.column_stack([np.minimum(clear[:, 2], clear[:, 3]), np.minimum(clear[:, 0], clear[:, 1])])
    aside = np.hypot(u, v) > ASIDE
    spread = np.column_stack([np.exp(np.interp(clear[:, k], (3, 10), np.log((faint, sharp)))) * np.where(aside, more, 1.0)
                              for k, (sharp, faint, more) in enumerate(((CLEAR_LONG, FAINT_LONG, LONG_ASIDE), (CLEAR_WIDE, FAINT_WIDE, WIDE_ASIDE)))])
    return lens.height * (1 - true / size), np.where(clear > 0, spread, np.inf)


@njit(cache=True, nogil=True, fastmath=True)
def _sides(gray, boxes, longs, wides, lost):
    """Each of the four sides of each log found by itself: the left and the right long one, the near and the far end. -> (n, 4) how far
    outside of the outline its edge lies, px, and how clear it is, shades a pixel; 0 = it doesn't show. lost[i, k]: piece k can't be used."""
    step, reach, n = 0.25, 7.0, len(boxes)
    steps, off, clear = int(2 * reach / step) + 1, np.zeros((n, 4)), np.zeros((n, 4))
    line, edge = np.empty(steps + 4), np.empty(steps)
    for i in range(n):
        c, s = cos(boxes[i, 2]), sin(boxes[i, 2])
        for side in range(4):
            first, pieces = (0, 6, 12, 14)[side], (6, 6, 2, 2)[side]
            edge[:] = 0
            used = 0
            for piece in range(first, first + pieces):
                if lost[i, piece]:
                    continue
                used += 1
                line[:] = 0
                for q in range(POINTS):
                    a, b, da, db = place(piece, q, longs[i], wides[i])
                    x, y, dx, dy = boxes[i, 0] + c * a - s * b, boxes[i, 1] + s * a + c * b, c * da - s * db, s * da + c * db
                    for k in range(steps + 4):
                        out = k * step - reach - 0.5
                        line[k] += between(gray, x + dx * out, y + dy * out) / POINTS
                for k in range(steps):
                    edge[k] += abs(line[k + 4] - line[k])
            if used < (2 if side < 2 else 1):
                continue
            best, where = -1e9, -1
            for k in range(int((reach - 5) / step), int((reach + 5) / step) + 1):
                inside = 0.0                    # another line across all of it a little further in: then this isn't the end
                if side > 1:
                    for d in range(10, min(45, k + 1), 2):
                        inside = max(inside, edge[k - d])
                value = (edge[k] - 0.6 * inside) / used - 0.35 * abs(k * step - reach)
                if value > best and edge[k] >= edge[k - 1] and edge[k] >= edge[k + 1]:
                    best, where = value, k
            if where < 0:
                continue
            total = at = 0.0                    # between two steps: the middle of what is steep there
            for k in range(max(0, where - 4), min(steps, where + 5)):
                total += edge[k] * edge[k]
                at += edge[k] * edge[k] * (k * step - reach)
            off[i, side], clear[i, side] = at / max(total, 1e-9), edge[where] / used
    return off, clear


def _by_shadow(picture: Picture, lens: Lens, boxes: np.ndarray, faces: np.ndarray, long: np.ndarray, wide: np.ndarray, tops: np.ndarray,
               heaps: list[list[int]], lamps: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """-> (heaps, LEVELS) how well the dark places on the desk go with the shadow each heap would throw if it stood that high, 0 is the best;
    and (heaps,) whether there was anything to go by."""
    out = np.zeros((len(heaps), len(LEVELS)))
    if not len(lamps):
        return out, np.zeros(len(heaps), bool)
    h, w = picture.plain.shape[0] // CELL, picture.plain.shape[1] // CELL
    small = cv2.resize(picture.plain[:h * CELL, :w * CELL], (w, h), interpolation=cv2.INTER_AREA)
    half = cv2.resize(small, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    round_it = cv2.resize(cv2.medianBlur(half, min(31, min(half.shape) // 2 * 2 - 1)), (w, h))                         # how bright it is there
    light = small / np.maximum(round_it, 1.0)
    dark = np.clip((DARK[0] - light) / DARK[1], -1, 1).astype(np.float32)
    bare = cv2.resize(picture.wood[:h * CELL // 2, :w * CELL // 2], (w, h), interpolation=cv2.INTER_AREA)
    for i in range(len(boxes)):                     # the logs themselves, and the walls under them if they were as high as can be
        rim = corners(boxes[i], long[i] + 3, wide[i] + 3)
        low = lens.below + (rim - lens.below) * (1 - LEVELS[-1] / lens.height)
        cv2.fillConvexPoly(bare, cv2.convexHull(np.concatenate([rim, low]).astype(np.float32) / CELL - 0.5).round().astype(np.int32), 0)
    heap_of = np.empty(len(boxes), np.int64)
    for k, heap in enumerate(heaps):
        heap_of[heap] = k
    step = np.diff(LEVELS, prepend=-THICK) / THICK
    lamps = [np.asarray(lamp, float) for lamp in lamps]
    found = pool.map(lambda lamp: _shade(dark, bare, boxes, faces, tops, heap_of, len(heaps), lens.below, lens.height, lens.scale, lamp, LEVELS), lamps)
    for lamp, (darkness, squares) in zip(lamps, found, strict=True):
        ends = (np.array([tops[heap].max() for heap in heaps])[:, None] + LEVELS) * np.hypot(*lamp) / lens.scale                      # how long it would be, mm
        band = darkness / np.maximum(squares, 1) * np.minimum(1, squares / CELLS) * step
        somewhere = squares[:, 0] >= CELLS / 2      # is this lamp on, and as bright as it was? Then there is shade beside nearly every log
        shows = float(np.clip(np.median(np.cumsum(band, 1).max(1)[somewhere]) / SHOWS, 0, 1)) if somewhere.any() else 0.0
        band *= np.exp(-(ends / FADES) ** 4)
        fits = shows * SHADE * (2 * np.cumsum(band, 1) - band.sum(1, keepdims=True))      # dark up to there, and bright beyond
        out += np.maximum(fits - fits.max(1, keepdims=True), -SHADE_MOST)
    return out, np.ptp(out, 1) > 2


@njit(cache=True, nogil=True, fastmath=True)
def _shade(dark, bare, boxes, faces, tops, heap_of, heaps, below, height, scale, lamp, levels):
    """-> (heaps, levels) twice: the darkness of all squares of bare desk that lie in a heap's shadow from this level on but not from the one
    before, added up, and how many there are. What lies in the shadow of two heaps says nothing about either."""
    h, w = dark.shape
    size, high = (lamp[0] ** 2 + lamp[1] ** 2) ** 0.5, levels[-1]
    first, box = np.full((heaps, h, w), 1e9, np.float32), np.zeros((heaps, 4), np.int64)        # left, top, right, bottom of where it can fall
    box[:, 0], box[:, 1] = w, h
    for i in range(len(boxes)):
        half, across, k = LONG / 2 * scale, faces[i] / 2 * scale, heap_of[i]
        c, s = cos(boxes[i, 2]), sin(boxes[i, 2])
        along, aside = lamp[0] * c + lamp[1] * s, lamp[1] * c - lamp[0] * s
        along, aside = along if abs(along) > 1e-6 else 1e-6, aside if abs(aside) > 1e-6 else 1e-6
        long = min(high + tops[i], 1.3 * FADES * scale / size)      # mm of height; what is thrown farther than that doesn't count
        left = max(0, int((boxes[i, 0] - half + min(0.0, lamp[0] * long)) / CELL))
        right = min(w, int((boxes[i, 0] + half + max(0.0, lamp[0] * long)) / CELL) + 1)
        up = max(0, int((boxes[i, 1] - half + min(0.0, lamp[1] * long)) / CELL))
        down = min(h, int((boxes[i, 1] + half + max(0.0, lamp[1] * long)) / CELL) + 1)
        box[k, 0], box[k, 1], box[k, 2], box[k, 3] = min(box[k, 0], left), min(box[k, 1], up), max(box[k, 2], right), max(box[k, 3], down)
        for y in range(up, down):
            for x in range(left, right):
                if not bare[y, x]:
                    continue
                top, enter = tops[i], 0.0
                for _ in range(2):              # back from here toward the lamp: how high is the ray where it meets the log? The higher that is
                    near = (height - top) / height      # the nearer to the spot under the lens it really stands
                    u = (x + 0.5) * CELL - 0.5 - below[0] - (boxes[i, 0] - below[0]) * near
                    v = (y + 0.5) * CELL - 0.5 - below[1] - (boxes[i, 1] - below[1]) * near
                    a, b = u * c + v * s, v * c - u * s
                    t1, t2, t3, t4 = (a - half) / along, (a + half) / along, (b - across) / aside, (b + across) / aside
                    enter = max(0.0, max(min(t1, t2), min(t3, t4)))
                    if enter > min(max(t1, t2), max(t3, t4)):
                        enter = 1e9
                        break
                    top = max(tops[i], enter)
                if enter < 1e8:
                    first[k, y, x] = min(first[k, y, x], max(0.0, enter - tops[i]))
    shaded, darkness, squares = np.zeros((h, w), np.int64), np.zeros((heaps, len(levels))), np.zeros((heaps, len(levels)))
    for k in range(heaps):
        for y in range(box[k, 1], box[k, 3]):
            for x in range(box[k, 0], box[k, 2]):
                shaded[y, x] += first[k, y, x] <= 0
    for k in range(heaps):
        for y in range(box[k, 1], box[k, 3]):
            for x in range(box[k, 0], box[k, 2]):
                base = first[k, y, x]
                if base <= high and shaded[y, x] == (base <= 0):
                    j = np.searchsorted(levels, base)
                    darkness[k, j] += dark[y, x]
                    squares[k, j] += 1
    return darkness, squares


@njit(cache=True, nogil=True, fastmath=True)
def _walls(gray, wood, paper, boxes, longs, wides, tops, below, height, out, deep):
    """For each log: out[k] = how much better a wall that reaches k bands under its top explains what is seen there than bare desk
    does (log odds). deep = how many pixels a mm of such a wall is; 0 = nothing to be seen."""
    per = 5
    fine = BAND / per
    rough, count, lines = np.empty(BANDS), np.empty(BANDS), np.empty(BANDS)
    for m in range(len(boxes)):
        out[m], deep[m] = 0, 0
        if (boxes[m, 0] - below[0]) ** 2 + (boxes[m, 1] - below[1]) ** 2 < NEAR ** 2:
            continue
        rough[:], count[:], lines[:] = 0, 0, 0
        rim, points, total = corners(boxes[m], longs[m], wides[m]), 0, 0.0
        for side in range(4):
            a, b = rim[side], rim[(side + 1) % 4]
            out_u, out_v = (a[0] + b[0]) / 2 - boxes[m, 0], (a[1] + b[1]) / 2 - boxes[m, 1]
            to_u, to_v = below[0] - (a[0] + b[0]) / 2, below[1] - (a[1] + b[1]) / 2
            if out_u * to_u + out_v * to_v <= 0.25 * ((out_u ** 2 + out_v ** 2) * (to_u ** 2 + to_v ** 2)) ** 0.5:
                continue                        # the camera doesn't see this side
            ways = max(4, int(((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 / 4))
            for q in range(ways):               # from the rim straight down the wall
                u, v = a[0] + (b[0] - a[0]) * (q + 0.5) / ways - below[0], a[1] + (b[1] - a[1]) * (q + 0.5) / ways - below[1]
                before, had = 0.0, False
                for band in range(BANDS):
                    steps, seen = 0.0, 0
                    for k in range(1 if band else 0, per + 1):
                        nearer = (height - tops[m]) / (height - tops[m] + (band * per + k) * fine)
                        value, ok, white = _wall_point(gray, wood, paper, boxes, longs, wides, m, below[0] + u * nearer, below[1] + v * nearer)
                        if ok and had:
                            steps += 0.0 if white else abs(value - before)
                            seen += 1
                        before, had = value, ok
                    if seen > per / 2:
                        rough[band] += steps
                        count[band] += seen
                        lines[band] += 1
                total += (u * u + v * v) ** 0.5 * (1 - (height - tops[m]) / (height - tops[m] + fine))
                points += 1
        if points == 0:
            continue
        deep[m] = total / points / fine
        for band in range(BANDS):
            odds = 0.0
            if lines[band] > 0.25 * points:
                odds = 1.8 * np.log(max(rough[band] / count[band] / max(total / points, 0.3), 0.05) / ROUGH)
            out[m, band + 1] = out[m, band] + min(1.2, max(-1.2, odds))


@njit(cache=True, nogil=True, fastmath=True)
def _wall_point(gray, wood, paper, boxes, longs, wides, m, x, y):
    """-> brightness there; is it wood or paper that no other log covers; is it paper?"""
    h, w = gray.shape
    if not (2 < x < w - 3 and 2 < y < h - 3):
        return 0.0, False, False
    i, j = min(int(x / 2), wood.shape[1] - 1), min(int(y / 2), wood.shape[0] - 1)
    if not wood[j, i] and not paper[j, i]:
        return 0.0, False, False
    for other in range(len(boxes)):
        if (boxes[other, 0] - x) ** 2 + (boxes[other, 1] - y) ** 2 < (longs[other] + wides[other]) ** 2 and other != m:
            if covers(boxes[other], longs[other], wides[other], x, y, -3.0):
                return 0.0, False, False
    return between(gray, x, y), True, bool(paper[j, i])
