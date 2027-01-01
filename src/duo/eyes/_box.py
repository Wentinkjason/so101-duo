"""One block whose place is roughly known: its outline is slid and turned until its sides lie on edges, and then it is said how well
they do. Everything about its size and height is known, so four sides have to agree on three numbers: x, z and yaw.

On the side toward the spot under the lens a block shows two lines: the rim of its top, and further out the foot of its side face. Only
the rim is looked for; the other one is often the stronger of the two, and is kept out of it. Works in mm on the desk, so a camera that
hangs crooked is no problem.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import cos, pi, radians, sin

import cv2
import numpy as np
from numba import njit

from duo.eyes._outlines import STRONG, between, chunks, pool
from duo.eyes.camera import CameraMap
from duo.world import Kind, Thing, height, outline

PARTS, LINES = 5, 4
"""each side is looked at in so many parts, and each part along so many lines across it: their mean is what counts, or the camera's
noise would be taken for edges"""
STEP, OUT = 0.5, 18.0
"""px between two looks across a side, and how far they go to both sides of it"""
ROUND_IT = 6.0
"""px to both sides: what an edge has to stand out of"""
PULL = 0.03
"""how much less a place counts for every mm away from where the guess was; a radian counts as 15"""
CLEAR = 0.42
"""an edge that stands out of everything near it by this much (0..1) is one"""
ROUNDS = 15
"""of sliding and turning at most; most blocks lie still after three or four"""
RUNS = 1.0
"""what lines that go on past its corners take off, when all of them do and are strong"""
WORSE = 0.3
"""this much of a side's edge may be lost by sliding: the finest place is not always the one with the most edge within half a pixel"""
FAR = 5.0
"""px it may slide and turn on its way to rest"""
ALONG = 1.25
"""px: as near as this to its line an edge has to lie"""


@dataclass(frozen=True)
class Laid:
    """A block where it fits best, and how well. Sides in this order: where its length points, across to the left of that (seen from
    above, yaw + 90 degrees), and the two opposite ones."""

    thing: Thing
    open: np.ndarray
    """(4,) 0..1: how much of each side isn't behind something"""
    shows: np.ndarray
    """(4,) 0..1: how much of that has an edge right there"""
    steps: np.ndarray
    """(4,) shades a pixel: how strong it is"""
    levels: np.ndarray
    """(4,) shades: how much brighter or darker it is on one side of the edge than on the other; next to nothing where it is only a line"""
    larger: np.ndarray
    """(2,) px: how much longer and wider it looks than it should; 0 when a side of the two doesn't show"""
    feet: float
    """0..1: how much of the line its foot should show on the side toward the lens has an edge; 0.5 when there is nothing to see. This
    tells how high a block is, or how high it stands"""

    @property
    def seen(self) -> np.ndarray:
        """(4,) which of its sides are seen"""
        return (self.shows > 0.5) & (self.open > 0.3)

    @property
    def sides(self) -> int:
        """how many that are"""
        return int(self.seen.sum())

    @property
    def rim(self) -> float:
        """0..1: how much of what can be seen of its rim has an edge; 0 when less than a quarter of it can be seen"""
        return float((self.shows * self.open).sum() / self.open.sum()) if self.open.sum() >= 1 else 0.0


def lay(gray: np.ndarray, where: CameraMap, things: Sequence[Thing], kinds: Mapping[str, Kind], *, reach: float = 3.0,
        turn: float = radians(6.0), behind: np.ndarray | None = None) -> list[Laid]:
    """Each of these things where it really is.

    gray     (h, w) float32
    reach    how many mm it may be off; `turn`: how many rad
    behind   (h, w) yes or no: what an arm or another block is in front of. Edges there say nothing, and a missing one is no fault"""
    if not things:
        return []
    boxes, sizes = _measures(things, kinds)
    out, mask = np.empty((len(things), 19)), np.zeros((1, 1), np.bool_) if behind is None else behind.astype(np.bool_)
    list(pool.map(lambda s: _lay(gray, mask, where._up, where._foot, where.height, boxes[s], sizes[s], reach, turn, out[s]),
                  chunks(len(things))))
    return [Laid(replace(t, x=float(b[0]), z=float(b[1]), yaw=float((b[2] + pi / 2) % pi - pi / 2)), o[10:14], o[:4], o[4:8], o[14:18], o[8:10], float(o[18]))
            for t, b, o in zip(things, boxes, out, strict=True)]


def _measures(things: Sequence[Thing], kinds: Mapping[str, Kind]) -> tuple[np.ndarray, np.ndarray]:
    """Where each of them is (n, 3), and half its length and width, how high its ends and its long sides show, its foot, and is it a
    disc (n, 6)."""
    boxes, sizes = np.empty((len(things), 3)), np.empty((len(things), 6))
    for n, t in enumerate(things):
        kind = kinds[t.kind]
        long, wide = outline(kind, t.up)
        boxes[n] = t.x, t.z, t.yaw
        sizes[n] = long / 2, wide / 2, t.foot + height(kind, t.up), t.foot + height(kind, t.up), t.foot, kind.round and t.up == "flat"
        if kind.round and t.up != "flat":           # a disc on its side is widest half way up, and its two flat ends are highest in the middle
            sizes[n, 2:5] = t.foot + 0.5 * long, t.foot + 0.88 * long, t.foot + 0.5 * long
    return boxes, sizes


def sides(image: np.ndarray, where: CameraMap, things: Sequence[Thing], kinds: Mapping[str, Kind], behind: np.ndarray | None = None) -> np.ndarray:
    """(n, 4 * PARTS, 6): where the sides of things that have been laid really show, for whoever measures the camera and not the things.
    For every part of every side the pixel (u, v) in which the edge of its rim lies and how clear that is, 0..1, and the same for the
    line of its foot. The parts of one side come one after the other, and a disc has none.

    `image`: blue green red. The rim is looked for in the brightness. The foot of a white block on a wooden desk is often in its own
    shadow, and then it shows in the colour and in nothing else."""
    boxes, sizes = _measures(things, kinds)
    gray, yellow = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
    out, mask = np.zeros((len(things), 4 * PARTS, 6)), np.zeros((1, 1), np.bool_) if behind is None else behind.astype(np.bool_)
    _sides(gray, yellow, mask, where._up, where._foot, where.height, boxes, sizes, out)
    return out


@njit(cache=True, nogil=True, fastmath=True)
def _pixel(up, lens, high, x, z, y):
    """Where a point `y` mm over the desk shows."""
    k = y / high
    a, b = (x - lens[0] * k) / (1 - k), (z - lens[1] * k) / (1 - k)
    w = up[2, 0] * a + up[2, 1] * b + up[2, 2]
    return (up[0, 0] * a + up[0, 1] * b + up[0, 2]) / w, (up[1, 0] * a + up[1, 1] * b + up[1, 2]) / w


@njit(cache=True, nogil=True, fastmath=True)
def _rim(up, lens, high, box, size, mask, rim):
    """Its rim, 4 * PARTS rows of: where the part shows (px, 0 1), which way is out (2 3), how far out it goes for a mm of x, a mm of
    z and a rad of yaw (4 5 6), how far out of it the foot under it shows (7; 0 = hidden behind the block), how long it is (8), and 1 if
    nothing is in front of it (9)."""
    c, s, top = cos(box[2]), sin(box[2]), (size[2] + size[3]) / 2
    u0, v0 = _pixel(up, lens, high, box[0], box[1], top)
    (ux, vx), (uz, vz) = _pixel(up, lens, high, box[0] + 1, box[1], top), _pixel(up, lens, high, box[0], box[1] + 1, top)
    ux, vx, uz, vz = ux - u0, vx - v0, uz - u0, vz - v0
    for i in range(4 * PARTS):
        side, t = i // PARTS, (2 * (i % PARTS) + 1) / PARTS - 1
        top = size[2 + side % 2]
        if size[5]:
            angle = (i + 0.5) * pi / (2 * PARTS) - pi / 4
            na, nb = cos(angle), sin(angle)
            a, b, long = size[0] * na, size[0] * nb, size[0] * pi / (2 * PARTS)
        else:
            na, nb = (1.0, 0.0, -1.0, 0.0)[side], (0.0, 1.0, 0.0, -1.0)[side]
            half = 0.88 * (size[1] if side % 2 == 0 else size[0])
            a, b, long = (size[0] * na, half * t, 2 * half / PARTS) if side % 2 == 0 else (half * t, size[1] * nb, 2 * half / PARTS)
        x, z, tx, tz = c * a - s * b, s * a + c * b, -s * na - c * nb, c * na - s * nb       # from the middle; and along the side
        u, v = _pixel(up, lens, high, box[0] + x, box[1] + z, top)
        tu, tv = ux * tx + uz * tz, vx * tx + vz * tz
        n = (tu * tu + tv * tv) ** 0.5
        nu, nv = tv / n, -tu / n
        if nu * (u - u0) + nv * (v - v0) < 0:
            nu, nv = -nu, -nv
        by_x, by_z = nu * ux + nv * vx, nu * uz + nv * vz
        fu, fv = _pixel(up, lens, high, box[0] + x, box[1] + z, min(size[4], top))
        rim[i, 0], rim[i, 1], rim[i, 2], rim[i, 3], rim[i, 4], rim[i, 5] = u, v, nu, nv, by_x, by_z
        rim[i, 6] = 0.0 if size[5] else x * by_z - z * by_x
        rim[i, 7], rim[i, 8], rim[i, 9] = max(0.0, nu * (fu - u) + nv * (fv - v)), long * n, 1.0
        if mask.size > 1:
            for o in (-1.5, 1.5):
                j, k = int(v + nv * o + 0.5), int(u + nu * o + 0.5)
                if 0 <= j < mask.shape[0] and 0 <= k < mask.shape[1] and mask[j, k]:
                    rim[i, 9] = 0.0


@njit(cache=True, nogil=True, fastmath=True)
def _edges(gray, rim, edge):
    """edge[i, k] = how steep the brightness is across each part of the rim, from OUT px inside it to OUT px outside. In column 10 of
    `rim` goes how much brighter it is outside than inside, 3 to 6 px away from the line: for a mere line, a cable or a seam, that is
    nothing."""
    steps, lag = edge.shape[1], int(round(1 / STEP))
    middle, a, b = int((OUT + 0.5) / STEP), int(3 / STEP), int(6 / STEP)
    line = np.empty(steps + lag)
    for i in range(len(rim)):
        u, v, nu, nv = rim[i, 0], rim[i, 1], rim[i, 2], rim[i, 3]
        line[:] = 0
        for m in range(LINES):
            along = ((m + 0.5) / LINES - 0.5) * rim[i, 8]
            for k in range(steps + lag):
                o = k * STEP - OUT - 0.5
                line[k] += between(gray, u - nv * along + nu * o, v + nu * along + nv * o)
        for k in range(steps):
            edge[i, k] = abs(line[k + lag] - line[k]) / LINES
        rim[i, 10] = (line[middle + a:middle + b + 1].mean() - line[middle - b:middle - a + 1].mean()) / LINES


@njit(cache=True, nogil=True, fastmath=True)
def _at(rim, i, move):
    """Where the line of this part is in its row of `edge` after this move, in steps."""
    return (OUT + rim[i, 4] * move[0] + rim[i, 5] * move[1] + rim[i, 6] * move[2]) / STEP


@njit(cache=True, nogil=True, fastmath=True)
def _on(row, k):
    """How much edge lies within half a pixel of this place, 0..1."""
    j = int(k + 0.5)
    return min(max(row[j - 1], row[j], row[j + 1]), STRONG) / STRONG if 0 < j < len(row) - 1 else 0.0


@njit(cache=True, nogil=True, fastmath=True)
def _side(edge, rim, side, move):
    """How much edge lies on this side after this move: 0..1. Where its foot shows too is of no help: in the shade of a block there is
    often no line to be seen, or several."""
    got = full = 0.0
    for i in range(side * PARTS, (side + 1) * PARTS):
        got += rim[i, 9] * _on(edge[i], _at(rim, i, move))
        full += rim[i, 9]
    return got / full if full > 0 else 0.0


@njit(cache=True, nogil=True, fastmath=True)
def _search(edge, rim, yaw, reach, turn, disc, moves):
    """The best place within `reach` mm and `turn`, by trying them all -> moves (5, 3): mm of x, mm of z, rad. First the best of all that
    hardly turn it, then of those that turn it to the left and to the right, then of those that go more than 1.5 mm sideways to either
    side. Its two ends say how far it goes along its length and its two long sides how far across, so the two are tried one after the
    other; not with a disc."""
    c, s, n, turns, best = cos(yaw), sin(yaw), int(round(reach / 0.45)), int(round(turn / radians(1.0))), np.full(5, -1e9)
    move = np.zeros(3)
    moves[:] = 0
    for t in range(-turns, turns + 1):
        move[2], price = t * radians(1.0), -15 * PULL * abs(t) * radians(1.0)
        along, far = -1e9, 0.0
        for p in range(-n, n + 1):
            move[0], move[1] = c * p * 0.45, s * p * 0.45
            here = _side(edge, rim, 0, move) + _side(edge, rim, 2, move) - PULL * 0.45 * abs(p)
            if here > along:
                along, far = here, p * 0.45
        for p in range(-n, n + 1):
            move[0], move[1] = -s * p * 0.45, c * p * 0.45
            here = along + price + _side(edge, rim, 1, move) + _side(edge, rim, 3, move) - PULL * 0.45 * abs(p)
            for band in range(5):
                if (abs(t) < 3, t <= -3, t >= 3, abs(t) < 3 and p * 0.45 < -1.5, abs(t) < 3 and p * 0.45 > 1.5)[band] and here > best[band]:
                    best[band] = here
                    moves[band, 0], moves[band, 1], moves[band, 2] = c * far + move[0], s * far + move[1], move[2]
    if disc:
        most = -1e9
        for p in range(-n, n + 1):
            for q in range(-n, n + 1):
                move[0], move[1], move[2] = p * 0.45, q * 0.45, 0.0
                here = -PULL * 0.45 * (abs(p) + abs(q))
                for side in range(4):
                    here += _side(edge, rim, side, move)
                if here > most:
                    most = here
                    moves[0] = move


@njit(cache=True, nogil=True, fastmath=True)
def _last(edge, rim, i, line):
    """How far out the rim of this part may be looked for: not where the line of its own foot is, which is often the stronger one."""
    return min(edge.shape[1], int(line + 0.5 + 0.5 * rim[i, 7] / STEP) + 1) if rim[i, 7] > 3 else edge.shape[1]


@njit(cache=True, nogil=True, fastmath=True)
def _peak(row, line, shift):
    """-> where the edge nearest to `line` + `shift` is, px from `line`, and how strong: the middle of everything steep within 1.5 px.
    The window follows what it finds, up to a pixel: round an edge that is soft it would else only go part of the way."""
    middle = int(line + 0.5)
    at, where, most, spare = middle + shift, 0.0, 0.0, int(1 / STEP)
    first, half = at, int(1.5 / STEP)
    for _ in range(5):
        total = where = most = 0.0
        for k in range(max(0, at - half), min(len(row), at + half + 1)):
            weight = row[k] * row[k]
            total += weight
            where += weight * (k - line)
            most = max(most, row[k])
        where = where / total if total > 0 else 0.0
        to = first + min(spare, max(-spare, int(np.floor(line + where + 0.5)) - first))
        if to == at:
            break
        at = to
    return where * STEP, most


@njit(cache=True, nogil=True, fastmath=True)
def _clear(row, line, strong):
    """How much an edge of this strength stands out of everything within ROUND_IT px of the line, 0..1."""
    n = int(ROUND_IT / STEP)
    near = row[max(0, int(line + 0.5) - n):int(line + 0.5) + n + 1]
    return strong / (strong + 1.5 * near.mean() + 1.0) if len(near) else 0.0


@njit(cache=True, nogil=True, fastmath=True)
def _both(edge, rim, move, pair):
    """How many steps the first of two opposite sides has to go outward, and the second one inward, for both to lie on edges. They are
    settled together, because how far they are apart is known: one alone would take the nearest strong line for its own."""
    best, found, n = -1e9, 0, int(2.5 / STEP)
    for s in range(-n, n + 1):
        total = -0.4 * STEP * abs(s)
        for side, sign in ((pair, 1), (pair + 2, -1)):
            for i in range(side * PARTS, (side + 1) * PARTS):
                total += rim[i, 9] * _on(edge[i], _at(rim, i, move) + sign * s)
        if total > best:
            best, found = total, s
    return found


@njit(cache=True, nogil=True, fastmath=True)
def _settle(edge, rim, move):
    """Least squares for the last pixel: every part of the rim says how far out its edge lies, as loud as that edge is clear. Each side
    is first taken for itself: a part that lies off the line through the others counts less. `move` is changed; -> by how much, px."""
    A, g, off, loud, weight = np.zeros((3, 3)), np.zeros(3), np.empty((4, PARTS)), np.empty((4, PARTS)), np.empty(PARTS)
    shift = (_both(edge, rim, move, 0), _both(edge, rim, move, 1))
    for side in range(4):
        for q in range(PARTS):
            i = side * PARTS + q
            line = _at(rim, i, move)
            row = edge[i, :_last(edge, rim, i, line)]
            off[side, q], strong = _peak(row, line, shift[side] if side < 2 else -shift[side - 2])
            clear = min(1.0, max(0.0, (_clear(row, line, strong) - 0.25) / 0.2))
            loud[side, q] = min(strong, STRONG) / STRONG * clear * rim[i, 9] * (0.4 if 0.7 < rim[i, 7] < 3 else 1.0)
    for side in range(4):
        weight[:] = loud[side]
        for _ in range(3):
            w = x = y = xx = xy = 0.0
            for q in range(PARTS):
                t = q - (PARTS - 1) / 2
                w, x, y, xx, xy = w + weight[q], x + weight[q] * t, y + weight[q] * off[side, q], xx + weight[q] * t * t, xy + weight[q] * t * off[side, q]
            slope = (w * xy - x * y) / (w * xx - x * x + 1e-6)
            level = (y - slope * x) / (w + 1e-9)
            for q in range(PARTS):
                weight[q] = loud[side, q] / (1 + (2.5 * (off[side, q] - level - slope * (q - (PARTS - 1) / 2))) ** 2)
        for q in range(PARTS):
            i = side * PARTS + q
            for a in range(3):
                g[a] += weight[q] * rim[i, 4 + a] * off[side, q]
                for b in range(3):
                    A[a, b] += weight[q] * rim[i, 4 + a] * rim[i, 4 + b]
    for a in range(3):                              # where nothing is seen it stays where it was
        A[a, a] += 0.15 if a < 2 else 130.0
    by = np.linalg.solve(A, g)
    move += by
    return max(abs(by[0]), abs(by[1]), 30 * abs(by[2]))


@njit(cache=True, nogil=True, fastmath=True)
def _rest(edge, rim, move, still):
    """Slide and turn until it moves by less than `still` px. One that goes on and on has no edges of its own: it stays where it was."""
    begun = move.copy()
    for _ in range(ROUNDS):
        by = _settle(edge, rim, move)
        if by < still:
            return
        if abs(move[0] - begun[0]) + abs(move[1] - begun[1]) + 30 * abs(move[2] - begun[2]) > FAR:
            move[:] = begun
            return


@njit(cache=True, nogil=True, fastmath=True)
def _lay(gray, mask, up, lens, high, boxes, sizes, reach, turn, results):
    rim, other, moves, result = np.empty((4 * PARTS, 11)), np.empty((4 * PARTS, 11)), np.zeros((5, 3)), np.empty(results.shape[1])
    first, edge = np.empty((4 * PARTS, int(2 * OUT / STEP) + 1)), np.empty((4 * PARTS, int(2 * OUT / STEP) + 1))
    for n in range(len(boxes)):
        start, disc = boxes[n].copy(), sizes[n, 5] > 0
        _rim(up, lens, high, start, sizes[n], mask, rim)
        _edges(gray, rim, first)
        moves[:] = 0
        if reach > 0:
            _search(first, rim, start[2], reach, turn, disc, moves)
        best = _worth(gray, first, rim, results[n]) - WORSE        # if sliding makes it clearly worse, it stays where it was
        for band in range(5):                       # where edges are poor there is more than one place to come to rest: the best is it
            if band and (reach == 0 or disc or results[n, :4].sum() > 3.3):
                break
            if 0 < band < 3 and turn < radians(3.0) or band > 2 and reach < 1.5:
                continue
            move = moves[band].copy()
            _rest(first, rim, move, 0.05)           # first on the sides as they were seen from where it was, then from where it is now
            box = start + move
            _rim(up, lens, high, box, sizes[n], mask, other)
            _edges(gray, other, edge)
            move[:] = 0
            _rest(edge, other, move, 0.02)
            box += move
            _rim(up, lens, high, box, sizes[n], mask, other)
            _edges(gray, other, edge)
            worth = _worth(gray, edge, other, result) - 0.005 * (band > 0)
            if worth > best:
                best = worth
                boxes[n], results[n] = box, result


@njit(cache=True, nogil=True, fastmath=True)
def _sides(gray, yellow, mask, up, lens, high, boxes, sizes, out):
    rim, edge, line = np.empty((4 * PARTS, 11)), np.empty((4 * PARTS, int(2 * OUT / STEP) + 1)), OUT / STEP
    low, under, flat = np.empty((4 * PARTS, 11)), np.empty((4 * PARTS, int(2 * OUT / STEP) + 1)), np.empty(sizes.shape[1])
    for n in range(len(boxes)):
        if sizes[n, 5] > 0:
            continue
        flat[:] = sizes[n]
        flat[2] = flat[3] = sizes[n, 4]             # its foot, as if that were a thing without height
        _rim(up, lens, high, boxes[n], sizes[n], mask, rim)
        _edges(gray, rim, edge)
        _rim(up, lens, high, boxes[n], flat, mask, low)
        _edges(yellow, low, under)
        for i in range(4 * PARTS):
            row = edge[i, :_last(edge, rim, i, line)]
            off, strong = _peak(row, line, 0)
            clear = min(1.0, max(0.0, (_clear(row, line, strong) - 0.3) / 0.2))
            out[n, i, 0], out[n, i, 1] = rim[i, 0] + rim[i, 2] * off, rim[i, 1] + rim[i, 3] * off
            out[n, i, 2] = min(strong, STRONG) / STRONG * clear * rim[i, 9]
            if rim[i, 7] < 4:
                continue
            row, room = under[i], min(int((0.2 * rim[i, 7] + 1) / STEP), int(line) - 4)       # how far out the foot shows is what is to be found
            first = int(line + 0.5) - room          # out: a fifth more or less, or a pixel
            shift = int(row[first:first + 2 * room + 1].argmax()) - room
            off, strong = _peak(row, line, shift)
            clear = min(1.0, max(0.0, (_clear(row, line + shift, strong) - 0.3) / 0.2))
            out[n, i, 3], out[n, i, 4] = low[i, 0] + low[i, 2] * off, low[i, 1] + low[i, 3] * off
            out[n, i, 5] = min(strong, STRONG) / STRONG * clear * low[i, 9]


@njit(cache=True, nogil=True, fastmath=True)
def _runs_on(gray, rim):
    """Do its lines go on past its corners? Then they belong to something larger. 0..1, the mean of all eight that could."""
    total = 0.0
    for side in range(4):
        for end in (0, PARTS - 1):
            i, next_ = side * PARTS + end, side * PARTS + (1 if end == 0 else PARTS - 2)
            du, dv = rim[i, 0] - rim[next_, 0], rim[i, 1] - rim[next_, 1]
            size = (du * du + dv * dv) ** 0.5
            most, nu, nv = 0.0, rim[i, 2], rim[i, 3]
            for o in range(-1, 2):
                inner = outer = 0.0
                for k in range(3, 9):               # from 3 to 8 px past the corner
                    u, v = rim[i, 0] + du / size * (0.68 * size + k) + nu * o, rim[i, 1] + dv / size * (0.68 * size + k) + nv * o
                    inner += between(gray, u - nu * 0.5, v - nv * 0.5) / 6
                    outer += between(gray, u + nu * 0.5, v + nv * 0.5) / 6
                most = max(most, abs(outer - inner))
            total += min(most, STRONG) / STRONG / 8
    return total


@njit(cache=True, nogil=True, fastmath=True)
def _worth(gray, edge, rim, result):
    """Judge it, and say in one number how good it is, 0..5: how much edge lies on its sides, and how much of its rim is clear."""
    _judge(edge, rim, result)
    worth, clear, open_, still = 0.0, 0.0, 0.0, np.zeros(3)
    for side in range(4):
        worth += _side(edge, rim, side, still)
        clear += result[side] * result[10 + side]
        open_ += result[10 + side]
    return worth + clear / max(open_, 0.2) - RUNS * _runs_on(gray, rim)


@njit(cache=True, nogil=True, fastmath=True)
def _judge(edge, rim, result):
    """How much of each side shows, how strong it is, by how much opposite sides lie farther apart than they should, and how much of
    each side can be seen at all."""
    off, seen, there, line, feet, lines = np.zeros(4), np.zeros(4), np.zeros(4), OUT / STEP, 0.0, 0
    for side in range(4):
        strength = level = 0.0
        for i in range(side * PARTS, (side + 1) * PARTS):
            if rim[i, 9] == 0:
                continue
            there[side] += 1
            level += rim[i, 10]
            j = int(line + rim[i, 7] / STEP + 0.5)
            if rim[i, 7] > 3 and j + 4 < edge.shape[1]:
                lines += 1
                feet += edge[i, j - 3:j + 4].max() > 2.0
            row = edge[i, :_last(edge, rim, i, line)]
            where, strong = _peak(row, line, 0)
            if abs(where) <= ALONG and _clear(row, line, strong) >= CLEAR:
                seen[side] += 1
                off[side] += where
            strength += strong
        result[side], result[4 + side] = seen[side] / max(there[side], 1.0), strength / max(there[side], 1.0)
        result[10 + side], result[14 + side] = there[side] / PARTS, abs(level) / max(there[side], 1.0)
        off[side] /= max(seen[side], 1.0)
    result[18] = feet / lines if lines else 0.5
    for pair in range(2):
        both = min(seen[pair], seen[pair + 2]) > PARTS / 2
        result[8 + pair] = off[pair] + off[pair + 2] if both else 0.0
