"""Eyes for wood, step two: every guess is slid and turned until its sides lie on edges.

Three times, each finer than the one before. The last time at ten heights, because a log that lies higher looks larger.

Where the camera looks at a log from the side it sees two lines for one side: the rim of the top and, some pixels further in toward
the spot under the lens, the foot of the side face. The second one helps to say where the first one is: the lamp can make one of
them vanish, seldom both.
"""
from __future__ import annotations

from math import cos, radians, sin

import numpy as np
from numba import njit

from duo.eyes._outlines import LONG, POINTS, STRONG, THICK, WIDE, Lens, Picture, between, chunks, place, pool

TOPS = np.array([15, 25, 30, 40, 50, 60, 75, 90, 105, 120.0])
"""mm: tops of logs that are tried"""
FOOT_LINE = 0.5
"""what the foot of a side face counts, against the rim of the top"""
INSIDE = 0.6
"""an end counts less by this much of any other line across the whole log a little further in: that one is the end, then, and this
one belongs to its side face or to the log it lies on"""
PULL = 0.05
"""how much less a place counts for every pixel it is away from where the guess was; a radian counts as 40"""
SIXTHS = (np.arange(6) + 0.5) / 3 * 0.92 - 0.92
"""where the six pieces of a long side are, as a share of half its length"""


def fit(picture: Picture, lens: Lens, boxes: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> where they really lie, (n, 3), and for each the height of its top that fits best, (n,). That height is rough: 15 mm up
    or down change a log's length by one pixel."""
    out, tops = boxes.astype(float).copy(), np.empty(len(boxes))
    list(pool.map(lambda s: _fit(picture.gray, lens.below, lens.height, lens.scale, out[s], faces[s], tops[s]), chunks(len(boxes))))
    return out, tops


@njit(cache=True, nogil=True, fastmath=True)
def _fit(image, below, height, scale, boxes, faces, tops):
    for n in range(len(boxes)):
        for reach, step, turn, turns, slack_side, slack_end in ((5.0, 0.5, 1.0, 5, 1, 4), (2.5, 0.25, 0.5, 4, 2, 6)):
            _pull(image, boxes[n], faces[n], below, height, scale, reach, step, radians(turn), turns, slack_side, slack_end)
        tops[n] = _settle(image, boxes[n], faces[n], below, height, scale)


@njit(cache=True, nogil=True, fastmath=True)
def _edges(image, box, long, wide, reach, step):
    """(16, steps) how steep the brightness is at each piece of the rim, from `reach` px inside its side to `reach` px outside."""
    c, s, lag = cos(box[2]), sin(box[2]), int(round(1 / step))
    steps = int(round(2 * reach / step)) + 1
    line, out = np.empty(steps + lag), np.empty((16, steps), np.float32)
    for piece in range(16):
        line[:] = 0
        for q in range(1, POINTS, 3):           # every third point is enough for this
            a, b, da, db = place(piece, q, long, wide)
            x, y, dx, dy = box[0] + c * a - s * b, box[1] + s * a + c * b, c * da - s * db, s * da + c * db
            for k in range(steps + lag):
                off = k * step - reach - 0.5
                line[k] += between(image, x + dx * off, y + dy * off)
        for k in range(steps):
            out[piece, k] = min(abs(line[k + lag] - line[k]) * 3 / POINTS, STRONG)
    return out


@njit(cache=True, nogil=True, fastmath=True)
def _side_faces(box, long, wide, high, top, below, height):
    """How far outside each of its four sides the foot of that side shows, px: 0 on the sides the camera doesn't see."""
    c, s, u, v = cos(box[2]), sin(box[2]), box[0] - below[0], box[1] - below[1]
    a, b, grow = u * c + v * s, v * c - u * s, high / (height - top + high)
    return (max(0.0, b - wide) * grow, max(0.0, -b - wide) * grow, max(0.0, a - long) * grow, max(0.0, -a - long) * grow)


@njit(cache=True, nogil=True, fastmath=True)
def _with_feet(edges, strips, step, out):
    """Each piece's edges, and on top of each what is where the foot of its side face would be."""
    steps = edges.shape[1]
    for piece in range(16):
        shift = int(round(strips[piece // 6 if piece < 12 else piece // 2 - 4] / step))
        for k in range(steps):
            out[piece, k] = edges[piece, k]
            if shift * step >= 3:
                out[piece, k] += FOOT_LINE * edges[piece, min(k + shift, steps - 1)]


@njit(cache=True, nogil=True, fastmath=True)
def _slide(box, along, sideways, turn):
    c, s = cos(box[2]), sin(box[2])
    box[0] += c * along - s * sideways
    box[1] += s * along + c * sideways
    box[2] += turn


@njit(cache=True, nogil=True, fastmath=True)
def _pull(image, box, face, below, height, scale, reach, step, turn, turns, slack_side, slack_end):
    """Move the outline to the best place within `reach` px and `turns` steps of `turn`. `slack`: how many steps off an edge may be
    and still count in full."""
    k = scale * height / (height - 45.0)
    long, wide, high = LONG / 2 * k, face / 2 * k, WIDE if face == THICK else THICK
    edges = _edges(image, box, long, wide, reach + 9.0, step)
    steps, r = edges.shape[1], int(round(reach / step))
    middle, both = steps // 2, np.empty_like(edges)
    _with_feet(edges, _side_faces(box, long, wide, high, 45.0, below, height), step, both)
    for piece in range(16):
        slack = slack_side if piece < 12 else slack_end
        for i in range(steps):
            most = np.float32(0.0)
            for j in range(max(0, i - slack), min(steps, i + slack + 1)):
                most = max(most, both[piece, j])
            edges[piece, i] = most
    best, to, by = -1e9, 0, 0
    for t in range(-turns, turns + 1):
        for i in range(-r, r + 1):
            total = -PULL * STRONG * (abs(i) * step + 40 * abs(t) * turn)
            for p in range(6):
                d = i + int(round(SIXTHS[p] * long * t * turn / step))
                total += edges[6 + p, middle + d] + edges[p, middle - d]
            if total > best:
                best, to, by = total, t, i
    best, far = -1e9, 0
    for i in range(-r, r + 1):
        total = edges[14, middle + i] + edges[15, middle + i] + edges[12, middle - i] + edges[13, middle - i] - PULL * STRONG * abs(i) * step
        if total > best:
            best, far = total, i
    _slide(box, far * step, by * step, to * turn)


@njit(cache=True, nogil=True, fastmath=True)
def _settle(image, box, face, below, height, scale):
    """The last quarter pixel and half degree, at every height a top can have -> the height that fits best, mm."""
    step, k0 = 0.25, scale * height / (height - 50.0)
    long, wide, high = LONG / 2 * k0, face / 2 * k0, WIDE if face == THICK else THICK
    rough = _edges(image, box, long, wide, 14.0, step)
    steps = rough.shape[1]
    middle, edges, both = steps // 2, rough.copy(), np.empty_like(rough)
    for piece in range(16):
        for i in range(1, steps - 1):
            edges[piece, i] = (rough[piece, i - 1] + rough[piece, i] + rough[piece, i + 1]) / 3
    inside = np.zeros((2, steps), np.float32)   # the strongest other line across the whole log, 2.5 to 11 px further in
    for end in range(2):
        for i in range(10, steps):
            for d in range(10, min(45, i + 1), 2):
                inside[end, i] = max(inside[end, i], min(edges[12 + 2 * end, i - d], edges[13 + 2 * end, i - d]))
    best, found, where = -1e9, 50.0, (0, 0, 0)
    for top in TOPS:
        k = scale * height / (height - top)
        strips = _side_faces(box, long, wide, high, top, below, height)
        _with_feet(edges, strips, step, both)
        full = [1 + (FOOT_LINE if int(round(strip / step)) * step >= 3 else 0) for strip in strips]
        longer, wider = int(round(LONG / 2 * (k - k0) / step)), int(round(face / 2 * (k - k0) / step))
        side, to, by = -1e9, 0, 0
        for t in range(-3, 4):
            for i in range(-8, 9):
                total = 0.0
                for p in range(6):
                    d = i + int(round(SIXTHS[p] * long * radians(0.5) * t / step))
                    total += both[6 + p, middle + wider + d] + both[p, middle + wider - d]
                if total > side:
                    side, to, by = total, t, i
        end, far = -1e9, 0
        for i in range(-8, 9):
            a, b = middle + longer + i, middle + longer - i
            total = both[14, a] + both[15, a] + both[12, b] + both[13, b] - 2 * INSIDE * (inside[1, a] + inside[0, b])
            if total > end:
                end, far = total, i
        score = side / (6 * (full[0] + full[1])) + 0.5 * end / (2 * (full[2] + full[3]))
        if score > best:
            best, found, where = score, top, (far, by, to)
    _slide(box, where[0] * step, where[1] * step, where[2] * radians(0.5))
    return found
