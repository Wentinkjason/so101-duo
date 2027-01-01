"""Eyes for wood, step three: which of the guesses are logs?

Each guess is measured, and what was measured is added up with fixed weights: that is its score. The best one is taken as a log.
Then the rest is looked at again, because a log explains a good deal of the picture round it:

    its own outline and the feet of its side faces are edges nobody else may claim
    what lies under it is hidden there: an edge missing in that part is no reason against the log below
    two logs can't be in the same place; where outlines cross, the one whose edge goes through unbroken lies on top

and so on until no guess is left that is good enough. A shadow or a strip of bare desk between two logs has edges on all sides,
but they belong to its neighbours: once those are taken there is little left that speaks for it.

The weights were set on the pictures in tests/data/wood that are marked "tune" (tests/eyes/wood_weights.py does it in a minute).
Each may only pull the way it should: a clear side never counts against a log.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import atan2, cos, radians, sin

import numpy as np
from numba import njit

from duo.eyes._outlines import (LONG, POINTS, STRONG, THICK, WIDE, Lens, Picture, between, chunks, corners, covers, half_size, place,
                                pool, shared)

WEIGHTS: dict[str, tuple[float, float]] = {
    # for a log that lies open, and for one that lies under another
    "sides": (0.00, 11.10),                         # how clear its long sides are, 0..1: how much they stand out of everything near them
    "weaker side": (10.49, 8.51),                   # the less clear one of the two
    "ends": (5.70, 0.00),
    "weaker end": (1.65, 4.16),
    "sides as one line": (0.00, 4.91),              # the same, each side added up over its whole length: a faint line counts when it is straight
    "weaker side as one line": (1.29, 0.00),
    "ends as one line": (4.28, 0.00),
    "weaker end as one line": (3.12, 4.54),
    "sides run on": (-2.39, -3.50),                 # the lines go on past the corners: then they are something else's
    "ends run on": (-6.39, 1.47),
    "ends stop at the weaker side": (2.56, 0.00),   # clear up to the corner and gone after it: so there is a side, though the lamp
    "sides stop at the weaker end": (5.25, 0.00),   # hides it
    "search": (9.80, 6.36),                         # the score of the first search
    "brighter inside": (1.62, 0.93),                # the lamps are above: a log is mostly brighter than what is round it
    "line across": (-12.42, -2.33),                 # a line over its whole width: two things, not one
    "uneven": (-2.31, 0.00),
    "wood": (27.06, 3.74),                          # how much of it has the colour of wood
    "yellow": (2.66, 0.00),                         # how much yellower than bare desk it is; and than what is right beside it
    "yellower": (1.03, 2.56),
    "in shade": (-2.62, -2.74),                     # darker than bare desk; and no side of it lit: that is what a shadow looks like
    "dark all round": (-7.14, -3.21),
    "on edge": (-1.28, 0.86),                       # narrow strips turn up by chance more often than wide ones
    "hidden": (-10.11, -1.00),                      # how much of its rim is under another log
    "spoken for": (-4.37, 0.00),                    # how much of its rim is another log's edge as well
}
NEEDED = (10.61, 16.78)
"""what the sum has to reach for a score of 0"""
ENOUGH = 0.10
"""how much edge that is nobody else's a log needs at least, in log lengths"""
DEEP, BROAD = 31, 9
"""points looked at on a log's top, along and across it"""
REACH = 24
"""px: what counts as near an edge"""
CLEAR, STRENGTH, STEP, WOOD, WOODEN, YELLOW, INSIDE = range(7)
"""what is measured at each piece of a rim:
CLEAR     how much its edge stands out of everything within REACH, 0..1
STRENGTH  how strong it is, 0..1
STEP      how much brighter it is inside than outside, shades
WOOD      share of wood colour 4.5 px outside;  WOODEN  the same 6 and 9 px outside, the lower of the two
YELLOW    how yellow it is there
INSIDE    1 = this piece is in the picture"""


@dataclass
class Guesses:
    """All the places a log could be at, what was measured there, and what has become of each."""

    lens: Lens
    desk: float
    """how bright bare desk is"""
    boxes: np.ndarray
    """(n, 3) u, v, turn"""
    faces: np.ndarray
    """(n,) width of the side that is up, mm"""
    tops: np.ndarray
    """(n,) mm, roughly"""
    search: np.ndarray
    """(n,) score of the search"""
    long: np.ndarray = field(init=False)
    wide: np.ndarray = field(init=False)
    """(n,) half its length and half its width, px"""
    pieces: np.ndarray = field(init=False)
    """(n, 24, 7)"""
    lines: np.ndarray = field(init=False)
    """(n, 24, 2 REACH + 1) the steps from far inside to far outside, one a pixel, with their signs"""
    at: np.ndarray = field(init=False)
    """(n, 24, 2) where the pieces are"""
    top: np.ndarray = field(init=False)
    """(n, DEEP, BROAD, 3) brightness, wood and yellow on its top"""
    spots: np.ndarray = field(init=False)
    """(n, DEEP, BROAD, 2) where those are"""
    hidden: np.ndarray = field(init=False)
    spoken: np.ndarray = field(init=False)
    """(n, 24) pieces nobody can see; pieces that are another log's edge as well"""
    under: np.ndarray = field(init=False)
    """(n,) another log covers part of its rim"""
    seen: np.ndarray = field(init=False)
    """(n, DEEP, BROAD) spots that nothing covers"""
    alive: np.ndarray = field(init=False)
    values: np.ndarray = field(init=False)
    """(n, len(WEIGHTS))"""
    speaks: np.ndarray = field(init=False)
    """(n,) edge that is nobody else's, log lengths"""

    def measure(self, picture: Picture, hidden: np.ndarray | None = None) -> Guesses:
        """`hidden` (h, w): what an arm is in front of."""
        n, k = len(self.boxes), np.asarray(self.lens.px(self.tops))
        self.long, self.wide = LONG / 2 * k, self.faces / 2 * k
        self.pieces, self.lines = np.empty((n, 24, 7), np.float32), np.empty((n, 24, 2 * REACH + 1), np.float32)
        self.at, self.top, self.spots = np.empty((n, 24, 2)), np.empty((n, DEEP, BROAD, 3), np.float32), np.empty((n, DEEP, BROAD, 2))
        self.values, self.speaks, self.under = np.empty((n, len(WEIGHTS))), np.empty(n), np.zeros(n, np.bool_)
        list(pool.map(lambda s: _measure(picture.gray, picture.wood, picture.yellow, self.boxes[s], self.long[s], self.wide[s],
                                         self.pieces[s], self.lines[s], self.at[s], self.top[s], self.spots[s]), chunks(n)))
        self.hidden, self.spoken = self.pieces[:, :, INSIDE] < 0.5, np.zeros((n, 24), np.bool_)
        self.seen = np.ones((n, DEEP, BROAD), np.bool_)
        if hidden is not None:
            self.hidden |= _looked_up(hidden, self.at)
            self.seen &= ~_looked_up(hidden, self.spots)
        self.alive = (self.hidden[:, :16].mean(1) < 0.2) & (self.seen.mean((1, 2)) > 0.5)
        self.judge(np.arange(n))
        return self

    def judge(self, which: np.ndarray) -> None:
        """Work out these ones' measurements again."""
        _judge(which, self.desk, self.faces, self.search, self.long, self.wide, self.pieces, self.lines, self.top, self.hidden,
               self.spoken, self.seen, self.values, self.speaks)

    def scores(self, table: np.ndarray, more: float = 0.0) -> np.ndarray:
        """(n,) `table`: see `weights`. `more`: what one that lies under another needs on top of the usual."""
        rows = table[self.under.astype(int)]
        out = (self.values * rows[:, :-1]).sum(1) - rows[:, -1] - more * self.under
        out[~self.alive | (self.speaks <= ENOUGH)] = -99.0
        return out

    def take(self, m: int) -> None:
        """Guess m is a log: what does that mean for the others?"""
        self.alive[m] = False
        changed = _take(m, self.lens.below, self.lens.height, self.boxes, self.faces, self.tops, self.long, self.wide, self.pieces,
                        self.at, self.spots, self.hidden, self.spoken, self.under, self.seen, self.alive)
        self.judge(np.nonzero(changed & self.alive)[0])


def weights() -> np.ndarray:
    """(2, n + 1): WEIGHTS and NEEDED, one row for logs that lie open and one for those under others."""
    return np.column_stack([np.array(list(WEIGHTS.values())).T, NEEDED])


def choose(guesses: Guesses, least: float, more: float = 0.0, table: np.ndarray | None = None) -> tuple[list[int], list[float]]:
    """-> the guesses that are logs, and their scores, in the order they were taken."""
    taken, scores, table = [], [], weights() if table is None else table
    while len(guesses.boxes):
        now = guesses.scores(table, more)
        m = int(now.argmax())
        if now[m] < least:
            break
        taken.append(m)
        scores.append(float(now[m]))
        guesses.take(m)
    return taken, scores


def _looked_up(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(...) is the mask set at these points (..., 2)?"""
    return mask[np.clip(points[..., 1].astype(int), 0, mask.shape[0] - 1), np.clip(points[..., 0].astype(int), 0, mask.shape[1] - 1)]


@njit(cache=True, nogil=True, fastmath=True)
def _measure(gray, wood, yellow, boxes, longs, wides, pieces, lines, at, top, spots):
    near, far = np.empty(19), np.empty(2 * REACH + 2)
    h, w = gray.shape
    for n in range(len(boxes)):
        u, v, c, s, long, wide = boxes[n, 0], boxes[n, 1], cos(boxes[n, 2]), sin(boxes[n, 2]), longs[n], wides[n]
        for piece in range(24):
            near[:], far[:] = 0, 0
            at_u = at_v = beside = wooden = tint = 0.0
            for q in range(POINTS):
                a, b, da, db = place(piece, q, long, wide)
                x, y, dx, dy = u + c * a - s * b, v + s * a + c * b, c * da - s * db, s * da + c * db
                at_u += x / POINTS
                at_v += y / POINTS
                for k in range(19):             # half a pixel apart, 4.5 px to both sides
                    near[k] += between(gray, x + dx * (k * 0.5 - 4.5), y + dy * (k * 0.5 - 4.5)) / POINTS
                for k in range(2 * REACH + 2):
                    far[k] += between(gray, x + dx * (k - REACH - 0.5), y + dy * (k - REACH - 0.5)) / POINTS
                beside += half_size(wood, x + dx * 4.5, y + dy * 4.5) / POINTS
                wooden += min(half_size(wood, x + dx * 6, y + dy * 6), half_size(wood, x + dx * 9, y + dy * 9)) / POINTS
                tint += (half_size(yellow, x + dx * 6, y + dy * 6) + half_size(yellow, x + dx * 9, y + dy * 9)) / (2 * POINTS)
            peak, round_it = max(abs(near[9] - near[7]), abs(near[10] - near[8]), abs(near[11] - near[9])), 0.0
            for k in range(2 * REACH + 1):
                lines[n, piece, k] = far[k + 1] - far[k]
                round_it += abs(far[k + 1] - far[k]) / (2 * REACH + 1)
            p = pieces[n, piece]
            p[CLEAR], p[STRENGTH] = peak / (peak + 1.5 * round_it + 1.0), min(peak, STRONG) / STRONG
            p[STEP] = (near[2] + near[3] + near[4] - near[14] - near[15] - near[16]) / 3
            p[WOOD], p[WOODEN], p[YELLOW] = beside, wooden, tint
            p[INSIDE] = 2 < at_u < w - 3 and 2 < at_v < h - 3
            at[n, piece] = at_u, at_v
        for i in range(DEEP):
            for j in range(BROAD):
                a, b = (i / (DEEP - 1) * 2 - 1) * (long - 2.5), (j / (BROAD - 1) * 2 - 1) * (wide - 2.5)
                x, y = u + c * a - s * b, v + s * a + c * b
                spots[n, i, j] = x, y
                top[n, i, j] = between(gray, x, y), half_size(wood, x, y), half_size(yellow, x, y)


@njit(cache=True, nogil=True, fastmath=True)
def _look(top, seen, long, wide):
    """What its top looks like where it is seen -> middling brightness, how uneven it is, the strongest line across it, wood and
    yellow."""
    shades, n, wood, yellow = np.empty(DEEP * BROAD), 0, 0.0, 0.0
    for i in range(DEEP):
        for j in range(BROAD):
            if seen[i, j]:
                shades[n] = top[i, j, 0]
                wood += top[i, j, 1]
                yellow += top[i, j, 2]
                n += 1
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    line, apart = 0.0, 2 * (long - 2.5) / (DEEP - 1)
    for i in range(DEEP - 1):                   # a step over the whole width, in all three thirds of it
        if wide < 11 and abs(i - (DEEP - 2) / 2) < 6:
            continue                            # the narrow side has the maker's mark printed in its middle
        least = STRONG
        for third in range(3):
            step, m = 0.0, 0
            for j in range(3 * third, 3 * third + 3):
                if seen[i, j] and seen[i + 1, j]:
                    step += top[i + 1, j, 0] - top[i, j, 0]
                    m += 1
            least = min(least, abs(step) / m / apart) if m >= 2 else 0.0
            if least == 0.0:
                break
        line = max(line, least)
    shades = np.sort(shades[:n])
    return (_share(shades, 0.5), (_share(shades, 0.84) - _share(shades, 0.16)) / 2, line / STRONG, wood / n, yellow / n)


@njit(cache=True, nogil=True)
def _share(ordered, share):
    """The value this share of all the others are below."""
    x = share * (len(ordered) - 1)
    i = int(x)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (x - i)


@njit(cache=True, nogil=True, fastmath=True)
def _judge(which, desk, faces, search, longs, wides, pieces, lines, top, hidden, spoken, seen, values, speaks):
    line, whole = np.empty(2 * REACH + 1), np.empty(4)
    for n in which:
        middling, uneven, across, wood, yellow = _look(top[n], seen[n], longs[n], wides[n])
        side, free = np.full(4, 0.5), np.ones(4)        # one piece of middling clearness on top: a single free piece proves little
        brighter = said = lit = clear = tint = plain = 0.0
        for i in range(16):
            if hidden[n, i] or spoken[n, i]:
                continue
            p, j = pieces[n, i], i // 6 if i < 12 else i // 2 - 4
            side[j] += p[CLEAR]
            free[j] += 1
            clear += p[CLEAR]
            lit += p[CLEAR] * (p[STEP] > 2)
            said += p[STRENGTH] * (12.5 if i < 12 else 7.0) / 100
            if p[WOOD] > 0.5:
                brighter += min(max(p[STEP], -20.0), 20.0) / 10
            if p[WOODEN] > 0.9:
                tint += p[YELLOW]
                plain += 1
        side /= free
        for j in range(4):
            first, last, m = (6 * j, 6 * j + 6, 0) if j < 2 else (8 + 2 * j, 10 + 2 * j, 0)
            line[:] = 0
            for i in range(first, last):
                if not hidden[n, i] and not spoken[n, i]:
                    m += 1
                    for k in range(2 * REACH + 1):
                        line[k] += lines[n, i, k]
            peak, round_it = max(abs(line[REACH - 1]), abs(line[REACH]), abs(line[REACH + 1])), 0.0
            for k in range(2 * REACH + 1):
                round_it += abs(line[k]) / (2 * REACH + 1)
            whole[j] = (peak / (peak + 1.5 * round_it + 0.5 * m) * m + 0.5) / (m + 1) if m else 0.5
        o = values[n]
        o[0], o[1], o[2], o[3] = (side[0] + side[1]) / 2, min(side[0], side[1]), (side[2] + side[3]) / 2, min(side[2], side[3])
        o[4], o[5], o[6], o[7] = (whole[0] + whole[1]) / 2, min(whole[0], whole[1]), (whole[2] + whole[3]) / 2, min(whole[2], whole[3])
        for kind in range(2):
            total, m = 0.0, 1
            for i in range(16 + 4 * kind, 20 + 4 * kind):
                if not hidden[n, i] and not spoken[n, i]:
                    total += pieces[n, i, CLEAR]
                    m += 1
            o[8 + kind] = total / m
        weak, last = 0 if side[0] < side[1] else 1, 0 if side[2] < side[3] else 1
        o[10] = _stops(pieces[n], hidden[n], spoken[n], 12 + weak, 20 + weak, 14 + weak, 22 + weak)
        o[11] = _stops(pieces[n], hidden[n], spoken[n], 5 * last, 16 + last, 6 + 5 * last, 18 + last)
        o[12], o[13] = search[n] - 2, brighter / (free.sum() - 2)
        o[14], o[15], o[16] = across, min(max(uneven, 2.0), 30.0) / 10, wood - 1
        o[17], o[18] = min(max(yellow, -4.0), 6.0) / 4, min(max(yellow - (tint + yellow) / (plain + 1), -3.0), 3.0) / 2
        o[19] = min(max(0.9 * desk - middling, 0.0), 40.0) / 40
        o[20] = min(max(1 - 4 * lit / (clear + 1), 0.0), 1.0) * (middling < 0.97 * desk)
        o[21], o[22], o[23] = faces[n] == THICK, hidden[n, :16].mean(), spoken[n, :16].mean()
        speaks[n] = said


@njit(cache=True, nogil=True, fastmath=True)
def _stops(pieces, hidden, spoken, a, beyond_a, b, beyond_b):
    """Two lines that run into the same side from its two corners: are they clear up to there, and gone after it?"""
    total, m = 0.0, 1
    for here, beyond in ((a, beyond_a), (b, beyond_b)):
        if not (hidden[here] or spoken[here] or hidden[beyond] or spoken[beyond]):
            total += pieces[here, CLEAR] - pieces[beyond, CLEAR]
            m += 1
    return total / m


@njit(cache=True, nogil=True, fastmath=True)
def through(box, long, wide, at, pieces):
    """How clear are those pieces of a rim that lie inside this other outline? -> how clear, how many"""
    total, n = 0.0, 0
    for i in range(16):
        if covers(box, long, wide, at[i, 0], at[i, 1], 2.0):
            total += pieces[i, CLEAR]
            n += 1
    return (total / n if n else 0.0), n


@njit(cache=True, nogil=True, fastmath=True)
def _take(m, below, height, boxes, faces, tops, longs, wides, pieces, at, spots, hidden, spoken, under, seen, alive):
    """m is a log -> which of the others have to be judged again."""
    count, mine = len(boxes), corners(boxes[m], longs[m], wides[m])
    changed = np.zeros(count, np.bool_)
    feet = below + (mine - below) * ((height - tops[m]) / (height - tops[m] + (WIDE if faces[m] == THICK else THICK)))
    for shape in (mine, feet):                  # the rim of its top, and the foot of its side faces
        for i in range(4):
            a, b = shape[i], shape[(i + 1) % 4]
            du, dv = b[0] - a[0], b[1] - a[1]
            size = (du * du + dv * dv) ** 0.5
            du, dv, way = du / size, dv / size, atan2(dv, du)
            for n in range(count):
                if not alive[n]:
                    continue
                for k in range(24):
                    x, y = at[n, k, 0] - a[0], at[n, k, 1] - a[1]
                    if spoken[n, k] or abs(y * du - x * dv) > 3 or not -3 < x * du + y * dv < size + 3:
                        continue
                    an_end = 12 <= k < 16 or k >= 20
                    off = (boxes[n, 2] + an_end * np.pi / 2 - way + np.pi / 2) % np.pi - np.pi / 2
                    if abs(off) < radians(9):
                        spoken[n, k] = changed[n] = True
    for n in range(count):
        if not alive[n] or (boxes[n, 0] - boxes[m, 0]) ** 2 + (boxes[n, 1] - boxes[m, 1]) ** 2 > 95 ** 2:
            continue
        share = shared(corners(boxes[n], longs[n], wides[n]), mine) / (4 * min(longs[n] * wides[n], longs[m] * wides[m]))
        if share < 0.03:
            continue
        turned = abs((boxes[n, 2] - boxes[m, 2] + np.pi / 2) % np.pi - np.pi / 2)
        its, _ = through(boxes[m], longs[m], wides[m], at[n], pieces[n])
        other, _ = through(boxes[n], longs[n], wides[n], at[m], pieces[m])
        on_top = its > other + 0.15
        if share > (0.3 if turned < radians(20) else 0.55) and not (share < 0.8 and its > 0.62 and on_top and turned > radians(8)):
            alive[n] = False                    # both can't be there
            continue
        if share > 0.12 and min(its, other) > 0.6:
            alive[n] = False                    # two outlines that cross, both unbroken: one of them isn't a log
            continue
        if on_top:
            continue
        for i in range(24):
            if covers(boxes[m], longs[m], wides[m], at[n, i, 0], at[n, i, 1], 2.0):
                under[n] |= i < 16 and not hidden[n, i]
                hidden[n, i] = True
        shows = 0
        for i in range(DEEP):
            for j in range(BROAD):
                seen[n, i, j] &= not covers(boxes[m], longs[m], wides[m], spots[n, i, j, 0], spots[n, i, j, 1], 0.0)
                shows += seen[n, i, j]
        changed[n] = True
        alive[n] = shows >= 0.35 * DEEP * BROAD
    return changed
