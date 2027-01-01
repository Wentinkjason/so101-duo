"""Eyes for wood, step one: where could a log lie at all? Every place and every turn is asked, without a hint.

The half-size picture is turned in steps of 7.5 degrees. In a picture turned the right way a log lies level, so its long sides are
steps in brightness between one row and the next and its ends steps between one column and the next. For every pixel it is then a
handful of sums to say how well a log with its middle there would fit: both long sides, in five pieces each, both ends, and
nothing running along inside.

An edge counts for how much it stands out of what is round it, not for how strong it is. A faint line on bare desk is a good
edge, a strong one in a heap of lines is not: that is what finds logs in the dim corner and keeps the heap quiet.

That is 24 turned pictures with some ten passes over each. To be quick, a turned picture is never there as a whole: it runs
through from the first row to the last, and every pass follows a few rows behind the one it needs, on the last 4 to 32 rows, which
stay in the processor's own memory. Each pass is made of loops that do the same to a whole row: those run eight pixels at a time.
"""
from __future__ import annotations

import threading
from math import ceil, cos, floor, radians, sin

import cv2
import numpy as np
from numba import njit

from duo.eyes._outlines import THICK, WIDE, Lens, Picture, pool

STEP = 7.5
TURNS = np.arange(0, 180, STEP)
TOP = 45.0
"""mm: the height logs are searched at. Too high or too low by the height of a tower a log is 2 px longer or shorter here"""
NOISE = 2.5
"""shades: an edge weaker than this is nothing much even on bare desk"""
LEAST = 1.1
"""a score below this is not worth a second look; a perfect log would have 3.2"""
MOST = 4000
"""places looked at again, for one turn"""
ROWS = 180
"""kept of all passes together"""
RIM = 64
"""px of full size that are added all round: what the picture ends with goes on"""

_mine = threading.local()


def guesses(picture: Picture, lens: Lens, *, most: int = 100) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> outlines (n, 3) u, v, turn in full-size pixels; (n,) width of the face, mm; (n,) score, best first."""
    k = float(lens.px(TOP)) / 2
    wood = cv2.blur(picture.wood.astype(np.float32), (9, 9))
    soft = cv2.copyMakeBorder(cv2.blur(picture.plain, (2, 2)), RIM, RIM, RIM, RIM, cv2.BORDER_REPLICATE)
    raw = np.vstack(list(pool.map(lambda turn: _turn(soft, wood, turn, k, NOISE / picture.gain), TURNS)))
    raw = _thin(raw[np.argsort(-raw[:, 0], kind="stable")], most)
    return (np.column_stack([raw[:, 1] * 2 + 0.5, raw[:, 2] * 2 + 0.5, np.radians(raw[:, 3])]),
            np.where(raw[:, 4] > 0, THICK, WIDE), raw[:, 0])


def _turn(soft: np.ndarray, wood: np.ndarray, turn: float, k: float, noise: float) -> np.ndarray:
    """All good places for logs that point this way -> rows of (score, u, v, turn in degrees, 1 = on edge)."""
    (h, w), c, s = wood.shape, cos(radians(turn)), sin(radians(turn))
    wide, high = int(w * abs(c) + h * abs(s)) + 110, int(w * abs(s) + h * abs(c)) + 50
    room = getattr(_mine, "room", None)
    if room is None or len(room) < ROWS * wide:
        room = _mine.room = np.empty(ROWS * (wide + 100), np.float32)
    found = np.empty((MOST, 5))
    n = _score(soft, wood, c, s, k, np.float32(noise), high, room[:ROWS * wide].reshape(ROWS, wide), found)
    found[:n, 3] = turn
    return found[:n]


def _thin(raw: np.ndarray, most: int) -> np.ndarray:
    """Of each bunch of nearly the same outline only the best."""
    keep, seen = [], set()
    for i, (x, y, turn, face) in enumerate(np.round(raw[:, 1:] / (3, 3, STEP, 1)).astype(int).tolist()):
        if (x, y, turn, face) in seen:
            continue
        keep.append(i)
        if len(keep) == most:
            break
        seen.update((x + dx, y + dy, (turn + dt) % len(TURNS), face) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    for dt in (-2, -1, 0, 1, 2))
    return raw[keep]


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _score(soft, wood, c, s, k, noise, high, room, found):
    h, w = wood.shape
    wide = room.shape[1]
    # row y of a pass is at [y & (its number of rows - 1)]
    turned, level, clear, run, rest = room[:16], room[16:48], room[48:52], room[52:84], room[84:100]
    upright, best = (room[100:132], room[132:164]), (room[164:172], room[172:180])
    room[:] = 0
    long = 75.0 * k
    half_long = int(round(long / 2))
    fifths = [int(round(j * long / 5)) for j in (-2, -1, 0, 1, 2)]
    across = (25.0 * k, 15.0 * k)
    half_wide, quarter = [int(round(a / 2)) for a in across], [max(1, int(round(a / 4))) for a in across]
    tall = [max(3, int(round(a / 2 - 1))) for a in across]
    # which part of each row can matter: everything a log with its middle in the picture touches; its sides; its middle
    u0, v0 = (w - 1) / 2 - c * (wide - 1) / 2 + s * (high - 1) / 2, (h - 1) / 2 - s * (wide - 1) / 2 - c * (high - 1) / 2
    spans = np.zeros((3, high + 1, 2), np.int64)
    for i, pad in enumerate((half_long + 6.0, 20.0, -1.0)):
        for y in range(high):
            spans[i, y] = _span(u0 - s * y, v0 + c * y, c, s, w, h, pad, wide)
    valid = np.zeros((high + 1, 2), np.int64)   # where a row and both its neighbours are there
    round_it, columns = np.zeros(wide, np.float32), np.zeros((2, wide), np.float32)
    line, spare = np.zeros(wide, np.float32), np.zeros(wide, np.float32)
    n = 0
    for y in range(high + 36):
        turned[y & 15] = 0
        if y < high:
            a, b = spans[0, y]
            _fetch(soft, u0 - s * y + a * c, v0 + c * y + a * s, c, s, turned[y & 15, a:b])

        e = y - 1                               # level edges: the row below minus the row above, over 9 columns
        level[e & 31] = 0
        if 1 <= e < high - 1:
            a, b = spans[0, e - 1:e + 2, 0].max(), spans[0, e - 1:e + 2, 1].min()
            if b - a > 8:
                valid[e] = a, b
                _over_nine(turned[(e + 1) & 15, a:b], turned[(e - 1) & 15, a:b], line[:b - a], level[e & 31, a:b])
                _add(round_it[a:b], level[e & 31, a:b], np.float32(1.0))

        e = y - 14                              # how much they stand out of the 27 rows round them
        clear[e & 3] = 0
        if 0 <= e < high:
            a, b = spans[0, e]
            _stands_out(level[e & 31, a:b], round_it[a:b], noise, clear[e & 3, a:b])
        if 1 <= e - 13 < high - 1:
            a, b = valid[e - 13]
            _add(round_it[a:b], level[(e - 13) & 31, a:b], np.float32(-1.0))

        e = y - 15                              # the five pieces of a side: the sum of all, and without the clearest
        run[e & 31], rest[e & 15] = 0, 0
        if 0 < e < high - 1:
            a, b = max(spans[1, e, 0], half_long), min(spans[1, e, 1], wide - half_long)
            if b > a:
                _most(clear[(e - 1) & 3], clear[e & 3], clear[(e + 1) & 3], line)
                for d in fifths:
                    _gather(line[a + d:b + d], run[e & 31, a:b], rest[e & 15, a:b])
                _pieces(run[e & 31, a:b], rest[e & 15, a:b])

        for face in range(2):
            r, hw, q = tall[face] // 2, half_wide[face], quarter[face]
            for row, sign in ((y, 1.0), (y - tall[face], -1.0)):
                if 0 <= row < high and spans[0, row, 1] - spans[0, row, 0] > 2:
                    a, b = spans[0, row, 0], spans[0, row, 1] - 2
                    _add(columns[face, a + 1:b + 1], turned[row & 15, a + 2:b + 2], np.float32(sign))
                    _add(columns[face, a + 1:b + 1], turned[row & 15, a:b], np.float32(-sign))
            e = y - r                           # upright edges over half a log's width, in the same way
            upright[face][e & 31] = 0
            if 0 <= e < high and spans[0, e, 1] - spans[0, e, 0] > 30:
                a, b = spans[0, e]
                _out_of_27(columns[face, a:b], np.float32(1 / tall[face]), noise, line[:b - a], spare[:b - a], upright[face][e & 31, a:b])

            e = y - 15 - hw                     # both sides, both ends, and nothing running along inside
            out = best[face][e & 7]
            out[:] = 0
            first, last = hw + q + 4, high - hw - q - 4
            if first <= e < last and spans[2, e, 1] > spans[2, e, 0]:
                a, b = spans[2, e]
                _add(out[a:b], run[(e - hw) & 31, a:b], np.float32(1.0))
                _add(out[a:b], run[(e + hw) & 31, a:b], np.float32(1.0))
                for row in (e - q, e + q):
                    _add(out[a:b], upright[face][row & 31, a - half_long:b - half_long], np.float32(0.3))
                    _add(out[a:b], upright[face][row & 31, a + half_long:b + half_long], np.float32(0.3))
                if face:
                    _add(out[a:b], rest[e & 15, a:b], np.float32(-1.5))
                else:
                    for row in (e - 3, e, e + 3):
                        _add(out[a:b], rest[row & 15, a:b], np.float32(-0.5))

            e -= 2                              # the best place far and wide, and on wood?
            if first <= e < last:
                n = _peaks(best[face], e, spans[2, e], wood, u0 - s * e, v0 + c * e, c, s, w, h, long, face, found, n)
    return n


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _peaks(best, y, span, wood, u0, v0, c, s, w, h, long, face, found, n):
    here = best[y & 7]
    for x in range(max(span[0], 3), min(span[1], len(here) - 3)):
        value = here[x]
        if value <= LEAST or n == len(found):
            continue
        highest = True
        for dy in range(-2, 3):
            for dx in range(-3, 4):
                highest &= best[(y + dy) & 7, x + dx] <= value
        if not highest:
            continue
        u, v, share = u0 + x * c, v0 + x * s, 0.0
        for t in (-0.38, -0.19, 0.0, 0.19, 0.38):
            i, j = int(round(u + t * long * c)), int(round(v + t * long * s))
            share += wood[min(max(j, 0), h - 1), min(max(i, 0), w - 1)] / 5
        if share > 0.75:
            found[n, 0], found[n, 1], found[n, 2], found[n, 4] = value, u, v, face
            n += 1
    return n


@njit(cache=True, nogil=True)
def _span(u, v, c, s, w, h, pad, wide):
    """A row that starts at (u, v) and runs toward (c, s): from which x to which is it in the picture, `pad` px more allowed?"""
    first, last = 0.0, float(wide)
    for at, step, size in ((u, c, w), (v, s, h)):
        if abs(step) < 1e-9:
            if not -pad < at < size - 1 + pad:
                return 0, 0
            continue
        a, b = (-pad - at) / step, (size - 1 + pad - at) / step
        first, last = max(first, min(a, b)), min(last, max(a, b))
    return (int(ceil(first)), min(wide, int(floor(last)) + 1)) if last > first + 1 else (0, 0)


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _fetch(soft, u, v, c, s, out):
    """One row of the turned picture, from (u, v) in pixels of half size toward (c, s). `soft` is full size, and each of its pixels
    the mean of the four round its upper left corner: the nearest one is as good as four of half size weighed up."""
    one = 1 << 16
    x, y, dx, dy = int((2 * u + 1.5 + RIM) * one), int((2 * v + 1.5 + RIM) * one), int(2 * c * one), int(2 * s * one)
    flat, wide = soft.ravel(), soft.shape[1]
    for k in range(len(out)):
        out[k] = flat[np.uint64((y >> 16) * wide + (x >> 16))]
        x += dx
        y += dy


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _add(out, row, weight):
    for x in range(len(out)):
        out[x] += weight * row[x]


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _three(row, apart):
    """Each number becomes the sum of itself and the two that follow, `apart` from each other."""
    for x in range(len(row) - 2 * apart):
        row[x] = row[x] + row[x + apart] + row[x + 2 * apart]


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _over_nine(below, above, work, out):
    """How big is the step from one row to the other, over nine columns?"""
    for x in range(len(work)):
        work[x] = below[x] - above[x]
    _three(work, 1)
    _three(work, 3)
    middle, ninth = out[4:], np.float32(1 / 9)
    for x in range(len(work) - 8):
        middle[x] = abs(work[x]) * ninth


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _out_of_27(columns, share, noise, edge, work, out):
    """Each column's edge against the edges in the 27 columns round it, then the best of three columns."""
    for x in range(len(edge)):
        edge[x] = work[x] = abs(columns[x]) * share
    _three(work, 1)
    _three(work, 3)
    _three(work, 9)
    _stands_out(edge[13:], work[:len(work) - 26], noise, work[:len(work) - 26])
    middle = out[14:]
    for x in range(len(work) - 28):
        middle[x] = max(work[x], work[x + 1], work[x + 2])


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _most(a, b, c, out):
    for x in range(len(out)):
        out[x] = max(a[x], b[x], c[x])


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _gather(row, total, most):
    for x in range(len(row)):
        total[x] += row[x]
        most[x] = max(most[x], row[x])


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _pieces(total, most):
    """Sum and largest of five -> the mean of all, the mean without the largest."""
    for x in range(len(total)):
        most[x] = (total[x] - most[x]) * np.float32(0.25)
        total[x] *= np.float32(0.2)


@njit(cache=True, nogil=True, fastmath=True, error_model="numpy")
def _stands_out(edge, round_it, noise, out):
    """How much of all the edges within 13 px is this one? 0..1"""
    share = np.float32(1.5 / 27)
    for x in range(len(out)):
        out[x] = edge[x] / (edge[x] + share * round_it[x] + noise)
