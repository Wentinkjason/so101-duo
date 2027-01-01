"""The clock on a path: how fast a hand may go along it, so that every joint stays inside what it can do.

`motion.pace` is what everybody calls. The idea is the one machine tools use. The path is given, only the speed along it is
free. Each row of the path allows some speed: a joint that moves a lot from row to row caps it, and so does a bend. Going
forward from rest, and then backward from rest at the other end, the push of every joint caps how quickly it may rise. What is
left under all those caps is the fastest ride there is. Then the corners of that speed are rounded, so that nothing jerks. """
from __future__ import annotations

from math import ceil

import numpy as np
from numba import njit

DT = 0.01
"""seconds between two ticks"""


def pace(Q: np.ndarray, speed: np.ndarray, push: np.ndarray, *, hand: np.ndarray | None = None,
         hand_speed: np.ndarray | None = None, soft: float = 0.14) -> np.ndarray:
    """Path (m, 5) rad -> (n, 5), one row every DT, as fast as it goes: every joint inside `speed` (rad/s) and `push`
    (rad/s^2) at every tick, at rest at both ends, the corners of the speed rounded over `soft` seconds.

    hand (m, 3) mm with hand_speed (m,) mm/s: where the tool point is on each row, and the most it may do there; for the last
    centimetres round a thing. First and last row come out exactly as they went in."""
    Q = np.asarray(Q, float)
    if len(Q) < 2 or np.abs(np.diff(Q, axis=0)).max() < 1e-9:
        return Q[-1:].copy()
    speed, push = np.asarray(speed, float), np.asarray(push, float)
    if len(Q) < 24:                               # too few rows to say where it may be fast: more, on the straight lines
        Q, hand, hand_speed = (None if A is None else _finer(np.asarray(A, float)) for A in (Q, hand, hand_speed))
    curve = _curve(Q)
    _, slope, bend = curve
    by_speed = ((speed / np.maximum(np.abs(slope), 1e-12)) ** 2).min(1)
    by_bend = (push / np.maximum(np.abs(bend), 1e-12)).min(1)
    allowed = np.minimum(by_speed, by_bend)
    if hand is not None and hand_speed is not None:
        moves = np.linalg.norm(_curve(np.asarray(hand, float))[1], axis=1)
        allowed = np.minimum(allowed, (np.asarray(hand_speed, float) / np.maximum(moves, 1e-6)) ** 2)
    allowed = np.minimum(allowed, 4e8)
    share, width = np.ones(len(Q)), max(1, round(soft / DT))
    for _ in range(14):
        where = _ticks(_fastest(slope, bend, allowed * share, push, share), width)
        out = _on(curve, where)
        over = _over(out, speed, push)
        if over.max() <= 1.0:
            break
        # Rounding the speed mixes some of the fast parts into the bends. So every row gives up what the worst tick near it asks
        # for too much, and then once more from the start.
        share = share / np.maximum(1.0, 1.01 * _asked(over, where, width, len(Q)))
    while over.max() > 1.0:                       # a sharp corner in a coarse path may still be a little over: all of it slower
        n = ceil(len(where) * max(1.002, over.max() ** 0.5)) + 1
        where = np.interp(np.linspace(0, len(where) - 1, n), np.arange(len(where)), where)
        out = _on(curve, where)
        over = _over(out, speed, push)
    out[0], out[-1] = Q[0], Q[-1]
    return out


def _finer(A: np.ndarray) -> np.ndarray:
    """At least 24 rows, the new ones on the straight lines between the old."""
    rows = np.linspace(0, len(A) - 1, (len(A) - 1) * ceil(24 / (len(A) - 1)) + 1)
    columns = A.reshape(len(A), -1).T
    return np.stack([np.interp(rows, np.arange(len(A)), c) for c in columns], 1).reshape(-1, *A.shape[1:])


def _curve(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A smooth curve by the rows of Q (cubic B-spline): where it is at each row, its slope and its bend, a row. It begins and
    ends exactly on the first and the last one, and cuts every corner by a sixth of its bend."""
    wide = np.vstack([2 * Q[:1] - Q[1:2], Q, 2 * Q[-1:] - Q[-2:-1]])
    bend = wide[2:] - 2 * Q + wide[:-2]
    return Q + bend / 6, (wide[2:] - wide[:-2]) / 2, bend


def _on(curve: tuple[np.ndarray, np.ndarray, np.ndarray], where: np.ndarray) -> np.ndarray:
    """The points of that curve at rows `where`, fractions allowed."""
    at, slope, bend = curve
    i = np.minimum(where.astype(int), len(at) - 2)
    h = (where - i)[:, None]
    return at[i] + h * (slope[i] + h * (bend[i] / 2 + h * (bend[i + 1] - bend[i]) / 6))


def _ticks(squared: np.ndarray, width: int) -> np.ndarray:
    """The speed along the path (rows a second, squared, at every row) -> which row it is on at every tick, the corners of the
    speed rounded over `width` ticks."""
    last = len(squared) - 1
    v = np.sqrt(squared)
    at = np.r_[0.0, np.cumsum(2 / np.maximum(v[1:] + v[:-1], 1e-6))]      # when it comes to each row, seconds
    t = np.linspace(0, at[-1], max(2, ceil(at[-1] / DT) + 1))
    i = np.clip(np.searchsorted(at, t, "right") - 1, 0, last - 1)
    h = t - at[i]
    where = np.clip(i + h * (v[i] + h * (squared[i + 1] - squared[i]) / 4), 0, last)
    where[-1] = last
    if width > 1:
        where = np.convolve(np.r_[np.zeros(width), where, np.full(width, float(last))], np.ones(width) / width, "valid")
    return where


def _over(out: np.ndarray, speed: np.ndarray, push: np.ndarray) -> np.ndarray:
    """How many times its limit each tick asks for: 1 = all of it. For the speed the square, because that is what has to go
    down."""
    wide = np.vstack([out[:1], out, out[-1:]])
    pushed = np.abs(wide[2:] - 2 * wide[1:-1] + wide[:-2]) / (push * DT * DT)
    step = np.abs(np.diff(wide, axis=0)) / (DT * speed)
    return np.maximum(pushed.max(1), np.maximum(step[1:], step[:-1]).max(1) ** 2)


def _asked(over: np.ndarray, where: np.ndarray, width: int, rows: int) -> np.ndarray:
    """How many times too much each row of the path is asked for: that of the worst tick which the rounding mixes into it."""
    worst = over.copy()
    for n in range(1, width // 2 + 1):
        worst[n:] = np.maximum(worst[n:], over[:-n])
        worst[:-n] = np.maximum(worst[:-n], over[n:])
    asked, k = np.interp(np.arange(rows), where, worst), np.minimum(where.astype(int), rows - 2)
    np.maximum.at(asked, k, worst)                # a tick between two rows is heard by both
    np.maximum.at(asked, k + 1, worst)
    return asked


@njit(cache=True)
def _fastest(slope: np.ndarray, bend: np.ndarray, allowed: np.ndarray, push: np.ndarray, share: np.ndarray) -> np.ndarray:
    """The speed along the path, squared, at every row: as fast as `allowed`, from rest to rest, with every joint's whole push
    (along the path and round its bends together) inside push * share at both ends of every step. Once forward, once back."""
    rows = len(allowed)
    x = allowed.copy()
    x[0] = x[rows - 1] = 0.0
    for back in (False, True):
        for n in range(rows - 1):
            a, b = (rows - 1 - n, rows - 2 - n) if back else (n, n + 1)
            y = x[b]
            for j in range(slope.shape[1]):
                sign = -1.0 if (slope[a, j] < 0) != back else 1.0      # does the bend add to this push, or take from it?
                s, d, c = abs(slope[a, j]), sign * bend[a, j], push[j] * share[a]
                if d > 0 and s < 2 * d:           # a joint turning round: going slower here first would gain nothing after
                    y = min(y, max(x[a], c / d))
                elif s > 1e-12:
                    y = min(y, x[a] + 2 * (c - d * x[a]) / s)
                sign = -1.0 if (slope[b, j] < 0) != back else 1.0
                s, d = abs(slope[b, j]), sign * bend[b, j]
                if s + 2 * d > 1e-12:
                    y = min(y, (s * x[a] + 2 * push[j] * share[b]) / (s + 2 * d))
            x[b] = max(y, 0.0)
    return x
