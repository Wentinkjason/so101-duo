"""Shared by the eyes for wood: the camera as they need it, the picture made ready, and a little geometry of outlines.

An outline is (u, v, turn): the middle of a log's top in pixels of the working picture and which way its length points there. Its
rim is looked at in 24 pieces, always in this order:

    0..5     the long side on the left of its length       6..11    the long side on the right
    12, 13   its near end (where its length starts)        14, 15   its far end
    16..19   where its long sides would go on past the corners, 12 px each
    20..23   where its ends would

Everything compiled in here is called from other compiled code, and runs without Python's global lock.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import cos, sin
from typing import Any

import cv2
import numpy as np
from numba import njit

LONG, WIDE, THICK = 75.0, 25.0, 15.0
"""mm, a log"""
PX_PER_MM = 1.1077
"""the scale these eyes were set up at; a picture of another scale is brought to it first"""
POINTS = 12
"""a piece is looked at in this many places"""
STRONG = 9.0
"""shades a pixel: an edge this strong is as good as any"""
WORKERS = 4

pool = ThreadPoolExecutor(WORKERS, thread_name_prefix="eyes")


@dataclass(frozen=True)
class Lens:
    """Where the camera is, seen from the working picture."""

    below: np.ndarray
    """(2,) the point straight under the lens, pixels"""
    height: float
    """mm over the desk"""
    scale: float
    """pixels a millimetre on the desk top"""

    def px(self, top: Any) -> Any:
        """Pixels a millimetre at this height: what is higher is nearer and looks larger."""
        return self.scale * self.height / (self.height - top)


@dataclass(frozen=True)
class Picture:
    """One look at the desk, made ready: brightness in full size, colour in half."""

    gray: np.ndarray
    """(h, w) brightness, turned up or down so that bare desk is always about equally bright"""
    plain: np.ndarray
    """(h, w) uint8, brightness as it came"""
    wood: np.ndarray
    paper: np.ndarray
    """(h/2, w/2) 1 = has a colour that wood can have in this light; 1 = is white"""
    yellow: np.ndarray
    """(h/2, w/2) how much yellower than bare desk"""
    gain: float
    desk: float
    """how bright bare desk is in `gray`"""


def ready(image: np.ndarray) -> Picture:
    """`image`: blue green red, already at the working scale."""
    h, w = image.shape[0] // 2 * 2, image.shape[1] // 2 * 2
    small = cv2.resize(image[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    light, red, yellow = (c.astype(np.int16) for c in cv2.split(cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.0), cv2.COLOR_BGR2LAB)))
    at_red, at_yellow = _desk_colour(light, red, yellow)
    red, yellow = red - at_red, yellow - at_yellow
    bare = (np.abs(red) < 5) & (np.abs(yellow) < 5) & (light > 40)
    half = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    bright, shade = (float(np.median(c[bare][::7])) if bare.any() else 128.0 for c in (light, half))
    wood = (red > -6) & (red < 9) & (yellow > -7) & (yellow < 14) & (light > 0.35 * bright) & (light < bright + 62)
    gain = min(2.5, max(0.7, 135.0 / max(20.0, shade)))
    plain = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(plain.astype(np.float32) * gain, (0, 0), 0.7)
    paper = cv2.erode((~wood & (half > 1.05 * shade)).astype(np.uint8), np.ones((3, 3), np.uint8))
    return Picture(gray, plain, wood.astype(np.uint8), paper, cv2.GaussianBlur(yellow.astype(np.float32), (0, 0), 1.0), gain, shade * gain)


def _desk_colour(light: np.ndarray, red: np.ndarray, yellow: np.ndarray) -> tuple[int, int]:
    """The colour most of the picture has, if that isn't white paper: paper is far less yellow than wood. Desk in the shade is
    yellower than desk in the light as well, but only a little."""
    use = ((np.abs(red - 128) < 20) & (np.abs(yellow - 128) < 30) & (light > 60)).astype(np.uint8)
    often = cv2.calcHist([red.astype(np.uint8), yellow.astype(np.uint8)], [0, 1], use, [40, 60], [108, 148, 98, 158])
    often = cv2.GaussianBlur(often, (0, 0), 1.2)
    peaks = np.argwhere((often >= cv2.dilate(often, np.ones((5, 5), np.uint8))) & (often > 0.25 * often.max()))
    wooden = [(i, j) for i, j in peaks.tolist() if all(other - j < 10 for _, other in peaks.tolist())]
    i, j = max(wooden, key=lambda at: often[at]) if wooden else (20, 30)
    return i + 108, j + 98


def chunks(n: int) -> list[slice]:
    """n things shared out among the workers."""
    cuts = np.linspace(0, n, min(WORKERS, max(1, n // 12)) + 1).astype(int)
    return [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]


@njit(cache=True, nogil=True, fastmath=True)
def between(image, x, y):
    """Brightness at a place between four pixels."""
    h, w = image.shape
    x, y = min(max(x, 0.0), w - 1.001), min(max(y, 0.0), h - 1.001)
    i, j = int(x), int(y)
    fx, fy = x - i, y - j
    return ((image[j, i] * (1 - fx) + image[j, i + 1] * fx) * (1 - fy)
            + (image[j + 1, i] * (1 - fx) + image[j + 1, i + 1] * fx) * fy)


@njit(cache=True, nogil=True, fastmath=True)
def half_size(image, x, y):
    """The same for an image half the size; x and y are still pixels of the full one."""
    return between(image, (x - 0.5) / 2, (y - 0.5) / 2)


@njit(cache=True, nogil=True, fastmath=True)
def place(piece, q, long, wide):
    """The q-th point of a piece, on an outline that lies level with its middle at 0, and which way is out. -> x, y, out x, out y"""
    at = (q + 0.5) / POINTS
    if piece < 12:
        sign = -1.0 if piece < 6 else 1.0
        return ((piece % 6 + at) / 3 - 1) * 0.92 * long, sign * wide, 0.0, sign
    if piece < 16:
        sign = -1.0 if piece < 14 else 1.0
        return sign * long, (piece % 2 + at - 1) * 0.8 * wide, sign, 0.0
    sign, other, on = -1.0 if piece % 4 < 2 else 1.0, -1.0 if piece % 2 == 0 else 1.0, 3 + 12 * at
    if piece < 20:
        return other * (long + on), sign * wide, 0.0, sign
    return sign * long, other * (wide + on), sign, 0.0


@njit(cache=True, nogil=True, fastmath=True)
def covers(box, long, wide, u, v, pad):
    """Is this point under the outline, `pad` px or more from its rim?"""
    c, s, x, y = cos(box[2]), sin(box[2]), u - box[0], v - box[1]
    return abs(x * c + y * s) < long - pad and abs(y * c - x * s) < wide - pad


@njit(cache=True, nogil=True, fastmath=True)
def corners(box, long, wide):
    """(4, 2), always the same way round."""
    c, s, out = cos(box[2]), sin(box[2]), np.empty((4, 2))
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        out[i] = box[0] + c * a * long - s * b * wide, box[1] + s * a * long + c * b * wide
    return out


@njit(cache=True, nogil=True, fastmath=True)
def shared(p, q):
    """Area two outlines have in common, px^2: one is cut off along each side of the other."""
    shape, spare, n = np.empty((16, 2)), np.empty((16, 2)), 4
    shape[:4] = p
    for i in range(4):
        a, b, m = q[i], q[(i + 1) % 4], 0
        du, dv = b[0] - a[0], b[1] - a[1]
        for k in range(n):
            here, after = shape[k], shape[(k + 1) % n]
            x, y = du * (here[1] - a[1]) - dv * (here[0] - a[0]), du * (after[1] - a[1]) - dv * (after[0] - a[0])
            if x >= 0:
                spare[m] = here
                m += 1
            if (x >= 0) != (y >= 0):
                spare[m] = here + (after - here) * (x / (x - y))
                m += 1
        shape, spare, n = spare, shape, m
        if n == 0:
            return 0.0
    area = 0.0
    for k in range(n):
        area += shape[k, 0] * shape[(k + 1) % n, 1] - shape[(k + 1) % n, 0] * shape[k, 1]
    return abs(area) / 2
