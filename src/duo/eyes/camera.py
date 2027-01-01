"""The camera over the desk: pictures, and the map between pixels and millimetres."""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from http.client import HTTPException
from math import cos, sin
from typing import Any

import cv2
import numpy as np

from duo import shape
from duo.config import CameraConfig, Config
from duo.errors import ConfigError, NotSeen

LATE = 0.1
"""seconds from the light to us: the shutter, the cable, the decoding. What a picture shows is that old when it gets here"""
SLOWEST = 0.25
"""seconds between two pictures of a slow source: how old the first one may already be when nobody has asked for a while"""
STALE = 2.0
"""seconds: a picture older than this is no longer the desk as it is. Real pictures are never twice the same, so a source that
says nothing new for so long is stuck"""
PATIENCE = 5.0
"""seconds to wait for a picture before giving up"""
WEBCAM = (1920, 1080)
"""pixels asked of a webcam; it gives what it can"""
SHAPE = (1080, 1920)
"""(h, w) of a picture, when nobody says how large it is"""
PUSHED = 1.5
"""mm: the map is off by more than this after a push, and it is worth saying so"""
OPENINGS = (0.0, 25.0, 50.0)
"""mm between the pads: where the thumb may be when nobody says how far the jaws are open"""


@dataclass(frozen=True)
class Frame:
    """One picture."""

    image: np.ndarray
    """(h, w, 3) uint8, blue green red"""
    t: float
    """when it was taken, same clock as the loop's, seconds"""


class Camera:
    """A webcam by number, a stream, or an address that answers with one picture at a time.

    Nothing is opened before the first picture is asked for, so a camera that comes up late is no problem. Several threads may ask."""

    def __init__(self, config: CameraConfig) -> None:
        self._config, self._source, self._lock = config, None, threading.Lock()

    def frame(self, *, after: float | None = None) -> Frame:
        """The newest picture; with `after` one that was taken later than that. Raises NotSeen when none comes for 5 s.

        When a picture was taken is known only so well. `Frame.t` is the earliest it can have been, so one that is `after` really is."""
        began, why = time.perf_counter(), "it says nothing new"
        while True:
            try:
                found = self._newest()
            except (OSError, ValueError) as trouble:
                found, why = None, str(trouble)
            now = time.perf_counter()
            if found is not None and found.t > (now - STALE if after is None else after):
                return found
            if now - began > PATIENCE:
                raise NotSeen(f"no new picture from the camera ({self._config.source}) for {PATIENCE:.0f} s: {why}")
            time.sleep(0.015)

    def frames(self, n: int, *, gap: float = 0.05, after: float | None = None) -> list[Frame]:
        """n different ones, one after the other, at least `gap` seconds between two. A slow source makes this slow: with five
        pictures a second three of them take half a second."""
        found = [self.frame(after=after)]
        while len(found) < n:
            found.append(self.frame(after=found[-1].t + gap))
        return found

    def close(self) -> None:
        with self._lock:
            if self._source is not None:
                self._source.close()
                self._source = None

    def _newest(self) -> Frame | None:
        with self._lock:
            if self._source is None:
                self._source = _open(self._config.source)
            found = self._source.newest()
        if found is not None:                     # each of them: a webcam's first answer is that it has none yet
            (h, w), (_, _, right, down) = found.image.shape[:2], self._config.search
            if right > w or down > h:
                raise ConfigError(f"camera.search goes to {right}, {down} and the picture is only {w} x {h}: either the camera gives small pictures "
                                  "today, or camera.search and the camera map belong to another one")
        return found


class _Address:
    """Answers with one picture each time it is asked."""

    def __init__(self, address: str) -> None:
        self.address, self._body, self._frame, self._asked = address, b"", None, -np.inf

    def newest(self) -> Frame | None:
        asked = time.perf_counter()
        try:
            with urllib.request.urlopen(self.address, timeout=PATIENCE / 2) as answer:
                body = answer.read()
        except HTTPException as broken:
            raise OSError(f"it broke off: {broken}") from None
        if body != self._body:
            image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
            if image is None:
                raise ValueError("what it answers is not a picture")
            # It wasn't there yet when we asked the last time; or, if that is long ago, it is as old as a picture can be.
            self._body, self._frame = body, Frame(image, max(self._asked, asked - SLOWEST) - LATE)
        self._asked = asked
        return self._frame

    def close(self) -> None:
        pass


class _Stream:
    """A webcam or a stream. A thread of its own keeps reading it, or the pictures would wait in a queue and come out old.

    A picture is a new one only when it differs from the last: some sources go on sending their last picture when they hang, and a hand
    that reaches in would never be seen. After STALE seconds without a new one the source is opened anew. That is also what brings a
    webcam back whose plug was out."""

    def __init__(self, source: str | int) -> None:
        self._source, self._eye = source, _webcam_or_stream(source)
        if not self._eye.isOpened():
            self._eye.release()
            raise OSError("it can't be opened")
        self._frame: Frame | None = None
        self._going = True
        self._thread = threading.Thread(target=self._read, name="camera", daemon=True)
        self._thread.start()

    def newest(self) -> Frame | None:
        return self._frame

    def close(self) -> None:
        self._going = False
        self._thread.join(2.0)

    def _read(self) -> None:
        last, since = np.empty(0), time.perf_counter()
        while self._going:
            there, image = self._eye.read()
            now = time.perf_counter()
            if there and image is not None and not np.array_equal(few := image[::16, ::16], last):       # (the noise alone differs there)
                self._frame, last, since = Frame(image, now - LATE), few.copy(), now
            elif now - since > STALE:
                self._eye.release()
                self._eye, since = _webcam_or_stream(self._source), time.perf_counter()
            else:
                time.sleep(0.01 if there else 0.1)
        self._eye.release()


def _webcam_or_stream(source: str | int) -> cv2.VideoCapture:
    eye = cv2.VideoCapture(source, cv2.CAP_DSHOW) if isinstance(source, int) and sys.platform == "win32" else cv2.VideoCapture(source)
    if isinstance(source, int):
        eye.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG"))                 # else USB is too narrow for large pictures
        eye.set(cv2.CAP_PROP_FRAME_WIDTH, WEBCAM[0])
        eye.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM[1])
    return eye


def _open(source: str | int) -> _Address | _Stream:
    """Whether an address gives one picture or never stops is seen from what it says about itself."""
    if isinstance(source, int) or source.isdigit():
        return _Stream(int(source))
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=PATIENCE / 2) as answer:
            if answer.headers.get_content_maintype() == "image":
                return _Address(source)
    return _Stream(source)


class CameraMap:
    """Pixel <-> desk. A pinhole that may hang crooked: eight numbers for the desk top (so a tilted camera is no problem) and the
    lens's height and the point straight below it for everything that stands higher.

    Its numbers, as they stand in duo.measured.toml under [camera]:

        h        x = (h0 u + h1 v + h2) / w,  z = (h3 u + h4 v + h5) / w,  w = h6 u + h7 v + 1, for pixel (u, v) on the desk top
        height   of the lens over the desk, mm
        below    (u, v) of the point straight under it
    """

    def __init__(self, numbers: Mapping[str, Any]) -> None:
        missing = [k for k in ("h", "height", "below") if k not in numbers]
        if missing:
            raise ConfigError(f"the camera map has no {' and no '.join(missing)}: run `duo calibrate camera`")
        h, self.height, self.below = np.ravel(numbers["h"]).astype(float), float(numbers["height"]), np.ravel(numbers["below"]).astype(float)
        if h.size != 8 or self.below.size != 2 or not np.isfinite([*h, self.height, *self.below]).all() or self.height <= 0:
            raise ConfigError("camera map: h has to be 8 numbers, below 2, and height more than 0")
        self._down = np.append(h, 1.0).reshape(3, 3)
        """pixel -> desk top"""
        self._up = np.linalg.inv(self._down)
        self._foot = _through(self._down, self.below)
        """(2,) the lens's own x and z"""

    @classmethod
    def hanging_straight(cls, scale: float, turn: float, x: float, z: float, u: float, v: float, height: float,
                         mirrored: float = 1.0) -> CameraMap:
        """For a camera that looks straight down: mm a pixel, turn (rad) and shift (mm) of the desk in the picture, and the lens:
        the pixel straight under it and its height. `mirrored`: -1 when the picture is."""
        c, s = scale * cos(turn), scale * sin(turn)
        return cls({"h": [c, -s * mirrored, x, s, c * mirrored, z, 0, 0], "height": height, "below": [u, v]})

    def to_desk(self, uv: np.ndarray, y: np.ndarray | float = 0.0) -> np.ndarray:
        """Pixels (n, 2) on something `y` mm over the desk -> (n, 2) x, z in mm."""
        flat = _through(self._down, np.asarray(uv, float))
        return flat + (self._foot - flat) * (np.asarray(y, float)[..., None] / self.height)

    def to_pixel(self, xz: np.ndarray, y: np.ndarray | float = 0.0) -> np.ndarray:
        """(n, 2) mm at height y -> pixels (n, 2)."""
        k = np.asarray(y, float)[..., None] / self.height
        return _through(self._up, (np.asarray(xz, float) - self._foot * k) / (1 - k))

    def scale(self, y: float = 0.0) -> float:
        """Pixels a millimetre at this height."""
        around = self._foot + np.array([[-50.0, 0.0], [50.0, 0.0], [0.0, -50.0], [0.0, 50.0]])
        uv = self.to_pixel(around, y)
        return float(np.hypot(*(uv[1] - uv[0])) + np.hypot(*(uv[3] - uv[2]))) / 200

    def straight_down(self, xz: np.ndarray) -> np.ndarray:
        """(n, 3) unit vectors from the lens to these desk points: which way the sides of a block show."""
        xz = np.atleast_2d(np.asarray(xz, float))
        way = np.column_stack([xz[:, 0] - self._foot[0], np.full(len(xz), -self.height), xz[:, 1] - self._foot[1]])
        return way / np.linalg.norm(way, axis=1, keepdims=True)


def _through(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points (..., 2) through a plane-to-plane map (3, 3)."""
    out = points @ m[:, :2].T + m[:, 2]
    return out[..., :2] / out[..., 2:]


def arms_in_picture(q: Mapping[str, np.ndarray], config: Config, *, pad: float = 12.0, jaws: Mapping[str, float] | None = None,
                    size: tuple[int, int] | None = None) -> np.ndarray:
    """(h, w) yes or no: where the arms hide the desk, `pad` mm wider than they are. What is in there is not looked at and not
    called gone. This is what lets the eyes work while an arm is still on its way home.

    jaws   mm between the pads, by arm; without it the thumb is taken to be anywhere from closed to half open
    size   (h, w) of the picture; without it 1080 x 1920, or what `camera.search` needs"""
    where, search = CameraMap(config.camera.map), config.camera.search
    h, w = size or (max(SHAPE[0], search[3]), max(SHAPE[1], search[2]))
    small = np.ones((h // 2 + 1, w // 2 + 1), np.uint8)
    points, part, ends = _whole_arm()
    thumb = int(np.argmax(part == shape.PARTS.index("thumb")))
    for name, joints in q.items():
        base = config.arm(name).base
        for n, width in enumerate(OPENINGS if jaws is None else (float(jaws[name]),)):
            turned, at = shape.frames(joints, width)
            first = thumb if n else 0                         # the rest of the arm doesn't care how far the jaws are open
            P = base.to_desk(np.einsum("nij,nj->ni", turned[0][part[first:]], points[first:]) + at[0][part[first:]])
            uv = where.to_pixel(P[:, [0, 2]], P[:, 1]).astype(np.float32) / 2
            for a, b in zip(ends, ends[1:]):
                if a >= first:
                    cv2.fillConvexPoly(small, cv2.convexHull(uv[a - first:b - first]).round().astype(np.int32), 0)
    far = cv2.distanceTransform(small, cv2.DIST_L2, 3)
    wider = (far <= pad * where.scale(150.0) / 2).astype(np.uint8)
    return cv2.resize(wider, (small.shape[1] * 2, small.shape[0] * 2), interpolation=cv2.INTER_NEAREST)[:h, :w] > 0


@lru_cache(maxsize=1)
def _whole_arm() -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Every convex body of an arm in one list: (n, 3) corners, mm, each in the frame of its part; (n,) which of shape.PARTS that is;
    and where in the list each body begins, and the end."""
    bodies = [(k, body) for k, part in enumerate(shape.PARTS) for body in shape.bodies(part)]
    return (np.concatenate([body for _, body in bodies]), np.concatenate([np.full(len(body), k) for k, body in bodies]),
            [0, *np.cumsum([len(body) for _, body in bodies]).tolist()])


def moved_since(a: Frame, b: Frame, config: Config) -> tuple[float, str]:
    """Has somebody pushed the camera or the desk between these two? -> by how many mm, and a sentence about it. (0, "") = no. When nobody can
    say, it is 0 and the sentence says why.

    Points that stand out are followed from one picture to the other, those on the desk and those round it apart from each other. What
    was carried about, blocks and arms, goes its own way; what belongs together moves together, and the larger part of the points has
    the say. Blocks that are all moved at once the same way would look like a pushed desk."""
    where, outline = CameraMap(config.camera.map), np.array(config.desk.outline, float)
    desk = np.zeros(a.image.shape[:2], np.uint8)
    cv2.fillPoly(desk, [where.to_pixel(outline).round().astype(np.int32)], 1)
    was, now = _plain(a.image), _plain(b.image)
    spots = np.vstack([outline.mean(0), outline.mean(0) + 0.5 * (outline - outline.mean(0))])

    def pushed(mask: np.ndarray) -> np.ndarray | None:
        shift = _shift(was, now, mask)
        return None if shift is None else where.to_desk(_through(shift, where.to_pixel(spots))) - spots

    table = pushed(cv2.erode(desk, np.ones((9, 9), np.uint8)))
    if table is None:
        return 0.0, "Too little in these two pictures is the same to say whether the camera or the desk was pushed."
    far = np.linalg.norm(table, axis=1).max()
    if far < PUSHED:
        return 0.0, ""
    room = pushed(1 - cv2.dilate(desk, np.ones((25, 25), np.uint8)))           # when all went the same way it was the camera
    who = "camera or the desk" if room is None else "camera" if np.linalg.norm(table - room, axis=1).max() < 0.5 * far else "desk"
    return float(far), f"The {who} has been pushed by about {far:.0f} mm: run `duo calibrate camera`."


def _plain(image: np.ndarray) -> np.ndarray:
    """(h, w) uint8 in which a lamp that is switched on or off makes little difference: how each place differs from what is round it."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    off = gray - cv2.blur(gray, (31, 31))
    return np.clip(128 + 40 * off / (np.sqrt(np.maximum(cv2.blur(off * off, (31, 31)), 0)) + 4), 0, 255).astype(np.uint8)


def _shift(was: np.ndarray, now: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """(3, 3) how this part of one picture lies in the other: slid, turned and scaled. None when too few points say the same."""
    points = cv2.goodFeaturesToTrack(was, 400, 0.02, 12, mask=mask, blockSize=7)
    if points is None or len(points) < 20:
        return None
    there, found, _ = cv2.calcOpticalFlowPyrLK(was, now, points, None, winSize=(21, 21), maxLevel=3)
    back, again, _ = cv2.calcOpticalFlowPyrLK(now, was, there, None, winSize=(21, 21), maxLevel=3)
    good = (found.ravel() > 0) & (again.ravel() > 0) & (np.linalg.norm((back - points)[:, 0], axis=1) < 0.5)
    if good.sum() < 20:
        return None
    m, agree = cv2.estimateAffinePartial2D(points[good], there[good], method=cv2.RANSAC, ransacReprojThreshold=0.8, maxIters=3000, confidence=0.999)
    return None if m is None or agree.sum() < max(12, 0.2 * good.sum()) else np.vstack([m, [0, 0, 1]])
