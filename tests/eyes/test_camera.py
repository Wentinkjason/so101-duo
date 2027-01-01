"""Getting pictures: from an address that answers with one, from a stream, and not from one that is stuck."""
from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import pytest

from duo.config import Config
from duo.errors import ConfigError, NotSeen
from duo.eyes import camera as eyes_camera
from duo.eyes.camera import Camera, CameraMap, Frame, moved_since

from .wood_labels import Picture, pictures


class Service:
    """A camera on the net: a new picture every `every` seconds, each with its number in its brightness."""

    def __init__(self, every: float = 0.05, size: tuple[int, int] = (920, 1730)) -> None:
        self.every, self.size, self.began, self.stuck = every, size, time.perf_counter(), False
        self.down = False
        service = self

        class Answer(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if service.down:
                    self.send_error(503)
                    return
                body = service.picture()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Answer)
        self.address = f"http://127.0.0.1:{self.server.server_port}/picture"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def number(self) -> int:
        return 0 if self.stuck else int((time.perf_counter() - self.began) / self.every) % 250

    def picture(self) -> bytes:
        return cv2.imencode(".png", np.full((*self.size, 3), self.number(), np.uint8))[1].tobytes()


@pytest.fixture
def service() -> Iterator[Service]:
    it = Service()
    yield it
    it.server.shutdown()


def camera(config: Config, service: Service) -> Camera:
    return Camera(replace(config.camera, source=service.address))


def test_pictures_are_different_ones_and_none_is_older_than_it_says(config: Config, service: Service) -> None:
    eye = camera(config, service)
    frames = eye.frames(4, gap=0.02)
    shown = [int(f.image[0, 0, 0]) for f in frames]
    assert len(set(shown)) == 4 and all(b.t >= a.t + 0.02 for a, b in zip(frames, frames[1:]))
    for f, number in zip(frames, shown):
        assert f.t < service.began + (number + 1) * service.every      # it can have been taken then, and not later than it was replaced
    now = time.perf_counter()
    later = eye.frame(after=now)
    assert later.t > now and service.began + (int(later.image[0, 0, 0]) + 1) * service.every > now
    eye.close()


def test_a_camera_that_shows_the_same_picture_for_ever_is_not_believed(config: Config, service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(eyes_camera, "PATIENCE", 0.3)
    monkeypatch.setattr(eyes_camera, "STALE", 0.5)
    service.stuck = True
    eye = camera(config, service)
    assert eye.frame().image.shape == (920, 1730, 3)
    with pytest.raises(NotSeen, match="nothing new"):
        eye.frames(2)
    time.sleep(0.5)
    with pytest.raises(NotSeen, match="nothing new"):
        eye.frame()
    service.stuck = False
    assert eye.frame().t > 0                      # it works again: so do we


def test_a_camera_that_comes_up_late_is_waited_for(config: Config, service: Service, monkeypatch: pytest.MonkeyPatch) -> None:
    service.down = True
    eye = camera(config, service)
    threading.Timer(0.3, lambda: setattr(service, "down", False)).start()
    assert eye.frame().image.shape == (920, 1730, 3)
    service.down = True
    monkeypatch.setattr(eyes_camera, "PATIENCE", 0.2)
    with pytest.raises(NotSeen, match="503"):
        eye.frame(after=time.perf_counter() + 1)


class Webcam:
    """Many pictures a second, each with its number in it."""

    size = 920, 1730

    def __init__(self, *args: object) -> None:
        self.n = 0

    def isOpened(self) -> bool:
        return True

    def set(self, *args: object) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        time.sleep(0.01)
        self.n += 1
        return True, np.full((*self.size, 3), self.n % 250, np.uint8)

    def release(self) -> None:
        pass


def test_a_picture_that_is_too_small_for_the_map_is_said_to_be(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every time it is asked, and by a webcam too, which has no picture yet when it is asked first."""
    small = Service(size=(480, 640))
    monkeypatch.setattr(cv2, "VideoCapture", type("Small", (Webcam,), {"size": (480, 640)}))
    for eye in (camera(config, small), Camera(replace(config.camera, source=0))):
        for _ in range(2):
            with pytest.raises(ConfigError, match="only 640 x 480"):
                eye.frame()
        eye.close()
    small.server.shutdown()


def test_a_webcam_gives_its_newest_picture_and_not_one_that_waited(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", Webcam)
    eye = Camera(replace(config.camera, source=0))
    first = eye.frame()
    time.sleep(0.2)
    now = time.perf_counter()
    assert eye.frame().image[0, 0, 0] > first.image[0, 0, 0] + 5
    assert eye.frame(after=now).t > now
    assert len({int(f.image[0, 0, 0]) for f in eye.frames(3, gap=0.02)}) == 3
    eye.close()


@pytest.mark.parametrize("how", ["it goes on sending its last picture", "its plug is out"])
def test_a_webcam_that_says_nothing_new_is_not_believed_and_comes_back(config: Config, monkeypatch: pytest.MonkeyPatch, how: str) -> None:
    """A hand that reaches in now would never be seen. When it is opened anew it works again."""
    opened, wrong = [], [False]

    class Webcam:
        def __init__(self, *args: object) -> None:
            opened.append(self)
            self.n, self.hangs = 0, False

        def isOpened(self) -> bool:
            return True

        def set(self, *args: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            time.sleep(0.01)
            self.hangs = self.hangs or wrong[0]
            self.n += not self.hangs
            return (False, None) if self.hangs and "plug" in how else (True, np.full((920, 1730, 3), self.n % 250, np.uint8))

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Webcam)
    monkeypatch.setattr(eyes_camera, "PATIENCE", 0.3)
    monkeypatch.setattr(eyes_camera, "STALE", 0.6)
    eye = Camera(replace(config.camera, source=0))
    eye.frames(2)
    wrong[0] = True
    time.sleep(0.05)
    with pytest.raises(NotSeen, match="nothing new"):
        eye.frame(after=time.perf_counter())
    wrong[0] = False
    time.sleep(0.5)
    assert eye.frames(2) and len(opened) == 2
    eye.close()


# ------------------------------------------------------------------ was it pushed?
AROUND = 150
"""pixels of made-up room round a real picture of a desk"""


def in_a_room(picture: Picture, config: Config) -> tuple[np.ndarray, Config]:
    """The desk, and round it things that stand on the floor."""
    random, (h, w) = np.random.default_rng(3), picture.image.shape[:2]
    room = np.full((h + 2 * AROUND, w + 2 * AROUND, 3), 70, np.uint8)
    for _ in range(260):
        u, v, a, b = random.integers(0, (w + 2 * AROUND, h + 2 * AROUND, 60, 60)).tolist()
        cv2.rectangle(room, (u, v), (u + a + 8, v + b + 8), random.integers(30, 200, 3).tolist(), -1)
    room[AROUND:-AROUND, AROUND:-AROUND] = picture.image
    pixel, corner = np.array([[1, 0, -AROUND], [0, 1, -AROUND], [0, 0, 1.0]]), np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    down = picture.where._down @ pixel
    where = {"h": (down / down[2, 2]).ravel()[:8].tolist(), "height": picture.where.height, "below": (picture.where.below + AROUND).tolist()}
    return room, replace(config, camera=replace(config.camera, map=where),
                         desk=replace(config.desk, outline=tuple(map(tuple, CameraMap(where).to_desk(corner + AROUND).tolist()))))


def pushed(image: np.ndarray, right: float, down: float, turn: float = 0.0) -> np.ndarray:
    m = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), turn, 1.0)
    m[:, 2] += right, down
    return cv2.warpAffine(image, m, (image.shape[1], image.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def test_a_push_is_noticed_and_said_to_be_the_camera_or_the_desk(config: Config) -> None:
    """Between two real pictures of one evening, with other logs on the desk in each."""
    first, second = (p for p in pictures("tune") if p.file in ("1231_161918.jpg", "1231_163500.jpg"))
    (before, desk), (now, _) = in_a_room(first, config), in_a_room(second, config)
    a, inside = Frame(before, 0.0), np.s_[AROUND:-AROUND, AROUND:-AROUND]

    def said(image: np.ndarray) -> str:
        mm, words = moved_since(a, Frame(image, 1.0), desk)
        assert (mm > 0) == ("pushed by" in words)
        return words

    assert said(now) == ""
    assert said(pushed(now, 0.5, -0.6)) == ""
    assert said(cv2.convertScaleAbs(now, alpha=0.6, beta=8)) == ""          # somebody switched a lamp off
    assert "camera" in said(pushed(now, 4, 1)) and "4 mm" in said(pushed(now, 4, 1))
    assert "camera" in said(pushed(now, 0, 0, 0.5))
    desk_only = now.copy()
    desk_only[inside] = pushed(now[inside].copy(), 3, -2)
    assert "desk" in said(desk_only) and "camera has" not in said(desk_only)
    hand = now.copy()
    hand[250:650, 350:800] = (90, 120, 170)
    assert said(hand) == ""
    assert "Too little" in said(np.full_like(now, 90))                      # nothing to see is not the same as nothing moved
