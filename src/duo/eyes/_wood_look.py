"""What the eyes for wood found, drawn into the picture, and the command that does it.

    python -m duo.eyes.wood look OUT.jpg                                 with the camera and the map of duo.toml
    python -m duo.eyes.wood look PICTURE.jpg OUT.jpg                     a picture from a file
    python -m duo.eyes.wood look http://ADDRESS/picture OUT.jpg          an address that answers with one picture; or a webcam's number

    --config FILE      another duo.toml
    --map FILE         the camera map from a file by itself, .toml or .json: h, height and below as in duo.measured.toml (also under
                       [camera]), or p = the eight numbers of a camera that hangs straight: mm a pixel, turn, x, z, u, v, height, mirrored
    --search L,T,R,B   the part of the picture the desk is in, pixels

Prints one line a log. In the picture: orange = lies flat, green = on its edge, thin and red = not sure.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import tomllib
import urllib.request
from collections.abc import Sequence
from math import degrees
from pathlib import Path

import cv2
import numpy as np

from duo.config import load
from duo.errors import DuoError
from duo.eyes.camera import CameraMap
from duo.eyes.wood import LOG, Seen, seen
from duo.world import Kind, corners, height

FLAT, EDGE, DOUBT, INK = (0, 150, 255), (60, 190, 60), (60, 60, 230), (30, 30, 30)
"""blue green red"""


def draw(image: np.ndarray, where: CameraMap, logs: Sequence[Seen], kind: Kind = LOG, search: tuple[int, int, int, int] | None = None,
         *, times: int = 2) -> np.ndarray:
    """The searched part of the picture, `times` as large, with every log's outline, number and foot in it."""
    left, up, right, down = search or (0, 0, image.shape[1], image.shape[0])
    out = cv2.resize(image[up:down, left:right], None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC)

    def spot(uv: np.ndarray) -> np.ndarray:
        """Sixteenths of a pixel, as OpenCV wants them."""
        return np.round(((np.asarray(uv) - (left, up) + 0.5) * times - 0.5) * 16).astype(np.int32)

    for s in sorted(logs, key=lambda s: s.thing.foot):
        t, colour = s.thing, DOUBT if s.thing.sure < 0.5 else EDGE if s.thing.up == "edge" else FLAT
        rim = spot(where.to_pixel(corners(kind, t), t.foot + height(kind, t.up)))
        foot = spot(where.to_pixel(corners(kind, t), t.foot))
        for a, b in zip(rim, foot, strict=True):
            cv2.line(out, a, b, colour, 1, cv2.LINE_AA, 4)
        cv2.polylines(out, [foot], True, colour, 1, cv2.LINE_AA, 4)
        cv2.polylines(out, [rim], True, colour, 1 if t.sure < 0.5 else 2, cv2.LINE_AA, 4)
    for s in logs:
        t = s.thing
        u, v = spot(where.to_pixel(np.array([[t.x, t.z]]), t.foot + height(kind, t.up)))[0] // 16
        text = f"{t.name.removeprefix(kind.name).strip()}: {t.foot:.0f}{'' if t.sure >= 0.5 else '?'}"
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.rectangle(out, (u - w // 2 - 3, v - h // 2 - 4), (u + w // 2 + 3, v + h // 2 + 3), (255, 255, 255), -1)
        cv2.putText(out, text, (u - w // 2, v + h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, INK, 1, cv2.LINE_AA)
    legend = np.full((30, out.shape[1], 3), 255, np.uint8)
    at = 10
    for text, colour in (("number: foot in mm", INK), ("lies flat", FLAT), ("on its edge", EDGE), ("not sure", DOUBT)):
        cv2.putText(legend, text, (at, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        at += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 26
    return np.vstack([out, legend])


def table(logs: Sequence[Seen]) -> str:
    """One line a log: where it lies, how sure that is, what it lies on and what lies on it, and what is doubtful."""
    lines = [f"{'':8}{'x':>7}{'z':>7}{'turn':>7}{'foot':>6}  up    sure  lies on        carries        doubts"]
    for s in logs:
        t = s.thing
        lines.append(f"{t.name:8}{t.x:7.1f}{t.z:7.1f}{degrees(t.yaw):7.1f}{t.foot:6.0f}  {t.up:5}{t.sure:5.2f}  "
                     f"{', '.join(s.rests_on) or '-':14} {', '.join(s.carries) or '-':14} {s.why}".rstrip())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m duo.eyes.wood", description=(__doc__ or "").split("\n")[0])
    look = parser.add_subparsers(dest="what", required=True).add_parser("look", help="draw what is found")
    look.add_argument("files", nargs="+", metavar="[PICTURE] OUT", help="a picture, an address or a webcam's number; and where to draw")
    look.add_argument("--config", help="another duo.toml")
    look.add_argument("--map", help="the camera map from a file by itself")
    look.add_argument("--search", type=lambda s: tuple(int(v) for v in s.split(",")), help="left,top,right,bottom of the desk, pixels")
    a = parser.parse_args(argv)
    if len(a.files) > 2 or a.search and len(a.search) != 4:
        look.error("one picture, one file to draw into, and four numbers for --search")
    try:
        where, search, source = _desk(a.map, a.config, needs_source=len(a.files) == 1)
        source, search = a.files[0] if len(a.files) == 2 else source, a.search or search
        image = picture(source)
        seen(image, where, LOG, search)         # the first look of a process also loads the compiled parts: not its speed
        begun = time.perf_counter()
        logs = seen(image, where, LOG, search)
        took = time.perf_counter() - begun
    except (DuoError, OSError, ValueError) as why:
        print(why, file=sys.stderr)
        return 1
    print(table(logs))
    print(f"{len(logs)} logs, {sum(s.thing.sure < 0.5 for s in logs)} of them not sure, in {1000 * took:.0f} ms")
    if not cv2.imwrite(a.files[-1], draw(image, where, logs, LOG, search)):
        print(f"{a.files[-1]} can't be written", file=sys.stderr)
        return 1
    return 0


def picture(source: str | int) -> np.ndarray:
    """One picture from a file, from an address that answers with one, or from a webcam."""
    if str(source).isdigit():
        eye = cv2.VideoCapture(int(source))
        image = eye.read()[1]
        eye.release()
    elif "://" in str(source):
        with urllib.request.urlopen(str(source), timeout=5) as answer:
            image = cv2.imdecode(np.frombuffer(answer.read(), np.uint8), cv2.IMREAD_COLOR)
    else:
        image = cv2.imread(str(source))
    if image is None:
        raise OSError(f"there is no picture at {source}")
    return image


def _desk(map_file: str | None, config: str | None, *, needs_source: bool) -> tuple[CameraMap, tuple[int, int, int, int] | None, str | int]:
    """-> the camera map, the part of the picture to search, and where pictures come from."""
    if map_file is None:
        camera = load(config).camera
        return CameraMap(camera.map), camera.search, camera.source
    text = Path(map_file).read_text(encoding="utf-8")
    numbers = tomllib.loads(text) if map_file.endswith(".toml") else json.loads(text)
    numbers = numbers.get("camera", numbers)
    if needs_source and "source" not in numbers:
        raise ValueError("with --map alone there is no camera to ask: give a picture or an address too")
    where = CameraMap.hanging_straight(*numbers["p"]) if "p" in numbers and "h" not in numbers else CameraMap(numbers)
    return where, tuple(numbers["search"]) if "search" in numbers else None, numbers.get("source", "")
