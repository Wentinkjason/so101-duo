"""What a look found, as one picture a person understands, as a list, and the command that makes both.

    python -m duo.eyes.look OUT.jpg                 what the camera sees now
    python -m duo.eyes.look PICTURE.jpg OUT.jpg     a picture from a file

    --config FILE     another duo.toml
    --repeat N        look N times and say how far the answers lie apart
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Collection, Sequence
from math import cos, degrees, pi, sin
from pathlib import Path
from time import perf_counter, sleep

import cv2
import numpy as np

from duo.config import load
from duo.errors import DuoError
from duo.eyes import NOT_SEEN
from duo.eyes.camera import Camera, CameraMap, Frame
from duo.world import NAMELESS, Desk, Kind, Solid, Thing, corners, height, turned

LOG, BLOCK, HOLDER, DOUBT, BEHIND, INK = (0, 140, 255), (225, 130, 20), (190, 70, 160), (50, 50, 235), (150, 150, 150), (35, 35, 35)
"""blue green red"""
FONT = cv2.FONT_HERSHEY_SIMPLEX
LIES = {"flat": "", "edge": "on edge", "end": "on end"}


def draw(image: np.ndarray, where: CameraMap, desk: Desk, hidden: Collection[str] = (), search: tuple[int, int, int, int] | None = None,
         *, doubts: Sequence[str] = (), times: int = 2) -> np.ndarray:
    """The searched part of the picture, `times` as large: each thing with its outline, top and foot, and its name. Solid lines are
    seen, broken ones are doubtful (red) or behind an arm (gray). `doubts`: what the whole look is less good for, said above it."""
    left, up, right, down = search or (0, 0, image.shape[1], image.shape[0])
    out = cv2.resize(image[up:down, left:right], None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC)
    kinds = {k.name: k for k in desk.kinds}

    def spot(xz: np.ndarray, y: float) -> np.ndarray:
        return (where.to_pixel(xz, y) - (left, up) + 0.5) * times - 0.5

    for s in desk.fixed:
        rim = _outline(s)
        if s.name.startswith(NAMELESS):        # nobody knows how high it stands
            _lines(out, spot(rim, 0.0), DOUBT, 2, True)
        elif s.foot + s.high < 0.8 * where.height:
            _lines(out, spot(rim, s.foot), HOLDER, 1, False)
            _lines(out, spot(rim, s.foot + s.high), HOLDER, 2, False)
    labels = []
    for t in sorted(desk.things, key=lambda t: t.foot):
        kind = kinds[t.kind]
        colour = BEHIND if t.name in hidden else DOUBT if t.sure < 0.5 else LOG if kind.tag is None and not kind.round else BLOCK
        broken, rim = t.name in hidden or t.sure < 0.5, _outline(t, kind)
        top, foot = spot(rim, t.foot + height(kind, t.up)), spot(rim, t.foot)
        _lines(out, foot, colour, 1, broken)
        if len(rim) == 4:
            for a, b in zip(top, foot, strict=True):
                cv2.line(out, *np.round([a, b]).astype(int), colour, 1, cv2.LINE_AA)
        _lines(out, top, colour, 2, broken)
        labels.append((top.mean(0), t.name, _remark(t, hidden), colour))
    nameless = {s.name: s for s in desk.fixed if s.name.startswith(NAMELESS)}
    labels += [(spot(np.array([[s.x, s.z]]), 0.0)[0], name, "", DOUBT) for name, s in nameless.items()]
    labels += [(spot(np.array([[s.x, s.z]]), s.high)[0], s.name, "", HOLDER) for s in desk.fixed if s.name not in nameless and s.foot + s.high < 0.8 * where.height]
    _names(out, labels)
    _ruler(out, lambda x, z: spot(np.array([[x, z]]), 0.0)[0], where.to_desk(np.array([[left, up], [right, down]])))
    return np.vstack([_bar(out.shape[1], [(summary(desk, hidden), INK)], 0.8), *(_bar(out.shape[1], [(text, DOUBT)], 0.6) for text in doubts), out,
                      _bar(out.shape[1], [("a log", LOG), ("another block", BLOCK), ("never moves", HOLDER), ("broken line: not sure, go round it", DOUBT),
                                          ("broken line: behind an arm, kept from before", BEHIND), ("numbers at the rim: x and z, mm", INK)], 0.6),
                      _bar(out.shape[1], [(f"not seen at all: {NOT_SEEN}", DOUBT)], 0.6)])


def summary(desk: Desk, hidden: Collection[str] = ()) -> str:
    """What is there, in one line."""
    many = Counter(t.kind for t in desk.things)
    words = [f"{n} x {kind}" for kind, n in many.most_common()] + list(dict.fromkeys(s.name for s in desk.fixed))
    doubts = sum(t.sure < 0.5 and t.name not in hidden for t in desk.things)
    return (", ".join(words) or "nothing") + (f".  Not sure: {doubts}" if doubts else "") + (f".  Behind an arm: {len(hidden)}" if hidden else "")


def table(desk: Desk, hidden: Collection[str] = ()) -> str:
    """One line a thing: where it is, how it is turned, how high it stands, which side is up, how sure that is."""
    lines = [f"{'':12}{'x':>8}{'z':>8}{'turn':>8}{'foot':>7}  {'up':6}{'sure':>5}"]
    for t in sorted(desk.things, key=lambda t: (t.kind, t.x)):
        lines.append(f"{t.name:12}{t.x:8.1f}{t.z:8.1f}{degrees(t.yaw):8.1f}{t.foot:7.0f}  {t.up:6}{t.sure:5.2f}{'  behind an arm' if t.name in hidden else ''}  {t.height_in_words}".rstrip())
    lines += [f"{s.name:12}{s.x:8.1f}{s.z:8.1f}{degrees(s.yaw):8.1f}{s.foot:7.0f}  {'go round it' if s.name.startswith(NAMELESS) else 'never moves'}" for s in desk.fixed]
    return "\n".join(lines)


def _outline(t: Thing | Solid, kind: Kind | None = None) -> np.ndarray:
    """(n, 2) its rim on the desk, mm."""
    if kind is not None and not (kind.round and t.up == "flat"):
        return corners(kind, t)
    long, wide = (kind.size[0], kind.size[0]) if kind is not None else (t.long, t.long if t.round else t.wide)
    if kind is not None or t.round:
        return np.array([(t.x + long / 2 * cos(a), t.z + long / 2 * sin(a)) for a in np.linspace(0, 2 * pi, 48, endpoint=False)])
    return corners(Kind("", (long, wide, 1.0)), Thing("", "", t.x, t.z, t.yaw))


def _remark(t: Thing, hidden: Collection[str]) -> str:
    words = [LIES[t.up], (f"{t.foot:.0f} mm up at the most, likely {t.foot_guess[0]:.0f}" if t.height_in_words else f"{t.foot:.0f} mm up") if t.foot >= 3 else "", "behind an arm" if t.name in hidden else "not sure" if t.sure < 0.5 else ""]
    return ", ".join(w for w in words if w)


def _lines(out: np.ndarray, rim: np.ndarray, colour: tuple[int, int, int], thick: int, broken: bool) -> None:
    """A closed outline, solid or in dashes."""
    if not broken:
        cv2.polylines(out, [np.round(rim * 16).astype(np.int32)], True, colour, thick, cv2.LINE_AA, 4)
        return
    for a, b in zip(rim, np.roll(rim, -1, 0), strict=True):
        n = max(1, round(float(np.hypot(*(b - a))) / 16))
        for k in range(n):
            p, q = a + (b - a) * k / n, a + (b - a) * (k + 0.6) / n
            cv2.line(out, *np.round([p, q]).astype(int), colour, thick, cv2.LINE_AA)


def _names(out: np.ndarray, labels: Sequence[tuple[np.ndarray, str, str, tuple[int, int, int]]]) -> None:
    """Every name beside its thing and none on top of another: in its middle if there is room, else as near as possible, with a line
    to it."""
    placed: list[tuple[float, float, float, float]] = []
    around = [(0.0, 0.0), *((r * cos(a), r * sin(a) * 0.7) for r in range(28, 260, 16) for a in np.arange(0, 2 * pi, pi / 8))]
    for middle, name, remark, colour in labels:
        (w1, h1), _ = cv2.getTextSize(name, FONT, 0.55, 1)
        (w2, h2), _ = cv2.getTextSize(remark, FONT, 0.42, 1) if remark else ((0, -4), 0)
        w, h = max(w1, w2) + 10, h1 + h2 + 14
        for du, dv in around:
            u, v = middle[0] + du - w / 2, middle[1] + dv - h / 2
            if (u > 2 and v > 2 and u + w < out.shape[1] - 2 and v + h < out.shape[0] - 2
                    and all(u + w < a or u > c or v + h < b or v > d for a, b, c, d in placed)):
                break
        placed.append((u - 2, v - 2, u + w + 2, v + h + 2))
        if du or dv:
            cv2.line(out, *np.round([middle, (u + w / 2, v + h / 2)]).astype(int), colour, 1, cv2.LINE_AA)
        a, b = (int(u), int(v)), (int(u + w), int(v + h))
        cv2.rectangle(out, a, b, (255, 255, 255), -1)
        cv2.rectangle(out, a, b, colour, 1, cv2.LINE_AA)
        cv2.putText(out, name, (int(u + (w - w1) / 2), int(v + 5 + h1)), FONT, 0.55, INK, 1, cv2.LINE_AA)
        if remark:
            cv2.putText(out, remark, (int(u + (w - w2) / 2), int(v + h - 5)), FONT, 0.42, INK, 1, cv2.LINE_AA)


def _ruler(out: np.ndarray, spot, ends: np.ndarray) -> None:
    """Every 100 mm a tick at the rim of the picture."""
    (x0, z0), (x1, z1) = ends.min(0), ends.max(0)
    for x in range(int(np.ceil(x0 / 100)) * 100, int(x1) + 1, 100):
        u = int(spot(x, z0)[0])
        _tick(out, (u, 0), (u, 12), f"{x}", (u + 5, 16))
    for z in range(int(np.ceil(z0 / 100)) * 100, int(z1) + 1, 100):
        v = int(spot(x0, z)[1])
        _tick(out, (0, v), (12, v), f"{z}", (16, v + 5))


def _tick(out: np.ndarray, a: tuple[int, int], b: tuple[int, int], text: str, at: tuple[int, int]) -> None:
    """Dark with a bright rim, so that it can be read on any ground."""
    for colour, more in (((255, 255, 255), 2), (INK, 0)):
        cv2.line(out, a, b, colour, 2 + more)
        cv2.putText(out, text, at, FONT, 0.5, colour, 1 + more, cv2.LINE_AA)


def _bar(wide: int, texts: Sequence[tuple[str, tuple[int, int, int]]], size: float) -> np.ndarray:
    """A white strip with these texts, each behind a dot of its colour."""
    bar, at = np.full((int(56 * size), wide, 3), 255, np.uint8), 14
    for text, colour in texts:
        cv2.circle(bar, (at + 6, bar.shape[0] // 2), 6, colour, -1, cv2.LINE_AA)
        cv2.putText(bar, text, (at + 20, int(bar.shape[0] / 2 + 10 * size)), FONT, size, INK, 1, cv2.LINE_AA)
        at += cv2.getTextSize(text, FONT, size, 1)[0][0] + 50
    return bar


class Picture:
    """Same calls as camera.Camera, for a picture from a file."""

    def __init__(self, path: str | Path) -> None:
        self._image = cv2.imread(str(path))
        if self._image is None:
            raise OSError(f"there is no picture at {path}")

    def frame(self, *, after: float | None = None) -> Frame:
        return Frame(self._image, perf_counter())

    def frames(self, n: int, *, gap: float = 0.05, after: float | None = None) -> list[Frame]:
        return [self.frame()]

    def close(self) -> None:
        pass


def main(argv: Sequence[str] | None = None) -> int:
    from duo.eyes.look import Eyes
    from duo.eyes.look import draw as draw_look

    parser = argparse.ArgumentParser(prog="python -m duo.eyes.look", description=(__doc__ or "").split("\n")[0])
    parser.add_argument("files", nargs="+", metavar="[PICTURE] OUT", help="a picture, or nothing for what the camera sees now; and where to draw")
    parser.add_argument("--config", help="another duo.toml")
    parser.add_argument("--repeat", type=int, default=1, metavar="N", help="look N times and say how far the answers lie apart")
    a = parser.parse_args(argv)
    if len(a.files) > 2:
        parser.error("one picture at most, and one file to draw into")
    try:
        config = load(a.config)
        camera = Picture(a.files[0]) if len(a.files) == 2 else Camera(config.camera)
        eyes = Eyes(camera, config)
        eyes.look(frames=1)                       # the first look of a process also loads the compiled parts: not its speed
        looks = []
        for _ in range(max(1, a.repeat)):
            looks.append(eyes.look(looks[0].desk if looks else None))
            sleep(0.2 if a.repeat > 1 else 0.0)
        camera.close()
        found = looks[-1]
        draw_look(found, config, a.files[-1])
    except (DuoError, OSError, ValueError) as why:
        print(why, file=sys.stderr)
        return 1
    print(table(found.desk, found.hidden))
    print(f"{summary(found.desk, found.hidden)}.  {len(found.frames)} pictures, {1000 * found.seconds:.0f} ms from the last one to this list")
    print(*found.doubts, sep="\n", end="\n" if found.doubts else "")
    if a.repeat > 1:
        print(apart([look.desk for look in looks]))
    return 0


def apart(desks: Sequence[Desk]) -> str:
    """How far several looks at the same desk lie apart, in words."""
    kinds = {k.name: k for d in desks for k in d.kinds}
    names = [{t.name for t in d.things} for d in desks]
    always, sometimes = set.intersection(*names), set.union(*names) - set.intersection(*names)
    far, turn = {}, {}
    for name in always:
        seen = [d.find(name) for d in desks]
        middle = np.median([(t.x, t.z, t.foot) for t in seen], 0)
        far[name] = max(float(np.linalg.norm(np.array([t.x, t.z, t.foot]) - middle)) for t in seen)
        turn[name] = max(degrees(turned(seen[0], t, kinds[seen[0].kind])) for t in seen)
    if not always:
        return f"{len(desks)} looks have nothing in common"
    most, crooked = max(far, key=far.__getitem__), max(turn, key=turn.__getitem__)
    some = f"{len(sometimes)} only in some" + (f" ({', '.join(sorted(sometimes))})" if sometimes else "")
    return (f"{len(desks)} looks: {len(always)} things in every one, {some}. "
            f"At most {far[most]:.2f} mm ({most}) and {turn[crooked]:.2f} degrees ({crooked}) apart")
