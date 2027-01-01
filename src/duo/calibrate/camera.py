"""Where a pixel lies on the desk, and how high the lens hangs: from one look at the desk as it is, and no arm is needed for it.

Everything with straight sides and a known size says something about the camera, so all of it goes into one sum: the desk's own edges,
the markers stuck to it, and every block the eyes find. Nobody has to know where a block lies; that comes out on the way.

    how large a millimetre is     blocks of known size, and the turning holder, if there is one: of all things whose size is known it is
                                  the largest. After a push it is still much as it was
    does it hang crooked          then the desk isn't square in the picture, and a millimetre isn't as large on one side as on the other
    how high does it hang         what stands higher looks larger, and a block that stands alone shows its foot beside its rim. Where
                                  neither is there to be seen, from the lens: it is as long as it was the last time
    where is x = z = 0            from the markers that are stuck to the desk: their places are written down with the rest, so after a
                                  push everything is where it was. The first time, and without markers, from the desk's edges and its
                                  outline as it was typed in
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import cos, degrees, hypot, log, pi, radians, sin
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from scipy.optimize import least_squares

from duo.calibrate import Measured
from duo.calibrate._seen import Seen, look
from duo.calibrate._sum import CENTRE, MARK, WEBCAM, Lens, Solved, solve
from duo.eyes import tags
from duo.eyes._box import PARTS, sides
from duo.eyes.camera import SHAPE, CameraMap, Frame, _through, arms_in_picture
from duo.eyes.look import _together, in_white_light
from duo.world import Thing, height

if TYPE_CHECKING:
    from duo.config import Config
    from duo.duo import Duo

PICTURES, ROUNDS = 9, 3
"""pictures that are laid over each other; and how often everything is looked for again with the better map"""
REACH, NEW_DESK = (40.0, 12.0, 6.0), (90.0, 40.0, 12.0, 6.0)
"""pixels the desk's edges may be off, round by round: when there is a map already, and when there is none"""
FEW = 5
"""blocks, at the least: a millimetre is measured on them"""
GOOD, LONG, HIGH = 0.6, 4.0, 0.1
"""what is good enough: mm left over; mm that half a metre may still be too long or too short; the same of the lens's height, as a share"""


def measure(duo: Duo) -> Measured:
    """From one look at the desk as it is, both arms folded. The more blocks lie about, and the more of the desk's edges can be seen, the
    better; for the lens's height, a few that stand high."""
    camera = duo.camera
    if camera is None:
        from duo.sim.eyes import SimCamera
        camera = SimCamera(duo.world)
    state = duo.body.state()
    return measured(camera.frames(PICTURES), duo.config, state.q, state.jaws)


def measured(frames: Sequence[Frame], config: Config, q: Mapping[str, np.ndarray], jaws: Mapping[str, float]) -> Measured:
    """The same from pictures that have been taken already."""
    (h, w), numbers_ = frames[0].image.shape[:2], config.camera.map
    image, moving = _together([f.image for f in frames], (0, 0, w, h))
    image, _ = in_white_light(image, config.camera.search)
    known = {int(n): (x, z, radians(yaw), its) for n, x, z, yaw, its in numbers_.get("marks", ())}
    before = CameraMap(numbers_) if numbers_ else None
    where = _start(image, config, known, before)
    for reach in REACH if before else NEW_DESK:
        now = _with(config, where)
        seen = look(image, now, where, moving | arms_in_picture(q, now, jaws=jaws, size=(h, w)), reach)
        edges = len(np.unique(seen.edges[:, 0]))
        if reach == NEW_DESK[0] and edges > 2:      # nobody can say yet how large a block looks: the desk alone comes nearer
            where = solve(replace(seen, blocks=[], sides=seen.sides[:0], rim=seen.rim[:0]), where, config).map
            continue
        if len(seen.blocks) < FEW or edges < 2 and len(seen.marks) < 2:
            return Measured("camera", {}, float("nan"), "mm", False, f"there is too little to go by: {edges} straight edges of the desk, {len(seen.marks)} "
                            f"markers stuck to it and {len(seen.blocks)} blocks. Clear the desk's edges, and lay a dozen blocks all over it")
        found = solve(seen, where, config, known=known, before=before)
        where = found.map
    return _told(found, seen, before, config, known)


def fit(pixels: np.ndarray, mm: np.ndarray, heights: np.ndarray, *, weights: np.ndarray | None = None,
        size: tuple[int, int] = SHAPE) -> tuple[dict[str, Any], np.ndarray]:
    """Pixels (n, 2) that lie at (n, 2) mm and (n,) mm high -> the numbers of a CameraMap, and how far each point is off, mm. `size` of the
    picture (h, w). Points that all lie equally high say nothing about the lens's height: then it is what a webcam's usually is."""
    pixels, mm, heights = np.asarray(pixels, float), np.asarray(mm, float), np.asarray(heights, float).reshape(-1, 1)
    flat = cv2.findHomography(pixels, mm)[0] if len(pixels) >= 4 else None
    if flat is None:
        raise ValueError("it takes four points at the least, and not all of them in a line")
    middle, usual = ((size[1] - 1) / 2, (size[0] - 1) / 2), WEBCAM[0] * size[1]
    start = {"h": (flat / flat[2, 2]).ravel()[:8], "height": 1000.0, "below": middle}
    lens = Lens(CameraMap(start | {"height": usual / CameraMap(start).scale()}), size)
    weight = np.ones((len(pixels), 1)) if weights is None else np.asarray(weights, float).reshape(-1, 1)

    def off(q: np.ndarray) -> np.ndarray:
        down, high, foot, *_ = lens.hangs(q)
        desk = _through(down, pixels)
        return desk + (foot - desk) * (heights / high) - mm

    def everything(q: np.ndarray) -> np.ndarray:
        *_, length, centre = lens.hangs(q)
        return np.concatenate([(off(q) * weight).ravel() / MARK, centre / CENTRE, [log(length / usual) / WEBCAM[1]]])

    q = least_squares(everything, np.zeros(9), method="lm", max_nfev=2000).x
    return numbers(lens.map(q)), np.hypot(*off(q).T)


def height_from_sides(images: Sequence[np.ndarray], blocks: Sequence[Thing], config: Config) -> tuple[float, tuple[float, float]]:
    """How high the lens hangs and the pixel straight below it, from how large blocks look and how much of each one's sides is seen. Needs
    no arm, so it can't be fooled by one that is measured wrong. `blocks`: where the eyes have found them, with the map of `config`."""
    before = CameraMap(config.camera.map)
    image, where = _together(list(images), (0, 0, images[0].shape[1], images[0].shape[0]))[0], before
    for _ in range(ROUNDS):
        where = solve(Seen(image.shape[:2], list(blocks), sides(image, where, blocks, config.kinds)), where, config, before=before).map
    return where.height, (float(where.below[0]), float(where.below[1]))


def numbers(where: CameraMap) -> dict[str, Any]:
    """A map as it stands in duo.measured.toml."""
    return {"h": [float(f"{v:.9g}") for v in where._down.ravel()[:8]], "height": round(where.height, 1), "below": [round(float(v), 1) for v in where.below]}


def _with(config: Config, where: CameraMap) -> Config:
    return replace(config, camera=replace(config.camera, map=numbers(where)))


def _start(image: np.ndarray, config: Config, known: Mapping[int, Sequence[float]], before: CameraMap | None) -> CameraMap:
    """Something to begin with: two markers or more whose places are known; or the map there is; or, for a new desk, the part of the picture
    it was said to be in, with the arms at the bottom."""
    (h, w), there = image.shape[:2], {}
    if len(known) >= 2:
        there = {n: corners for n, corners in tags.markers(image, (0, 0, w, h)) if n in known}
    if len(there) >= 2:
        square = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
        mm = [(x, z) + its * square @ np.array([[cos(yaw), sin(yaw)], [-sin(yaw), cos(yaw)]]) for x, z, yaw, its in (known[n] for n in there)]
        flat = fit(np.concatenate(list(there.values())), np.concatenate(mm), np.zeros(4 * len(there)), size=(h, w))[0]
        # The lens is as long as ever, so how high it hangs follows from how large a millimetre is.
        return CameraMap(flat | ({"height": before.height * before.scale() / CameraMap(flat).scale()} if before else {}))
    if before:
        return before
    left, up, right, down = config.camera.search
    low, high = np.min(config.desk.outline, 0), np.max(config.desk.outline, 0)
    scale = float(np.mean((high - low) / (right - left, down - up)))
    x, z = (low + high) / 2 - scale * np.array([left + right, up + down]) / 2
    return CameraMap({"h": [scale, 0, x, 0, scale, z, 0, 0], "height": WEBCAM[0] * w * scale, "below": [(w - 1) / 2, (h - 1) / 2]})


def _told(found: Solved, seen: Seen, before: CameraMap | None, config: Config, known: Mapping[int, Sequence[float]]) -> Measured:
    """The result, in numbers and in words."""
    left_over = float(np.sqrt((np.concatenate(list(found.off.values())) ** 2).mean()))
    values: dict[str, Any] = numbers(found.map)
    values["marks"] = [[n, round(x, 2), round(z, 2), round(degrees(yaw), 2), round(its, 2)] for n, (x, z, yaw, its) in sorted(found.marks.items())]
    values |= {f"kinds.{kind}": {"tag_turn": round(turn, 2)} for kind, turn in _marker_turns(found, seen, config).items()}
    edges, corners = np.flatnonzero(np.isfinite(found.desk)), np.array(config.desk.outline, float)
    words = [f"{len(edges)} straight edges of the desk, {len(seen.marks)} markers stuck to it and {len(seen.blocks)} blocks, "
             f"off by {left_over:.2f} mm on average. The lens hangs {found.map.height:.0f} mm up, give or take {found.unsure['height']:.0f}"]
    if before:
        moved = np.hypot(*(found.map.to_desk(before.to_pixel(corners)) - corners).T)
        words.append(f"Against the old map the corners of the desk lie {moved.min():.1f} to {moved.max():.1f} mm elsewhere")
    for n in (n for n in known if n in seen.marks):
        x, z, *_ = known[n]
        words.append(f"Marker {n} is {hypot(*(found.map.to_desk(seen.marks[n]).mean(0) - (x, z))):.1f} mm from where it was")
    if np.abs(found.desk[edges]).max(initial=0.0) > 3:
        words.append("The desk's edges lie " + ", ".join(f"{v:+.0f}" for v in found.desk[edges]) + " mm farther out than desk.outline says")
    good = left_over < GOOD and found.unsure["scale"] < LONG and found.unsure["height"] < HIGH * found.map.height
    if not good:
        words.append("That is not good enough: clear the desk's edges, and lay more blocks all over the desk, some on top of each other")
    return Measured("camera", values, left_over, "mm", bool(good), ". ".join(words))


def _marker_turns(found: Solved, seen: Seen, config: Config) -> dict[str, float]:
    """kind -> how crooked its marker is printed or glued on, degrees: how it points against the block's own sides."""
    turns = defaultdict(list)
    for t, lines in zip(found.blocks, seen.sides, strict=True):
        kind = config.kinds[t.kind]
        if t.name not in seen.tagged or kind.round or (lines[:, 2].reshape(4, PARTS) > 0.3).all(1).sum() < 2:
            continue
        points = tags.turn(found.map.to_desk(seen.tagged[t.name], t.foot + height(kind, t.up)))
        turns[t.kind].append((points - t.yaw - kind.tag_turn + pi / 4) % (pi / 2) - pi / 4)        # the side it is on is square
    return {kind: degrees(config.kinds[kind].tag_turn + float(np.mean(its))) for kind, its in turns.items()}
