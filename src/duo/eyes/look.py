"""All the eyes together: this is what everybody calls to know what is on the desk.

    python -m duo.eyes.look OUT.jpg [--config duo.toml]                 what the camera sees now, as a list and as a picture
    python -m duo.eyes.look PICTURE.jpg OUT.jpg [--config duo.toml]     the same for a picture from a file

A look takes a few pictures and lays them over each other, which takes the camera's noise out. What has moved between them, a hand or
an arm, isn't believed, and what the arms are in front of isn't looked at. What is done with the rest is in _scene.py.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from math import radians
from time import perf_counter

import cv2
import numpy as np

from duo.config import Config
from duo.errors import NotSafe
from duo.eyes import _drawn, tags
from duo.eyes._box import lay
from duo.eyes._scene import ROUND_IT, THERE, Scene, is_there, spots_on
from duo.eyes.camera import Camera, CameraMap, Frame, arms_in_picture, moved_since
from duo.motion import State
from duo.record import save_picture
from duo.world import Desk, Thing, height

CELL = 8
"""pixels: pictures are compared in squares this large, or the camera's noise would look like something moving"""
SHADES, MANY, ROUND = 12.0, 25.0, 11
"""a square that changes by more shades than the first against the squares round it (so many each way), or than the second by itself, has
something moving in it. Light from a lamp or a television set that flickers falls on whole parts of the desk at once"""
RED, YELLOW = (-8, 16), (-12, 30)
"""how red and how yellow a desk can look under white light (CIELAB, 0 is grey). Outside of that it is the light that has the colour"""
FAINTEST, STRONGEST = 20.0, 3.0
"""what has to be left of the faintest of the three colours, 0 to 255, and how much it may be turned up; else nobody can tell wood from
anything else in that light"""
CLOSE, WIDER = 4.0, 12.0
"""mm round the arms: nothing is looked for within the first, and what is missed within the second the arm may have hidden"""

HOME = np.radians(8.0)
"""rad: arms that are nearer than this to their folded pose are out of the picture's way"""
EVERY, TOO_FAR = 10.0, 4.0
"""seconds from one comparison with the very first picture to the next: it takes as long as a look. And mm: a camera that was pushed by less
still leads a hand to the right log"""


@dataclass(frozen=True)
class Look:
    """One look: what was seen and in which pictures."""

    desk: Desk
    frames: tuple[Frame, ...]
    hidden: tuple[str, ...]
    """things an arm was in front of: taken over from before, not seen"""
    seconds: float
    """from the last picture to the desk"""
    doubts: tuple[str, ...] = ()
    """what this look is less good for than others, in words; () = nothing"""


class Eyes:
    """Turns pictures into a Desk."""

    def __init__(self, camera: Camera, config: Config) -> None:
        self.camera, self.config = camera, config
        self._arms: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        """where the arms were the last time, and what they hid: most of the time they haven't moved"""
        self._first: Frame | None = None
        """a picture from when these eyes were new, with both arms at home: the camera's map is taken to fit it"""
        self._unmoved: Frame | None = None
        """the last picture that agreed with it"""
        self._compared, self._pushed_by = -np.inf, ()
        """when that was asked last, and what there was to say about it"""

    @cached_property
    def where(self) -> CameraMap:
        """Asked for when somebody looks, and not before: a new desk has no map yet, and `duo calibrate camera` needs the rest. Raises
        ConfigError."""
        return CameraMap(self.config.camera.map)

    def look(self, before: Desk | None = None, *, arms: State | None = None, frames: int = 3, after: float | None = None) -> Look:
        """What is on the desk now.

        before   the last desk: names are kept, and how high a thing stands is taken from there as long as it hasn't moved
        arms     where both arms are: what they hide is kept from `before`, and a log that is one more than before is told as not sure until
                 they are out of the way: their shadows look like logs. None = both are folded up
        frames   how many pictures. What isn't the same in all of them is moving, and isn't believed

        A thing the eyes aren't sure of is in the desk all the same, with `sure` below 0.5. And what they can't name at all, a telephone, a cup, a
        hand that lies still, is among its fixed things as "something 1": to be gone round, and not to be flown over. Raises NotSafe when it
        is too dark to see a hand, or the light has so much colour that nothing can be told apart; or when the camera or the desk has been pushed
        since these eyes first looked: every place would be wrong by as much, and nothing in the picture says so."""
        if arms is not None and not any(np.abs(arms.q[name] - arm.home)[:4].max() > HOME for name, arm in self.config.arms.items()):
            arms = None
        pictures = self.camera.frames(frames, after=after)
        begun, (left, up, right, down) = perf_counter(), self.config.camera.search
        image, moving = _together([f.image for f in pictures], self.config.camera.search)
        if image[up:down:4, left:right:4].mean() < self.config.camera.dark:
            raise NotSafe("It is too dark over the desk to see a hand there.")
        pushed = self._pushed(pictures[-1]) if arms is None else ()
        image, coloured = in_white_light(image, self.config.camera.search)
        hidden, near = (mask | moving for mask in self._behind_arms(arms, image.shape[:2]))
        scene = Scene(image, [f.image for f in pictures], self.config, self.where, before, hidden, near, arms is not None)
        things, behind, holder = scene.everything()
        fixed = *self.config.desk.fixed, *([holder] if holder else ())
        things, others = scene.others(things, fixed, arms is not None)
        desk = Desk(tuple(things), (*fixed, *others), pictures[-1].t, tuple(self.config.kinds.values()))
        return Look(desk, tuple(pictures), behind, perf_counter() - begun, (*pushed, *coloured, *scene.doubts, *scene.fenced_for_nothing(self.config.desk.fixed, things)))

    def check(self, thing: Thing, *, frames: int = 2) -> Thing | None:
        """Just this one, near where it is believed to be. None = it isn't there. About a tenth of a full look."""
        pictures = self.camera.frames(frames)
        image, _ = _together([f.image for f in pictures], self.config.camera.search)
        kind = self.config.kinds[thing.kind]
        if kind.tag is not None and thing.up == tags.marked_side(kind):
            u, v = self.where.to_pixel(np.array([thing.x, thing.z]), thing.foot + height(kind, thing.up)).astype(int).tolist()
            for number, marker in tags.markers(image, (u - ROUND_IT, v - ROUND_IT, u + ROUND_IT, v + ROUND_IT)):
                if number == kind.tag:
                    return replace(tags.stands(marker, self.where, kind, thing.foot), name=thing.name)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        laid = lay(gray, self.where, [thing], self.config.kinds, reach=8.0, turn=radians(10))[0]
        return replace(laid.thing, sure=THERE) if is_there(laid) else None

    def still(self, things: Sequence[str], before: Look, after: Look) -> dict[str, float]:
        """How much the picture of each of these has changed between two looks, in shades: 1 to 3 is standing still. Each is looked at
        where it was before; one that nobody had seen there has changed as much as can be."""
        was, now = (_together([f.image for f in look.frames], self.config.camera.search)[0] for look in (before, after))
        known, shades = {t.name: t for t in before.desk.things}, {}
        for name in things:
            if name not in known:
                shades[name] = 99.0
                continue
            t = known[name]
            spots = spots_on(t, self.config.kinds[t.kind], self.where, 21, 9, -3.0).astype(np.float32).reshape(1, -1, 2)
            a, b = (cv2.remap(image, spots, None, cv2.INTER_LINEAR).reshape(-1, 3).mean(1) for image in (was, now))
            shades[name] = float(np.abs((a - a.mean()) - (b - b.mean())).mean() + 0.5 * abs(a.mean() - b.mean()))
        return shades

    def _pushed(self, now: Frame) -> tuple[str, ...]:
        """Has somebody pushed the camera or the desk? () = no; else what to say. Raises NotSafe when it is too far to go on. Two comparisons have
        to say that: with the first picture, and with the last one that was still like it. In another light, or with many blocks moved at once,
        one alone may be wrong, and then it is only said."""
        if self._first is None:
            self._first, self._unmoved, self._compared = now, now, now.t
        if now.t - self._compared < EVERY:
            return self._pushed_by
        mm, words = moved_since(self._first, now, self.config)
        if mm > TOO_FAR and (self._unmoved is self._first or moved_since(self._unmoved, now, self.config)[0] > TOO_FAR):
            raise NotSafe(words)                  # and the same at the next look
        self._compared, self._pushed_by = now.t, (words,) if words else ()
        self._unmoved = self._unmoved if words else now
        return self._pushed_by

    def _behind_arms(self, arms: State | None, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        """(h, w) yes or no: what the arms are in front of, and the same with a good margin."""
        q = {name: arm.home for name, arm in self.config.arms.items()} if arms is None else arms.q
        jaws = {name: 0.0 for name in q} if arms is None else arms.jaws
        now = np.concatenate([np.r_[q[name], jaws[name] / 100] for name in sorted(q)])
        if self._arms is None or self._arms[1].shape != size or np.abs(self._arms[0] - now).max() > 0.01:
            self._arms = now, *(arms_in_picture(q, self.config, pad=pad, jaws=jaws, size=size) for pad in (CLOSE, WIDER))
        return self._arms[1:]


def draw(look: Look, config: Config, path: str | None = None) -> np.ndarray:
    """The picture with everything drawn in that was found, each with its name: what `duo look` shows. Saved when given a path."""
    image, _ = _together([f.image for f in look.frames], config.camera.search)
    drawn = _drawn.draw(image, CameraMap(config.camera.map), look.desk, look.hidden, config.camera.search, doubts=look.doubts)
    if path is not None:
        save_picture(path, drawn)
    return drawn


def in_white_light(image: np.ndarray, search: tuple[int, int, int, int]) -> tuple[np.ndarray, tuple[str, ...]]:
    """-> the picture as it would be if the lamps were white, and what is to be said about that. Most of what is searched is bare desk, so its
    colour tells the light's: wood is found by its colour, and under a blue lamp there would be none. Raises NotSafe when a lamp has too much
    colour for that."""
    left, up, right, down = search
    desk = np.median(image[up:down:8, left:right:8].reshape(-1, 3), 0)
    red, yellow = cv2.cvtColor(desk.round().astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_BGR2LAB)[0, 0, 1:].astype(int) - 128
    if RED[0] <= red <= RED[1] and YELLOW[0] <= yellow <= YELLOW[1]:
        return image, ()
    more = desk.mean() / np.maximum(desk, 1)
    if desk.min() < FAINTEST or more.max() > STRONGEST:
        raise NotSafe("The light over the desk has so much colour that wood can't be told from anything else. Turn a white lamp on.")
    image = image.copy()
    image[up:down, left:right] = cv2.transform(image[up:down, left:right], np.diag(more).astype(np.float32))
    return image, ("The light over the desk has a colour. What lies there is less certain than in white light.",)


def _together(images: Sequence[np.ndarray], search: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """-> the searched part of all of them as one, with less noise, in the last one; and (h, w) yes or no: where something has moved
    between them, a hand or an arm."""
    left, up, right, down = search
    parts = [image[up:down, left:right] for image in images]
    moved = np.zeros(images[0].shape[:2], bool)
    if len(parts) == 1:
        return images[0], moved
    mean = parts[0]
    for n, part in enumerate(parts[1:], 2):
        mean = cv2.addWeighted(mean, 1 - 1 / n, part, 1 / n, 0)
    image = images[-1].copy()
    image[up:down, left:right] = mean
    size = ((right - left) // CELL, (down - up) // CELL)
    small = [cv2.resize(part, size, interpolation=cv2.INTER_AREA).mean(2, dtype=np.float32) for part in parts]
    change = np.stack([s - small[0] for s in small])
    change -= np.median(change, (1, 2), keepdims=True)                          # the camera's own idea of how bright it is
    beside = np.stack([c - cv2.blur(c, (ROUND, ROUND)) for c in change])
    cells = cv2.dilate(((np.ptp(beside, 0) > SHADES) | (np.ptp(change, 0) > MANY)).astype(np.uint8), np.ones((3, 3), np.uint8))
    moved[up:down, left:right] = cv2.resize(cells, (right - left, down - up), interpolation=cv2.INTER_NEAREST) > 0
    return image, moved


if __name__ == "__main__":
    from duo.eyes._drawn import main

    raise SystemExit(main())
