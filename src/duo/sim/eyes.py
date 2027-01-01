"""Two stand-ins for the camera. `SimEyes` skips the picture and tells the truth with a little error: quick, for everything that
isn't about seeing. `SimCamera` renders a picture, for trying the real eyes on a desk whose truth is known."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import hypot, radians

import numpy as np

from duo.config import Config
from duo.eyes.camera import Frame
from duo.eyes.look import Look
from duo.motion import State
from duo.sim.world import World
from duo.world import Desk, Thing

LEVEL = radians(2.0)
"""what leans less than this lies level, as far as eyes can tell"""


class SimEyes:
    """Same calls as eyes.look.Eyes."""

    def __init__(self, world: World, config: Config, *, mm: float = 1.0, deg: float = 1.0, blind: float = 0.0,
                 seed: int = 0) -> None:
        """Off by about `mm` and `deg` each time; misses a block altogether with the chance `blind`."""
        self.world, self.config, self.mm, self.deg, self.blind = world, config, mm, deg, blind
        self.random = np.random.default_rng(seed)

    def look(self, before: Desk | None = None, *, arms: State | None = None, frames: int = 3,
             after: float | None = None) -> Look:
        """What is on the desk now, by name. Takes no time and no pictures."""
        desk = self.world.desk()
        seen = tuple(self._blurred(t) for t in desk.things if self.random.random() >= self.blind)
        return Look(desk=replace(desk, things=seen), frames=(), hidden=(), seconds=0.0)

    def check(self, thing: Thing, *, frames: int = 2) -> Thing | None:
        """Just this one, near where it is believed to be. None = it isn't there."""
        for t in self.world.desk().things:
            if t.name == thing.name and hypot(t.x - thing.x, t.z - thing.z) < 40 and self.random.random() >= self.blind:
                return self._blurred(t)
        return None

    def still(self, things: Sequence[str], before: Look, after: Look) -> dict[str, float]:
        """How much each of these has changed between two looks, in shades: 1 to 3 is standing still."""
        was, now = ({t.name: t for t in look.desk.things} for look in (before, after))
        shades = {}
        for name in things:
            a, b = was.get(name), now.get(name)
            moved = 30.0 if a is None or b is None else hypot(a.x - b.x, a.z - b.z, a.foot - b.foot)
            shades[name] = 1.5 + 3.0 * max(0.0, moved - 3 * self.mm)
        return shades

    def _blurred(self, t: Thing) -> Thing:
        """The truth, a little off. Heights and sides are right: real eyes work those out from sizes they know."""
        x, z, yaw = self.random.normal(0, 0.7, 3)
        level = t.tilt < LEVEL
        return replace(t, x=float(t.x + self.mm * x), z=float(t.z + self.mm * z), yaw=float(t.yaw + radians(self.deg * yaw)),
                       foot=max(0.0, round(t.foot, 1)), tilt=0.0 if level else t.tilt, tilt_to=0.0 if level else t.tilt_to)


class SimCamera:
    """Same calls as eyes.camera.Camera."""

    _last = -1.0
    """when the newest picture was taken"""

    def __init__(self, world: World) -> None:
        self.world = world

    def frame(self, *, after: float | None = None) -> Frame:
        """The desk as it is now. The world stands still while somebody looks at it, but a camera goes on taking pictures:
        each is a little later than the one before, and later than `after`."""
        self._last = max(self.world.t, self._last + 1 / 30, self._last if after is None else after + 0.001)
        return Frame(image=self.world.picture(), t=self._last)

    def frames(self, n: int, *, gap: float = 0.05, after: float | None = None) -> list[Frame]:
        """n pictures, at least `gap` seconds between two."""
        found = [self.frame(after=after)]
        while len(found) < n:
            found.append(self.frame(after=found[-1].t + gap))
        return found

    def close(self) -> None:
        pass
