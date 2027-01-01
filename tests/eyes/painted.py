"""Pictures of the simulated desk for the eyes: what is on it is known to the hair."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import degrees, hypot

import cv2
import numpy as np
import pytest

from duo.config import Config
from duo.eyes.camera import Frame
from duo.eyes.look import Eyes
from duo.motion import State
from duo.sim.eyes import SimCamera
from duo.sim.world import World
from duo.world import Desk, Thing, turned


class Painted(SimCamera):
    """The simulator's camera, a little noisy, with wood in the colour of wood: painted logs are redder than any the eyes were made for."""

    def __init__(self, world: World, *, noise: float = 2.0) -> None:
        super().__init__(world)
        self.noise, self.random = noise, np.random.default_rng(0)
        try:
            world.picture()
        except Exception as why:                  # no graphics on this machine
            pytest.skip(f"nothing can be drawn here: {why}")

    def frame(self, *, after: float | None = None) -> Frame:
        lab = cv2.cvtColor(self.world.picture(), cv2.COLOR_BGR2LAB).astype(np.float32)
        red, yellow = lab[:, :, 1] - 130, lab[:, :, 2] - 146                # from the desk's own colour
        wood = (np.abs(red) < 25) & (yellow > 3) & (yellow < 32)
        for channel, by in ((1, red), (2, yellow)):
            lab[:, :, channel][wood] -= 0.5 * by[wood]
        image = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
        image += self.random.normal(0, self.noise, image.shape[:2])[:, :, None]
        return Frame(np.clip(image, 0, 255).astype(np.uint8), self.world.t)


def desk_with(config: Config, *things: Thing) -> World:
    return World(config, Desk(things, kinds=tuple(config.kinds.values())))


LAMP = (-0.25, -0.1)
"""where the simulator's own lamp throws a shadow, mm of x and z for a mm of height"""


def eyes_on(world: World, config: Config) -> Eyes:
    return Eyes(Painted(world), replace(config, camera=replace(config.camera, lamps=(LAMP,))))


def arms(world: World) -> State:
    """Where both simulated arms are, as the loop would say it."""
    q, jaws = {}, {}
    for name in world.motors:
        q[name], jaws[name] = world.joints(name)
    return State(world.t, q, jaws, jaws, {n: "" for n in q}, {n: True for n in q})


def off(found: Thing, true: Thing, config: Config) -> tuple[float, float]:
    """mm and degrees"""
    return hypot(found.x - true.x, found.z - true.z), degrees(turned(found, true, config.kinds[true.kind]))


def nearest(things: Sequence[Thing], true: Thing) -> Thing:
    return min((t for t in things if t.kind == true.kind), key=lambda t: hypot(t.x - true.x, t.z - true.z, t.foot - true.foot))
