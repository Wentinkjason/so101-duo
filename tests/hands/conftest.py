"""The desk all tests in here use: docs/duo.example.toml, with the measured numbers of one real desk beside it; and that desk with
both arms in the simulator."""
from __future__ import annotations

import gc
import shutil
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from math import cos, pi, sin
from pathlib import Path

import numpy as np
import pytest

from duo.config import ArmConfig, Config, load
from duo.duo import Duo
from duo.hand import Hand
from duo.motion import LocalBody, Loop
from duo.sim.arms import TO_MUJOCO, Truth
from duo.sim.bus import SimBus
from duo.sim.eyes import SimEyes
from duo.sim.world import World
from duo.world import Desk, Place, Solid, Thing, overlap, solid

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="session")
def config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """Read from a folder of its own, so that whatever a test writes stays out of the repository. The simulated arms let go of things
    in their own way, not in the way the real ones were measured to: no landing map."""
    folder = tmp_path_factory.mktemp("desk")
    shutil.copy(ROOT / "docs" / "duo.example.toml", folder / "duo.toml")
    shutil.copy(ROOT / "tests" / "body" / "desk" / "duo.measured.toml", folder)
    found = load(folder / "duo.toml")
    return replace(found, arms={name: replace(arm, landing=np.zeros(4)) for name, arm in found.arms.items()})


@dataclass
class Sim:
    """One simulated desk: both hands, and everything that touched something it shouldn't have."""

    world: World
    duo: Duo
    touched: Counter
    target: str = ""
    """what a hand may touch right now"""

    @property
    def body(self) -> LocalBody:
        return self.duo.body

    @property
    def left(self) -> Hand:
        return self.duo.left

    @property
    def right(self) -> Hand:
        return self.duo.right

    def hand(self, name: str) -> Hand:
        return self.duo.hand(name)

    def see(self) -> Desk:
        """Tell both hands how the desk really is."""
        self.duo.desk = self.world.desk()
        return self.duo.desk

    def watch(self, world: World) -> None:
        for a, b in world.touching():
            jaws = a.split()[-1] in ("finger", "thumb", "hand") and b == self.target
            if a.startswith(("left ", "right ")) and not jaws:
                self.touched[a, b] += 1

    def somebody_touches(self, arm: str, ride: str, share: float, force: Sequence[float], seconds: float = 0.25, *, lets_go: bool = True) -> None:
        """A person pushes this hand with so many N (x, up, z) once it has come so far into that ride, for so long; or, if he lets go, until
        the arm has stopped."""
        body, push, since = self.world.model.body(f"{arm} hand").id, TO_MUJOCO @ np.array(force, float), [np.inf]

        def pushes(world: World) -> None:
            f = self.body.loop.pilots[arm].flight
            flies = f is not None and f.name.endswith(f": {ride}")
            if flies and since[0] == np.inf and f.row >= share * (f.rows - 1):
                since[0] = world.t
            on = 0.0 <= world.t - since[0] < seconds and (flies or not lets_go)
            world.data.xfrc_applied[body, :3] = push if on else 0.0
        self.world.every(0.001, pushes)


@pytest.fixture
def simulate(config: Config) -> Iterator[Callable[..., Sim]]:
    """simulate(things, truth=..., config=...) -> a Sim, both arms awake and folded up."""
    def make(things: Sequence[Thing] = (), *, truth: Truth | None = None, config: Config = config, fixed: Sequence[Solid] = (),
             eyes: float = 0.0, really: Config | None = None) -> Sim:
        """fixed = what stands on the desk and nobody has told the hands about; eyes = by how many mm they are off; really = how the arms
        are built and where they stand, if that isn't what `config` says."""
        gc.collect()                                                          # the one before this is large, and refers to itself
        kinds, really = tuple(config.kinds.values()), really or config
        world = World(really, Desk(tuple(things), fixed=(*config.desk.fixed, *fixed), kinds=kinds), truth or Truth(friction_pads=0.6))
        for g in range(world.model.ngeom):                                    # or blocks creep outward in the jaws whenever an arm turns:
            if "/pad" in world.model.geom(g).name:                            # MuJoCo leaves a term out
                world.model.geom_solref[g] = [-90000, -1800]
        duo = Duo(config, LocalBody(Loop(SimBus(world, really), config)), SimEyes(world, config, mm=eyes, deg=eyes), world=world)
        duo.ready()
        duo.desk = Desk(tuple(things), config.desk.fixed, kinds=kinds)
        sim = Sim(world, duo, Counter())
        world.every(0.005, sim.watch)
        return sim

    yield make
    gc.collect()


def somewhere(rng: np.random.Generator, arm: ArmConfig, near: float = 130, far: float = 250) -> tuple[float, float]:
    """A place in front of an arm, x and z."""
    way, out = rng.uniform(-1.1, 1.1), rng.uniform(near, far)
    return arm.base.x + out * sin(way), arm.base.z + 30.4 - out * cos(way)


def some_things(rng: np.random.Generator, config: Config, n: int, kinds: Sequence[str]) -> list[Thing]:
    """n blocks in front of both arms, 12 mm or more between them."""
    found: list[Thing] = []
    while len(found) < n:
        kind, arm = str(rng.choice(kinds)), config.arm(["left", "right"][len(found) % 2])
        up = str(rng.choice(["flat", "edge"])) if kind == "log" else "end" if kind == "tall" else "flat"
        x, z = somewhere(rng, arm)
        t = Thing(kind, f"{kind} {len(found)}", x, z, rng.uniform(-pi, pi), up=up)
        if is_free(t, found, config, 12.0):
            found.append(t)
    return found


def is_free(it: Thing | Place, things: Sequence[Thing], config: Config, room: float) -> bool:
    """Is there nothing within `room` mm of where this is, or is to go?"""
    there = solid(config.kinds[it.kind], it)
    return not any(overlap(there, other, room) for other in [*(solid(config.kinds[t.kind], t) for t in things), *config.desk.fixed])
