"""What the tests in here share: one desk (docs/duo.example.toml, with the measured numbers of one real desk beside it), two arms
in the simulator, and a way to put a claw somewhere."""
from __future__ import annotations

import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

from duo import kinematics
from duo.config import ArmConfig, Config, load
from duo.motion import LocalBody, Loop, Ride, pace
from duo.sim.arms import Truth
from duo.sim.bus import SimBus
from duo.sim.world import World
from duo.world import Desk, Thing

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="session", autouse=True)
def nobodys_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Every program that has arms leaves a note in the person's own folder, so that a stop finds it. For the tests that is an empty
    folder: a stop in here must never reach arms that are really flown."""
    home = tmp_path_factory.mktemp("home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("USERPROFILE", str(home))
        patch.setenv("HOME", str(home))
        yield home


@pytest.fixture(scope="session")
def desk_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder with duo.toml and duo.measured.toml in it. Whatever a test writes goes in here and not into the repository."""
    folder = tmp_path_factory.mktemp("desk")
    shutil.copy(ROOT / "docs" / "duo.example.toml", folder / "duo.toml")
    shutil.copy(Path(__file__).parent / "desk" / "duo.measured.toml", folder)
    return folder


@pytest.fixture(scope="session")
def config(desk_folder: Path) -> Config:
    return load(desk_folder / "duo.toml")


class Arms:
    """Both simulated arms, awake, and what a test needs to look into them."""

    def __init__(self, config: Config, desk: Desk = Desk(), truth: Truth | None = None, *, awake: bool = True, seed: int = 0,
                 stop: object = None) -> None:
        self.config = config
        self.world = World(config, desk, truth, seed=seed)
        self.bus = SimBus(self.world, config)
        self.loop = Loop(self.bus, config, stop=stop)
        self.body = LocalBody(self.loop)
        self.goals: list[np.ndarray] = []
        """every message with goals that went out"""
        sent = self.bus.write
        self.bus.write = lambda goal: (self.goals.append(np.array(goal)), sent(goal))[1]
        if awake:
            self.body.wake("left")
            self.body.wake("right")
            self.ticks(60)

    def ticks(self, n: int) -> None:
        for _ in range(n):
            self.loop.tick()

    def fly(self, arm: str, *to: np.ndarray, share: float = 1.0, **how: object):
        """One ride in a straight line of joints from where the arm means to be to each of these, at this share of its speed."""
        config = self.config.arm(arm)
        points = [self.loop.pilots[arm].ends(), *to]
        path = np.vstack([np.linspace(a, b, 120) for a, b in zip(points, points[1:])])
        return self.body.ride(arm, Ride(pace(path, config.speed * share, config.push * share), **how))


@pytest.fixture
def arms(config: Config) -> Callable[..., Arms]:
    return lambda *a, **k: Arms(config, *a, **k)


def claw(arm: ArmConfig, x: float, y: float, z: float, *, lean: float = 0.2, roll: float = kinematics.ALONG) -> np.ndarray:
    """Joints with the tool point at x, y, z mm in the desk's frame, the jaws closing along the arm unless a roll is given."""
    q, short = kinematics.ik(arm.base.to_arm(np.array([[x, y, z]])), lean, roll=roll)
    assert short[0] == 0 and kinematics.inside(q, arm.low, arm.high)[0], np.degrees(q)
    return q[0]


def block(config: Config, kind: str, x: float, z: float, yaw: float = 0.0, up: str = "flat", name: str = "it") -> Desk:
    """A desk with one block on it."""
    return Desk((Thing(kind, name, x, z, yaw, up=up),), kinds=tuple(config.kinds.values()))
