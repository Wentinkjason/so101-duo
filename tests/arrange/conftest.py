"""The desk all tests in here use: docs/duo.example.toml with the measured numbers of one real desk, and a turning holder on it."""
from __future__ import annotations

import math
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

import duo.build as building
from duo.config import Config, load
from duo.plan import order
from duo.world import Solid

ROOT = Path(__file__).parents[2]


def read_config(folder: Path) -> Config:
    shutil.copy(ROOT / "docs" / "duo.example.toml", folder / "duo.toml")
    shutil.copy(ROOT / "tests" / "body" / "desk" / "duo.measured.toml", folder)
    return load(folder / "duo.toml")


@pytest.fixture(scope="session")
def config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    return read_config(tmp_path_factory.mktemp("desk"))


@pytest.fixture(scope="session", autouse=True)
def nobodys_home(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A server keeps its key in the person's own folder. For the tests that is an empty one."""
    home = tmp_path_factory.mktemp("home")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("USERPROFILE", str(home))
        patch.setenv("HOME", str(home))
        yield home


def in_a_hurry(change: Callable[[object, str, object], None]) -> None:
    """Pretend hands need no time, so there is none to think in. And what is thought must not depend on how busy this computer is, or the same
    seed would play another game every time: few desks, and a clock that never runs out."""
    change(order, "DESKS_A_SECOND", 20)
    change(building, "THINK", 3.0)
    change(building, "THINK_HARD", 12.0)


@pytest.fixture(autouse=True)
def _in_a_hurry(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """For everything but the planner itself, whose speed is what is tested there."""
    if request.node.path.name not in ("test_arrange.py", "test_heaps.py"):
        in_a_hurry(monkeypatch.setattr)


def wheel(x: float = 147.6, z: float = -173.6, turn: float = 30.0) -> tuple[Solid, ...]:
    """The holder between the two arms: a low disc with six pockets. Nothing moves it."""
    at = [math.radians(turn + 60 * k) for k in range(6)]
    return (Solid("the wheel", x, z, 0.0, 205.0, 205.0, 0.0, 13.0, True),
            *(Solid(f"pocket {k}", x - 67 * math.sin(a), z + 67 * math.cos(a), a, 53.0, 53.0, 0.0, 29.8) for k, a in enumerate(at)))
