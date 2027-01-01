"""motion.pace: the clock on a path."""
from __future__ import annotations

import numpy as np
import pytest

from duo.config import Config
from duo.motion import DT, pace


def asks(ride: np.ndarray, speed: np.ndarray, push: np.ndarray) -> tuple[float, float]:
    """The largest share of its speed and of its push that any joint is asked for, from tick to tick, standing still at both ends."""
    wide = np.vstack([ride[:1], ride, ride[-1:]])
    return float((np.abs(np.diff(wide, axis=0)) / DT / speed).max()), float((np.abs(np.diff(wide, 2, axis=0)) / DT**2 / push).max())


def ways(n: int) -> list[np.ndarray]:
    """Paths of every kind: smooth ones, straight ones, ones with corners, short and long, with few rows and with many."""
    rng = np.random.default_rng(4)
    found = []
    for k in range(n):
        corners = np.cumsum(rng.normal(0, 0.5, (rng.integers(2, 6), 5)), axis=0)
        if k % 4 == 0:
            corners[:, rng.integers(5)] = 0.3     # a joint that doesn't move at all
        rows = np.linspace(0, len(corners) - 1, rng.integers(2, 300))
        path = np.stack([np.interp(rows, np.arange(len(corners)), c) for c in corners.T], 1)
        found.append(path if k % 3 else path + 0.1 * np.sin(rows)[:, None])
    return found


def test_every_joint_stays_inside_its_speed_and_its_push(config: Config) -> None:
    for name in ("left", "right"):
        arm = config.arm(name)
        for path in ways(60):
            ride = pace(path, arm.speed, arm.push)
            fast, hard = asks(ride, arm.speed, arm.push)
            assert fast <= 1.0001 and hard <= 1.0001
            assert np.array_equal(ride[0], path[0]) and np.array_equal(ride[-1], path[-1])


def test_it_uses_what_it_is_given(config: Config) -> None:
    """A long straight way is flown at full speed, and takes no more than the shortest time there is plus the rounding."""
    arm = config.arm("left")
    path = np.zeros((200, 5))
    path[:, 0] = np.linspace(-1.2, 1.2, 200)
    ride = pace(path, arm.speed, arm.push)
    shortest = 2.4 / arm.speed[0] + arm.speed[0] / arm.push[0]
    assert shortest <= len(ride) * DT < shortest + 0.14 + 0.06
    assert asks(ride, arm.speed, arm.push)[0] > 0.99


def test_slow_where_the_hand_has_to_be_slow(config: Config) -> None:
    arm = config.arm("left")
    path = np.zeros((161, 5))
    path[:, 1] = np.linspace(0, 1, 161)
    hand = np.zeros((161, 3))
    hand[:, 1] = np.linspace(0, 160, 161)         # the hand rises a millimetre a row
    cap = np.where(hand[:, 1] > 130, 35.0, 1e4)   # the last 3 cm at 35 mm/s
    ride = pace(path, arm.speed, arm.push, hand=hand, hand_speed=cap)
    height = ride[:, 1] * 160
    speed = np.diff(height) / DT
    assert speed[height[1:] > 134].max() < 36 and speed.max() > 250      # (the rounding needs the first few mm to get there)


def test_nowhere_to_go() -> None:
    there = np.full((1, 5), 0.2)
    one = np.ones(5)
    assert np.array_equal(pace(there, one, one), there) and np.array_equal(pace(np.repeat(there, 9, 0), one, one), there)


def test_the_same_way_in_gives_the_same_ride_out(config: Config) -> None:
    arm, path = config.arm("right"), ways(3)[2]
    assert np.array_equal(pace(path, arm.speed, arm.push), pace(path, arm.speed, arm.push))


@pytest.mark.parametrize("soft", [0.0, 0.05, 0.14, 0.3])
def test_rounding_bounds_the_jerk(config: Config, soft: float) -> None:
    arm = config.arm("left")
    ride = pace(ways(2)[1], arm.speed, arm.push, soft=soft)
    fast, hard = asks(ride, arm.speed, arm.push)
    assert fast <= 1.0001 and hard <= 1.0001
    if soft >= 0.14:                              # the push itself changes gently then, by a seventh of it in a tick at the most
        wide = np.vstack([ride[:1].repeat(3, 0), ride, ride[-1:].repeat(3, 0)])
        assert (np.abs(np.diff(wide, 3, axis=0)) / DT**2 / arm.push).max() < 0.5
