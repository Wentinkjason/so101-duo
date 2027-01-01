"""Pretend servos on the real clock, for the process that flies the arms, and a small program that flies them and then dies."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from duo.bus import Health
from duo.config import COUNTS_PER_RAD, Config, load
from duo.driver import Driver
from duo.errors import ServoError
from duo.motion import Lag, Ride, pace

STEP = 0.002
"""seconds"""


class OnTheClock:
    """Twelve servos that trail their goals exactly as the config says they do, with nothing on the desk that could be touched.
    What happened since the last reading is worked out when somebody reads. While there is a file called "hang" in the runs folder
    nothing ever comes back from it, and with one called "unplug" it is gone. When it closes, it notes how it was left."""

    def __init__(self, config: Config) -> None:
        self.arms, self.runs = list(config.arms.values()), config.runs
        self.ids, self.faults = tuple(id for arm in self.arms for id in arm.ids), {}
        self.q, self.v = np.array([arm.home for arm in self.arms]), np.zeros((2, 5))
        self.jaws = np.array([arm.jaws.to_counts(20) for arm in self.arms])
        self.told, self.on, self.then = self._counts(), np.zeros(12, bool), self.clock()

    def _counts(self) -> np.ndarray:
        return np.concatenate([np.r_[arm.zero + COUNTS_PER_RAD * q, jaws] for arm, q, jaws in zip(self.arms, self.q, self.jaws)])

    def _catch_up(self) -> None:
        """Let every motor turn until now: what is left of the way to its goal, less what it trails by, is what speeds it up."""
        steps = int((self.clock() - self.then) / STEP)
        self.then += steps * STEP
        for k, arm in enumerate(self.arms):
            if not self.on[6 * k]:
                continue
            goal = (self.told[6 * k:6 * k + 5] - arm.zero) / COUNTS_PER_RAD
            for _ in range(min(steps, 500)):
                trails = (Lag.features(self.q[k], self.v[k], np.zeros(5))[0] * arm.lag).sum(1)
                self.v[k] += (goal - self.q[k] - trails) / arm.lag[:, 6] * STEP
                self.q[k] += self.v[k] * STEP
            self.jaws[k] += np.clip(self.told[6 * k + 5] - self.jaws[k], -1300 * steps * STEP, 1300 * steps * STEP)

    def read(self) -> np.ndarray:
        while (self.runs / "hang").exists():
            time.sleep(0.05)
        self._plugged_in()
        self._catch_up()
        return np.rint(self._counts())

    def _plugged_in(self) -> None:
        if (self.runs / "unplug").exists():
            raise ServoError("the servo board is gone, is its USB plug out?")

    def write(self, goal: np.ndarray) -> None:
        self._plugged_in()
        self._catch_up()
        self.told = np.where(np.isnan(goal), self.told, np.rint(goal))

    def goals(self) -> np.ndarray:
        return self.told.copy()

    def torque(self, on: bool, ids: tuple[int, ...] | None = None) -> None:
        self._catch_up()
        self.on[[self.ids.index(id) for id in ids or self.ids]] = on

    def powered(self) -> np.ndarray:
        return self.on.copy()

    def gains(self, ids: tuple[int, ...], p: tuple[int, ...], d: tuple[int, ...]) -> None:
        pass

    def health(self, id: int) -> Health:
        return Health(id, 0.0, 5.4, 35.0, "")

    def clock(self) -> float:
        return time.perf_counter()

    def nap(self, seconds: float) -> None:
        time.sleep(seconds)

    def close(self) -> None:
        """Nobody tells them anything any more. Look once more, a little later, where they stand."""
        time.sleep(0.2)
        self._catch_up()
        left = {"powered": self.powered().tolist(), "at": self._counts().tolist(), "told": self.goals().tolist()}
        (self.runs / "left.json").write_text(json.dumps(left), encoding="utf-8")


def out_and_back(config: Config, arm: str, share: float = 0.5) -> Ride:
    """A ride that takes a few seconds: pan and lift to the side and back again."""
    a = config.arm(arm)
    there = a.home + [0.6 if arm == "left" else -0.6, 0.5, -0.3, 0.6, 0]
    path = np.vstack([np.linspace(a.home, there, 100), np.linspace(there, a.home, 100)[1:]])
    return Ride(pace(path, a.speed * share, a.push * share), name="out and back")


if __name__ == "__main__":                        # a planner that dies in the middle of a ride
    config = load(sys.argv[1])
    driver = Driver(config, open_bus=OnTheClock)
    driver.wake("left")
    driver.wake("right")
    driver.ride("left", out_and_back(config, "left", 0.3))
    time.sleep(0.9)
    Path(sys.argv[2]).write_text(str(driver.pid), encoding="utf-8")
    os._exit(1)                                   # no goodbye, as if it had been killed
