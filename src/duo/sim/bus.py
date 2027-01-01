"""SimBus: twelve servos that aren't there. Same calls as bus.Bus, and time passes only in `nap`."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from duo.bus import Health
from duo.config import Config
from duo.sim import servos
from duo.sim.world import World


class SimBus:
    """A bus.ServoBus over a World. Raw counts in and out, each arm by its own zeros, so a config that is wrong about a zero is
    wrong here in the same way."""

    def __init__(self, world: World, config: Config) -> None:
        self.world = world
        self.ids = tuple(i for arm in config.arms.values() for i in arm.ids)
        self._motors = [(world.motors[name], k) for name, arm in config.arms.items() for k in range(6)]
        self._moving = [(world.motors[name], np.array([*arm.gains.p_move, 16.0])) for name, arm in config.arms.items()]
        self.faults: dict[int, str] = {}
        """what a servo complains about, by its number. A test puts one in, and that servo goes limp"""
        self._told = self.read()

    ids: tuple[int, ...]

    def read(self) -> np.ndarray:
        """(12,) where every servo is now."""
        for id, fault in self.faults.items():
            motors, k = self._motors[self.ids.index(id)]
            motors.on[k] = motors.on[k] and not fault
        return np.rint(np.concatenate([motors.counts() for motors, _ in self._moving]))

    def write(self, goal: np.ndarray) -> None:
        """(12,) where every servo should be; nan = leave that one alone."""
        goal = np.rint(goal)
        self._told = np.where(np.isnan(goal), self._told, goal)
        for n, (motors, _) in enumerate(self._moving):
            motors.tell(goal[6 * n:6 * n + 6])

    def goals(self) -> np.ndarray:
        """(12,) what the servos were last told."""
        return self._told.copy()

    def torque(self, on: bool, ids: Sequence[int] | None = None) -> None:
        """Motors on or off."""
        for id in ids or self.ids:
            motors, k = self._motors[self.ids.index(id)]
            motors.on[k] = on and not self.faults.get(id)

    def powered(self) -> np.ndarray:
        """(12,) yes or no: is the motor on?"""
        return np.concatenate([motors.on for motors, _ in self._moving])

    def gains(self, ids: Sequence[int], p: Sequence[int], d: Sequence[int]) -> None:
        """Stiffness. Half of it makes a joint hang and trail twice as far; the damping isn't modelled."""
        for id, stiff in zip(ids, p):
            motors, k = self._motors[self.ids.index(id)]
            usual = next(moving for m, moving in self._moving if m is motors)
            motors.share[k] = stiff / usual[k]

    def health(self, id: int) -> Health:
        """One servo's load. Voltage and temperature are always fine in here."""
        motors, k = self._motors[self.ids.index(id)]
        load = motors.load[k] / (servos.STRONGEST if k < 5 else servos.JAWS_STRONGEST)
        return Health(id=id, load=float(np.clip(load, -1, 1)), volts=5.4, celsius=35.0, fault=self.faults.get(id, ""))

    def clock(self) -> float:
        return self.world.t

    def nap(self, seconds: float) -> None:
        """Let time pass: here and nowhere else."""
        late = self.world.truth.gap > 0 and self.world.random.random() < self.world.truth.gap
        self.world.step(seconds + (0.02 if late else 0.0))

    def close(self) -> None:
        """Motors stay as they are."""
