"""One simulated desk with two arms, one clock."""
from __future__ import annotations

import copy
from collections import deque
from collections.abc import Callable
from functools import lru_cache
from math import atan2, pi

import mujoco
import numpy as np

from duo.config import COUNTS_PER_RAD, ArmConfig, Config
from duo.shape import OPENS
from duo.sim import servos
from duo.sim.arms import SERVOS, TO_MUJOCO, Truth, model_xml
from duo.sim.painter import Painter
from duo.world import Desk, Thing, height, outline

STEP = 0.001
"""seconds of one step of the physics"""
OPEN = 20.0
"""mm between the pads of both hands at the start"""


class World:
    """Physics at 1 ms, servos at 10 ms. Starts with both arms folded up and limp."""

    def __init__(self, config: Config, desk: Desk, truth: Truth | None = None, *, seed: int = 0) -> None:
        self.config, self.truth, self._start = config, truth or Truth(), desk
        self.kinds = {**config.kinds, **{k.name: k for k in desk.kinds}}
        self.model = copy.copy(_compiled(model_xml(config, desk, self.truth)))
        self.data = mujoco.MjData(self.model)
        self.random = np.random.default_rng(seed)
        self.things = {t.name: t for t in desk.things}
        self.fixed = desk.fixed or config.desk.fixed
        names = [self.model.geom(g).name.split("/")[0] for g in range(self.model.ngeom)]
        self._names = names
        self._steps, self._owed, self._painter = 0, 0.0, None
        self._watchers: list[tuple[int, Callable[[World], None]]] = []
        self.motors = {name: Motors(self, arm) for name, arm in config.arms.items()}
        self._turn = self._wired()
        for name, arm in config.arms.items():
            self.put(name, arm.home)

    @property
    def t(self) -> float:
        """seconds since the start"""
        return self._steps * STEP

    def step(self, seconds: float) -> None:
        """Let time pass."""
        self._owed += seconds
        n = int(self._owed / STEP + 1e-6)
        self._owed -= n * STEP
        for _ in range(n):
            for motors in self.motors.values():
                motors.hear(self.t)
            self._turn()
            mujoco.mj_step(self.model, self.data)
            self._steps += 1
            for every, call in self._watchers:
                if self._steps % every == 0:
                    call(self)

    def _wired(self) -> Callable[[], None]:
        """Both arms' motors as one call, on rows of numbers that the two Motors and the compiled code share."""
        d, arms, together = self.data, list(self.motors.values()), {}
        for name in ("at", "speed", "goal", "share", "on", "weights", "load"):
            together[name] = np.stack([getattr(motors, name) for motors in arms])
            for motors, mine in zip(arms, together[name]):
                setattr(motors, name, mine)
        rest = list(together.values())
        mine = (d.qpos, d.qvel, d.qfrc_bias, d.qfrc_applied)
        return lambda: servos.turn(*mine, *rest)

    def put(self, arm: str, q: np.ndarray, mm: float = OPEN) -> None:
        """Stand an arm somewhere without flying there: joints (rad, as the config has them) and mm between the pads."""
        self.motors[arm].put(np.asarray(q, float), mm)
        mujoco.mj_forward(self.model, self.data)

    def joints(self, arm: str) -> tuple[np.ndarray, float]:
        """((5,) rad, mm between the pads), as they truly are."""
        motors = self.motors[arm]
        return motors.q[:5].copy(), motors.width

    def desk(self) -> Desk:
        """Where everything truly is, fallen over or not."""
        return Desk(tuple(self._thing(t) for t in self.things.values()), self.fixed, self.t, tuple(self.kinds.values()))

    def touching(self) -> list[tuple[str, str]]:
        """Who touches whom right now: ("left finger", "log 3"), ("left forearm", "right hand"), ("log 3", "desk"). What most
        tests look at. Of each pair the arm comes first."""
        def arms_first(name: str) -> tuple[bool, bool, str]:
            return not name.startswith(("left ", "right ")), name == "desk", name

        contact = self.data.contact
        near = contact.geom[contact.dist <= 0]
        return sorted({tuple(sorted((self._names[a], self._names[b]), key=arms_first)) for a, b in near})

    def every(self, seconds: float, call: Callable[[World], None]) -> None:
        """Watch something all through a run."""
        self._watchers.append((max(1, round(seconds / STEP)), call))

    def picture(self, width: int = 1920, height: int = 1080) -> np.ndarray:
        """What the camera over the desk would see, (height, width, 3) blue green red: for trying the eyes without a camera."""
        if self._painter is None:
            self._painter = Painter(self.config, self._start, self.truth)
        return self._painter.paint(self.data.qpos, width, height)

    def _thing(self, t: Thing) -> Thing:
        """One block as it lies now: which side is up, which way it points, how far it leans."""
        body, kind = self.data.body(t.name), self.kinds[t.kind]
        R = TO_MUJOCO.T @ body.xmat.reshape(3, 3)      # its long, wide and thick direction in the desk's frame
        x, y, z = TO_MUJOCO.T @ body.xpos * 1000
        up = int(np.argmax(np.abs(R[1])))
        words = ("end", "edge", "flat")
        size = {word: (height(kind, word), outline(kind, word)) for word in words}
        same = [word for word in ("flat", t.up, *words) if size[word] == size[words[up]]]      # for a cube all three are
        along = R[:, 1 if up == 0 else 0]
        top = R[:, up] * np.sign(R[1, up])
        half = np.array(kind.size) / 2
        lowest = abs(R[1, 2]) * half[2] + half[0] * np.hypot(R[1, 0], R[1, 1]) if kind.round else np.abs(R[1]) @ half
        tilt = float(np.arccos(min(1.0, top[1])))
        return Thing(kind=t.kind, name=t.name, x=float(x), z=float(z), yaw=(atan2(along[2], along[0]) + pi / 2) % pi - pi / 2,
                     foot=float(y - lowest), up=same[0], sure=1.0, tilt=tilt, tilt_to=atan2(top[2], top[0]))


@lru_cache(maxsize=8)
def _compiled(xml: str) -> mujoco.MjModel:
    """MuJoCo's own form of this desk. Making it takes a while, and the same desks are asked for again and again."""
    return mujoco.MjModel.from_xml_string(xml)


class Motors:
    """The six servos of one simulated arm, in true angles: where each is told to go, how stiff it is, and whether it has
    power."""

    def __init__(self, world: World, arm: ArmConfig) -> None:
        self.world, self.arm = world, arm
        m, truth = world.model, world.truth
        joints = [m.joint(f"{arm.name} {name}") for name in SERVOS]
        self.at, self.speed = np.array([j.qposadr[0] for j in joints]), np.array([j.dofadr[0] for j in joints])
        self.off = np.array(truth.zero_off.get(arm.name, (0.0,) * 5), float)
        """(5,) rad: where the config says 0, the joint stands here"""
        self.weights = arm.lag.copy() if truth.lag is None else np.zeros((5, 8))
        if truth.lag is not None:
            self.weights[:, 1] = truth.lag[:5]
        self.goal, self.share, self.on = np.zeros(6), np.ones(6), np.zeros(6, bool)
        self.load = np.zeros(6)
        """N m: what each motor does on top of carrying the arm's own weight"""
        self._jaws_told: deque[tuple[float, float]] = deque()
        self._angles, self._widths = self._opening()
        m.jnt_range[joints[5].id, 0] = self._angles[0]

    # ---- joints
    @property
    def q(self) -> np.ndarray:
        """(6,) true angles, the thumb's last."""
        return self.world.data.qpos[self.at]

    @property
    def width(self) -> float:
        """mm between the pads"""
        return float(np.interp(self.q[5], self._angles, self._widths))

    def put(self, q: np.ndarray, mm: float) -> None:
        d = self.world.data
        d.qpos[self.at] = self.goal[:] = [*(q + self.off), np.interp(mm, self._widths, self._angles)]
        d.qvel[self.speed] = 0
        self._jaws_told.clear()

    def hear(self, t: float) -> None:
        """What the jaws were told a moment ago gets through to them now."""
        while self._jaws_told and self._jaws_told[0][0] <= t:
            self.goal[5] = self._jaws_told.popleft()[1]

    # ---- as the servos count
    def counts(self) -> np.ndarray:
        """(6,) what the servos read."""
        q = self.q
        jaws = self.arm.jaws
        return np.r_[self.arm.zero + COUNTS_PER_RAD * (q[:5] - self.off), np.interp(self.width, jaws.mm, jaws.counts)
                     if self.width <= jaws.mm[-1] else jaws.to_counts(self.width)]

    def tell(self, counts: np.ndarray) -> None:
        """New goals (6,), nan = this one stays. The jaws' takes a moment to get through."""
        told = ~np.isnan(counts)
        q = (counts[:5] - self.arm.zero) / COUNTS_PER_RAD + self.off
        self.goal[:5][told[:5]] = q[told[:5]]
        if told[5]:
            self._jaws_told.append((self.world.t + servos.JAWS_LATE, self._angle_for(counts[5])))

    def _angle_for(self, counts: float) -> float:
        """The thumb's angle for a jaw goal. Past closed there is no width any more, and every count is a count."""
        jaws = self.arm.jaws
        if counts < jaws.counts[0]:
            return self._angles[0] - (jaws.counts[0] - counts) / COUNTS_PER_RAD
        return float(np.interp(jaws.to_mm(counts), self._widths, self._angles))

    def _opening(self) -> tuple[np.ndarray, np.ndarray]:
        """How far the pads are apart (mm) against the thumb's angle (rad), from closed on: measured on the shapes themselves, and past 51 mm as
        a jaw table has it, where a width only says how far the servo has turned."""
        m, d = self.world.model, mujoco.MjData(self.world.model)
        finger, thumb = ([m.geom(f"{self.arm.name} {jaw}/pad {n}").id for n in (0, 1)] for jaw in ("finger", "thumb"))
        angles, widths = np.radians(np.arange(-14.0, 75.0, 1.5)), []
        for angle in angles:
            d.qpos[self.at[5]] = angle
            mujoco.mj_kinematics(m, d)
            widths.append(1000 * min(mujoco.mj_geomDistance(m, d, a, b, 0.5, None) for a in finger for b in thumb))
        turned = np.degrees(angles)
        widths = np.where(turned > OPENS[1][-2], np.interp(turned, OPENS[1], OPENS[0]), widths)
        first = int(np.argmax(widths > 0.5))      # from here on they are apart; where they meet lies a little before that
        meet = angles[first] - widths[first] * (angles[first + 1] - angles[first]) / (widths[first + 1] - widths[first])
        return np.r_[meet, angles[first:]], np.r_[0.0, widths[first:]]
