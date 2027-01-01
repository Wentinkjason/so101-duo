"""How the simulated servos follow their goals: the way the real ones were measured to.

A real joint trails its goal by an amount that the lag model (motion.Lag) describes: a part for its speed, one for friction,
one for the weight that hangs on it, one for how hard it speeds up. Read backward, the same formula says how a joint moves
when it is given a goal: what is left of the distance, after all those parts are taken off, is what speeds it up. That is the
law in here, as a torque, so that a block or the other arm in the way pushes back as it should. """
from __future__ import annotations

from math import cos, sin, tanh

import numpy as np
from numba import njit

STIFF = 55.0
"""N m for every rad between a joint and its goal"""
STRONGEST = 2.9
"""N m, standing still"""
FASTEST = 3.9
"""rad/s: how fast a servo turns at 5.4 V with nothing on it; the faster it goes, the less it can push"""
GRIND, LIMP = 0.2, 0.3
"""N m, and N m s/rad: a joint whose motor is off. The friction in its gears carries this much of the arm's weight; the rest
pulls it down, the faster the less it is braked"""
LINKS = (0.020, 0.022, 0.0076, 0.0012, 0.0002)
"""kg m^2 that the printed parts bring to each joint, arm half stretched out. The motor's own share is chosen to fit the lag
model"""
JAWS_STRONGEST, JAWS_SOFT = 1.2, 1.74
"""N m, and N m a rad: how hard the jaws push at most, and how the push grows with how far the goal lies past what they hold"""
JAWS_FASTEST, JAWS_STIFF, JAWS_BRAKE = 2.0, 30.0, 0.4
"""rad/s; rad/s for every rad they still have to go; N m for every rad/s they aren't as fast as that"""
JAWS_LATE = 0.05
"""seconds before the jaws begin to do what they are told"""
STICK = 0.092
"""rad/s, as in motion.Lag"""


def inertia(weights: np.ndarray) -> list[float]:
    """kg m^2 of each joint's motor, so that speeding up costs what the lag model says it does."""
    return [max(0.005, STIFF * w - part) for w, part in zip(weights[:, 6], LINKS)]


@njit(cache=True)
def turn(qpos: np.ndarray, qvel: np.ndarray, bias: np.ndarray, applied: np.ndarray, at: np.ndarray, speed: np.ndarray,
         goal: np.ndarray, share: np.ndarray, on: np.ndarray, weights: np.ndarray, load: np.ndarray) -> None:
    """Turn every motor for one step of the physics: what each pushes with (N m) goes into `applied`, where MuJoCo looks for it.

    The first four are MuJoCo's own: places, speeds, what gravity does, what is applied. Then, for each arm (rows) and each of
    its six servos (columns): where its joint is in those, its goal (rad), its stiffness against the one the lag was measured
    with, whether it has power, and (arms, 5, 8) the lag weights. `load` takes what each motor does on top of carrying the
    arm."""
    q, v = np.empty(6), np.empty(6)
    for arm in range(len(at)):
        for j in range(6):
            q[j], v[j] = qpos[at[arm, j]], qvel[speed[arm, j]]
        upper, fore = q[1], q[1] + q[2]
        hang = (sin(upper), cos(fore), cos(fore + q[3]))
        for j in range(6):
            carries = bias[speed[arm, j]]
            if not on[arm, j]:
                push = 0.0
                carries = min(max(carries, -GRIND), GRIND) - LIMP * v[j]
            elif j < 5:
                w = weights[arm, j]
                trails = w[0] + w[1] * v[j] + w[2] * tanh(v[j] / STICK) + w[7] * v[j] * abs(v[j])
                trails += w[3] * hang[0] + w[4] * hang[1] + w[5] * hang[2]
                push = STIFF * (share[arm, j] * (goal[arm, j] - q[j]) - trails)
                most = STRONGEST * max(0.0, 1.0 - max(0.0, v[j] * np.sign(push)) / FASTEST)
                push = min(max(push, -most), most)
            else:
                far = goal[arm, j] - q[j]
                most = min(JAWS_STRONGEST, 0.1 + JAWS_SOFT * abs(far))
                wants = min(max(JAWS_STIFF * far, -JAWS_FASTEST), JAWS_FASTEST)
                push = min(max(JAWS_BRAKE * (wants - v[j]), -most), most)
            applied[speed[arm, j]], load[arm, j] = carries + push, push
