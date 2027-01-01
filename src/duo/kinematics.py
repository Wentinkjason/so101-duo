"""Joints <-> claw, for one SO-101.

Joint vectors are five angles in radians (pan, lift, elbow, wrist, roll), counted from the zero of the arm's published URDF.
They mean the same thing for both arms: raw servo counts never leave bus.py and calibrate/. The jaws are not in here; they are
a width in mm.

Everything here works in the ARM'S frame: the same three directions as the desk's, the origin 30.4 mm in front of the arm's pan
axle, y counted from the URDF's base plane, which is 2.4 mm over the underside of the base plate. `Base` is the only place that
converts.

The claw's own frame has its origin at the tool point (between the fingertips, on the fixed finger's pad), x toward the fixed
finger, z out of the claw. Three numbers say how the claw stands:

    lean   0 = straight down, pi/2 = level, pointing outward; always in the arm's own vertical plane
    yaw    the compass heading of x. Says nothing when the claw is level: then use roll
    roll   the last joint itself. What a path blends, so the wrist never spins (docs/DESIGN.md, 1.2)

How it is solved. Seen from the side the arm is two links in one plane, and the pan joint turns that plane:

                  elbow
                  /   \\  FORE
         UPPER   /     \\
                /       wrist         From the tool point, the lean and the roll you get the wrist by going back along the claw.
         shoulder         |           Then shoulder, elbow and wrist are a triangle with three known sides.
             |            | TOOL
        ------------      v  tool point
"""
from __future__ import annotations

from dataclasses import dataclass
from math import acos, atan2, cos, hypot, pi, sin, sqrt

import numpy as np
from numba import njit

JOINTS = ("pan", "lift", "elbow", "wrist", "roll")
HOME = np.array([-0.031, -1.517, 1.522, -1.551, 3.201])
"""folded up over its own foot, rad"""
LOW = np.array([-1.920, -1.745, -1.690, -1.658, -2.744])
HIGH = np.array([1.920, 1.745, 1.690, 1.658, 2.841])
"""(5,) rad: how far each joint turns according to the URDF. A start, until calibrate.limits has measured an arm"""

AXLE = 30.4
"""the pan axle stands this far behind the frame's origin, mm"""
# The rest is read off the URDF (models/so101), mm and rad.
OUT, HEIGHT = 30.3992, 116.6                            # the lift axis: out from the pan axle, and up
UPPER, UPPER_AT = hypot(112.57, 28.0), atan2(112.57, 28.0)      # lift to elbow axis: length, and its slope at lift 0
FORE, FORE_AT = hypot(134.9, 5.2), atan2(5.2, 134.9)            # elbow to wrist axis: the same, at lift and elbow 0
SIDE = 0.1778                                           # the wrist runs this far to the right of the pan axle
TOOL = (7.9, -0.2181, 159.2274)                         # wrist axis to tool point, in the claw's own frame
ALONG = pi + 0.0486795                                  # the roll at which the jaws close along the arm
TO_ROLL = 61.1                                          # wrist axis to where the roll joint turns, along the claw
HINGE = (-28.1, 0.0, -74.73)                            # tool point to the thumb's hinge, in the claw's own frame


@dataclass(frozen=True)
class Base:
    """Where an arm stands on the desk."""

    x: float = 0.0
    z: float = 0.0
    """its frame's origin, mm, desk frame"""
    y: float = 0.0
    """how high that origin is over the desk top, mm: 2.4 when the base plate lies on the desk"""
    turn: float = 0.0
    """rad, like a yaw"""
    tip_x: float = 0.0
    tip_z: float = 0.0
    """how crooked it stands: turned about x and about z, rad. 0 unless calibrate.hand can't explain what it sees without
    them"""

    @property
    def axes(self) -> np.ndarray:
        """(3, 3) the arm's x, y and z as columns in the desk's frame: tipped about its own z, then x, then turned."""
        ct, st, cx, sx, cz, sz = (f(a) for a in (self.turn, self.tip_x, self.tip_z) for f in (cos, sin))
        turned = np.array([[ct, 0.0, -st], [0.0, 1.0, 0.0], [st, 0.0, ct]])
        about_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        about_z = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        return turned @ about_x @ about_z

    def to_arm(self, P: np.ndarray) -> np.ndarray:
        """Points (..., 3) from the desk's frame into the arm's."""
        return (np.asarray(P, float) - (self.x, self.y, self.z)) @ self.axes

    def to_desk(self, P: np.ndarray) -> np.ndarray:
        """Points (..., 3) from the arm's frame into the desk's."""
        return np.asarray(P, float) @ self.axes.T + (self.x, self.y, self.z)


@dataclass(frozen=True)
class Claw:
    """Where the claw is, for n poses."""

    P: np.ndarray
    """(n, 3) tool points, mm"""
    R: np.ndarray
    """(n, 3, 3) the claw's axes as columns"""
    lean: np.ndarray
    """(n,) rad"""
    yaw: np.ndarray
    """(n,) rad"""


def fk(q: np.ndarray) -> Claw:
    """Joints (n, 5) or (5,) -> where the claw is."""
    return Claw(*_fk(_rows(q, 5)))


def ik(P: np.ndarray, lean: np.ndarray | float, *, roll: np.ndarray | float | None = None,
       yaw: np.ndarray | float | None = None, near: float = ALONG) -> tuple[np.ndarray, np.ndarray]:
    """Tool points (n, 3) and lean, with EITHER the roll joint or the closing axis' heading given -> joints (n, 5) and how
    many mm each point is out of reach (n,), 0 when it is reached.

    Solved in closed form (two-link triangle), about 0.4 microseconds a pose, exact to 0.01 mm. It is the answer the arm works
    with: elbow up, tool point in front of the pan axle and at least 2 cm from it. Joint ranges are not looked at here: see
    `inside`. With a heading given, the roll comes out within half a turn of `near`; an arm whose hand was mounted the other way
    round wants its own folded roll there. The nearer the claw is to level, the less a heading says; past 87 degrees of lean
    don't use one."""
    if (roll is None) == (yaw is None):
        raise ValueError("ik needs either the roll joint or the heading of the closing axis, not both and not neither")
    P = _rows(P, 3)
    q, short = _ik(P, _each(lean, len(P)), _each(yaw if roll is None else roll, len(P)), roll is None)
    if roll is None and near != ALONG:
        q[:, 4] += 2 * pi * np.round((near - q[:, 4]) / (2 * pi))
    return q, short


def roll_for(P: np.ndarray, lean: np.ndarray | float, yaw: np.ndarray | float, *, near: float = ALONG) -> np.ndarray:
    """The roll joint (n,) that turns the closing axis to this heading. Undefined where the claw is level."""
    return ik(P, lean, yaw=yaw, near=near)[0][:, 4]


def heading(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
    """Direction from the pan axle to (x, z): 0 = straight out, positive to the right, rad."""
    return np.arctan2(x, AXLE - np.asarray(z, float))


def reach(x: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
    """Distance from the pan axle to (x, z), mm."""
    return np.hypot(x, np.asarray(z, float) - AXLE)


def links(q: np.ndarray) -> np.ndarray:
    """(n, 5) joints -> (n, 6, 3): shoulder, elbow, wrist, roll, tool point and thumb hinge, mm. What the arm looks like to
    checks that don't need its exact shape, and to the eyes when they leave the arm out of a picture. All of them lie in the
    middle of the printed parts, not on the servo horns."""
    q = _rows(q, 5)
    claw = fk(q)
    upper, fore = UPPER_AT - q[:, 1], FORE_AT - q[:, 1] - q[:, 2]
    out = np.stack([np.sin(q[:, 0]), np.zeros(len(q)), -np.cos(q[:, 0])], 1)
    up = np.array([0.0, 1.0, 0.0])
    shoulder = np.array([0.0, HEIGHT, AXLE]) + OUT * out
    elbow = shoulder + UPPER * (np.cos(upper)[:, None] * out + np.sin(upper)[:, None] * up)
    wrist = elbow + FORE * (np.cos(fore)[:, None] * out + np.sin(fore)[:, None] * up)
    return np.stack([shoulder, elbow, wrist, wrist + TO_ROLL * claw.R[:, :, 2], claw.P, claw.P + claw.R @ np.array(HINGE)], 1)


def inside(q: np.ndarray, low: np.ndarray, high: np.ndarray, spare: float = 0.006) -> np.ndarray:
    """(n,) yes or no: every joint inside its range, with `spare` rad to go."""
    q = np.atleast_2d(q)
    return ((q >= low + spare) & (q <= high - spare)).all(1)


def _rows(a: np.ndarray, width: int) -> np.ndarray:
    """(n, width) as the compiled code wants it: plain floats, one block of memory."""
    return np.ascontiguousarray(a, dtype=float).reshape(-1, width)


def _each(a: np.ndarray | float, n: int) -> np.ndarray:
    """One number for every pose, whether one was given or n."""
    return np.ascontiguousarray(np.broadcast_to(np.asarray(a, float), (n,)))


@njit(cache=True, nogil=True)
def _fk(q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The work of `fk`. In the arm's own plane every direction has three parts: out, up, and side (to the right)."""
    n = len(q)
    P, R, lean, yaw = np.empty((n, 3)), np.empty((n, 3, 3)), np.empty(n), np.empty(n)
    for i in range(n):
        pan, upper, fore = q[i, 0], UPPER_AT - q[i, 1], FORE_AT - q[i, 1] - q[i, 2]
        tilt, turn = pi / 2 - q[i, 1] - q[i, 2] - q[i, 3], ALONG - q[i, 4]
        cl, sl, ct, st, cp, sp = cos(tilt), sin(tilt), cos(turn), sin(turn), cos(pan), sin(pan)
        axes = ((ct * cl, ct * sl, st), (-st * cl, -st * sl, ct), (sl, -cl, 0.0))
        out, up, side = OUT + UPPER * cos(upper) + FORE * cos(fore), HEIGHT + UPPER * sin(upper) + FORE * sin(fore), SIDE
        for k in range(3):
            o, u, s = axes[k]
            out, up, side = out + TOOL[k] * o, up + TOOL[k] * u, side + TOOL[k] * s
            R[i, 0, k], R[i, 1, k], R[i, 2, k] = o * sp + s * cp, u, s * sp - o * cp
        P[i, 0], P[i, 1], P[i, 2] = out * sp + side * cp, up, AXLE - out * cp + side * sp
        lean[i], yaw[i] = _wrap(tilt), atan2(R[i, 2, 0], R[i, 0, 0])
    return P, R, lean, yaw


@njit(cache=True, nogil=True)
def _ik(P: np.ndarray, lean: np.ndarray, turned: np.ndarray, by_yaw: bool) -> tuple[np.ndarray, np.ndarray]:
    """The work of `ik`. `turned` is the heading when `by_yaw`, else the roll joint."""
    n = len(P)
    q, short = np.empty((n, 5)), np.empty(n)
    near, far = abs(UPPER - FORE) + 1.0, UPPER + FORE
    for i in range(n):
        x, y, z = P[i, 0], P[i, 1], P[i, 2] - AXLE
        cl, sl, away = cos(lean[i]), sin(lean[i]), atan2(x, -z)
        pan, turn = away, ALONG - turned[i]
        for _ in range(30):                       # a heading ties pan and roll together: Newton, 3 or 4 rounds. A roll takes one
            bends = 0.0
            if by_yaw:
                rest = turned[i] - pan + pi / 2
                turn = atan2(sin(rest) * cl, cos(rest))
                bends = cl * (TOOL[1] * sin(turn) - TOOL[0] * cos(turn)) / max(cos(rest) ** 2 + (cl * sin(rest)) ** 2, 1e-9)
            side = SIDE + TOOL[0] * sin(turn) + TOOL[1] * cos(turn)
            out = sqrt(max(x * x + z * z - side * side, 1e-9))
            miss, slope = pan - away + atan2(side, out), 1.0 + bends / out
            pan -= miss / (slope if slope > 0.2 else 1.0)
            if not by_yaw or abs(miss) < 1e-10:
                break
        along = TOOL[0] * cos(turn) - TOOL[1] * sin(turn)
        r, h = out - OUT - (along * cl + TOOL[2] * sl), y - HEIGHT - (along * sl - TOOL[2] * cl)      # shoulder to wrist
        far_off = hypot(r, h)
        d = min(max(far_off, near), far)
        upper = atan2(h, r) + acos(min(1.0, max(-1.0, (UPPER * UPPER + d * d - FORE * FORE) / (2 * UPPER * d))))
        fore = atan2(h - UPPER * sin(upper), r - UPPER * cos(upper))
        lift = _wrap(UPPER_AT - upper)
        elbow = _wrap(FORE_AT - fore - lift)
        q[i, 0], q[i, 1], q[i, 2] = pan, lift, elbow
        q[i, 3], q[i, 4] = _wrap(pi / 2 - lean[i] - lift - elbow), ALONG - turn
        short[i] = max(far_off - far, near - far_off, 0.0)
    return q, short


@njit(cache=True, nogil=True)
def _wrap(a: float) -> float:
    """The same angle between -pi and pi."""
    return (a + pi) % (2 * pi) - pi
