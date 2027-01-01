"""How a block sits in the fingers.

The two jaws are not alike. The fixed finger stands still and is stepped: its pad reaches 16 mm up from the tip, above that it
draws back. The thumb swings on a hinge, so its tip travels on an arc and needs free air beside the block to open. So a grip is
more than a point: which side the finger is on, how far off the block's middle, how deep, and how far the claw leans.

A block that was taken with the claw leaning is set down with the claw leaning the same way, or it lands crooked. That is why
`Hold` is chosen for the grab and the put-down together (plan.moves does it).

What the claw itself is shaped like is in shape.py; `fingers` is handed on from there.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations, product
from math import asin, atan2, cos, degrees, hypot, inf, isfinite, pi, radians, sin, sqrt

import numpy as np
from numba import njit

from duo.config import ArmConfig
from duo.errors import NoWay
from duo.kinematics import ALONG, AXLE, SIDE, TOOL, Base, heading, ik
from duo.shape import fingers, lowest_tips, skin
from duo.world import LEANS, Kind, Place, Thing, height, outline, put, turned as turned_by

__all__ = ["Grip", "Held", "Hold", "aimed", "beside", "by_its_ends", "ease", "fingers", "grip", "looks_the_same", "low_for", "opening", "roll_inside", "room_to_open",
           "side_by_side", "tilt_for"]

TOUCH = 0.7
"""mm of air between the finger and the block when the claw stands round it. Closing the jaws takes it up"""
PAD_TOP = 4.5
"""the finger's pad ends this far over the tool point, mm; above that the finger steps back"""
SETTLES = 0.7
"""mm a block is still over its place when the claw has come to the end of its way: the jaws let it down the rest"""
PAD, STICKS = 16.0, 0.6
"""mm from the tip that the pads reach up, and the friction between them and wood"""
CROOKED = radians(4.0)
"""a block is put down level to within this"""
BITE = 6.0
"""mm of a block that each finger has to have beside it. A claw that leans the way it closes has one of them higher than the other"""
LEVEL = 2.0
"""mm that the thumb's tip may be over the finger's, at the most, when they hold something low and wide"""
SPARE, ROUGH = 1.0, 0.1
"""mm of air that several blocks in one grab get on each side; and that stays between two of them when they are squeezed together"""
ASKEW, UNEVEN = radians(8.0), 10.0
"""how far blocks that are to be squeezed together may be turned against each other; and mm, how far one may stick out at its end"""
MOST_TILT = 14.0
"""degrees: no claw is tipped over farther than this to bring its thumb down. That makes 82 mm the widest, with the air on
both sides. Three logs in the simulator, 76 to 81 mm from outside to outside: 5 of 5 held; 82 to 87: 6 of 8 lost"""


@dataclass(frozen=True)
class Hold:
    """Which of the many ways to hold a block."""

    along: float = 0.0
    """mm from its middle along its length. 16 either way is often the only way in a pile"""
    side: int = 1
    """+1: the fixed finger stands a quarter turn from the block's yaw; -1: on the other side"""
    lean: float = 0.0
    """of the claw, rad"""
    low: float | None = None
    """mm between the fingertips and the block's underside; None = the rule for its height (`low_for`)"""
    ends: bool = False
    """by its two short ends, and not by its long sides: then it can be laid flat against another one, with no finger between. `side` counts from
    its yaw and a quarter turn then, and `along` goes across it"""


@dataclass(frozen=True)
class Grip:
    """Where the claw stands when it has the block, in the arm's frame."""

    P: np.ndarray
    """(3,) tool point, mm"""
    R: np.ndarray
    """(3, 3) the claw's axes as columns"""
    lean: float
    yaw: float
    width: float
    """mm between the pads when they are closed on it"""
    hold: Hold

    def joints(self, arm: ArmConfig | None = None) -> tuple[np.ndarray, float]:
        """The five joints that put the claw there, rad, and how many mm are missing when they can't. Exact for a level claw too, where
        the heading `yaw` says nothing. Ranges are not looked at; but with `arm`, a roll that is outside its range is given as the one a
        full turn away when that is inside."""
        pan = _pan_of(self.P, self.R)
        ahead, side = np.array([sin(pan), 0.0, -cos(pan)]), np.array([cos(pan), 0.0, sin(pan)])
        level = cos(self.lean) * ahead + np.array([0.0, sin(self.lean), 0.0])      # where x points when the jaws close along the arm
        q, short = ik(self.P, self.lean, roll=ALONG - atan2(self.R[:, 0] @ side, self.R[:, 0] @ level))
        if arm is not None:
            q[:, 4] = roll_inside(q[:, 4], arm)
        return q[0], float(short[0])


def grip(thing: Thing | Place, kind: Kind, hold: Hold, base: Base) -> Grip:
    """Where the claw has to be to hold this block this way where it is (or where it is to go)."""
    axes, origin = _stands(base)
    high, across, turned = height(kind, thing.up), outline(kind, thing.up)[0 if hold.ends else 1], _turned(thing, hold)
    low = low_for(high, round=kind.round, on_desk=thing.foot < 5.0) if hold.low is None else hold.low
    spot = (thing.x + hold.along * cos(turned), thing.foot, thing.z + hold.along * sin(turned))
    yaw = turned + hold.side * pi / 2 - base.turn
    P, R = _round_it((np.array(spot) - origin) @ axes, axes[1].copy(), yaw, hold.lean, across, high, low, *_touching(round(across, 1)))
    return Grip(P, R, hold.lean, atan2(R[2, 0], R[0, 0]), across, replace(hold, low=low))


def _turned(thing: Thing | Place, hold: Hold) -> float:
    """The yaw of the sides that the fingers are beside."""
    return thing.yaw + (pi / 2 if hold.ends else 0.0)


def roll_inside(roll: np.ndarray, arm: ArmConfig) -> np.ndarray:
    """The same rolls, or those a full turn away where that is what this arm's range takes. (A hand can be mounted either way round.)"""
    return np.where(roll > arm.high[4], roll - 2 * pi, np.where(roll < arm.low[4], roll + 2 * pi, roll))


def beside(g: Grip, room: float) -> Grip:
    """The same claw `room` mm away on the finger's side: where it comes down, and where it backs off to."""
    return replace(g, P=g.P + room * np.array([cos(g.yaw), 0.0, sin(g.yaw)]))


class Held:
    """A block in the claw: how it sits there, and therefore where the claw must go to set it down somewhere.

    It sits there as it stood when it was taken, its far side against the finger. Only a tall one is turned a little by the squeeze, and a
    thin one that the jaws have closed on at a slant."""

    def __init__(self, g: Grip, thing: Thing, kind: Kind, base: Base, several: Several | None = None) -> None:
        """several = what `thing` is made of, when it is more than one block: then it is as it lay before the jaws closed."""
        if several is not None:
            g, thing, kind = _closed_up(g, several, base)
        self.grip, self.kind, self.name, self.base, self.parts = g, kind, thing.name, base, several.parts if several else ()
        axes, origin = _stands(base)
        body, middle = _pose(thing, kind)
        self._axes = g.R.T @ axes.T @ body                                         # the block's long, wide and thick in the claw's frame
        self._middle = g.R.T @ ((middle - origin) @ axes - g.P) + np.array([TOUCH, 0.0, 0.0])
        self._settle()

    def _settle(self) -> None:
        """Turn it to where the squeeze turns it: a tall one until it leans on the finger's steps, about the top edge of its pad; a thin one
        that the jaws have closed on at a slant, flat against the pads."""
        k = int(np.abs(self._axes[2]).argmax())                                    # which of its sides runs along the claw
        high = self.kind.size[k]
        if high <= RIDE_HIGH[0]:
            self._lie_flat(min(PAD, high - (self.grip.hold.low or 0.0)))
            return
        up = -np.sign(self._axes[2, k]) * self._axes[:, k]
        stood = atan2(up[0], -up[2])
        turn = float(np.clip(stood, *np.radians([np.interp(high, RIDE_HIGH, lean) for lean in (RIDE_LEAST, RIDE_MOST)]))) - stood
        if abs(turn) < 1e-6:
            return
        c, s = cos(turn), sin(turn)
        about = np.array([0.0, 0.0, -PAD_TOP])
        R = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])                 # its top toward the finger
        self._axes, self._middle = R @ self._axes, about + R @ (self._middle - about)

    def _lie_flat(self, deep: float) -> None:
        """`deep` = mm of it between the pads. Jaws that close at a slant touch it at two opposite edges, and turn it flat if that lever is
        longer than what friction can hold. So a log on edge turns, and one that lies flat, or a cube, stays as it stood."""
        k = int(np.abs(self._axes[0]).argmax())
        normal, across = np.sign(self._axes[0, k]) * self._axes[:, k], self.kind.size[k]
        slant = float(np.arccos(min(1.0, normal[0])))
        if slant < 1e-3 or not _lever_turns(deep, across, slant):
            return
        face = self._middle[0] + np.abs(self._axes[0]) @ np.array(self.kind.size) / 2
        a = np.cross(normal, (1.0, 0.0, 0.0)) / sin(slant)
        K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        self._axes = (np.eye(3) + sin(slant) * K + (1 - cos(slant)) * K @ K) @ self._axes
        self._middle = np.array([face - across / 2, self._middle[1], self._middle[2]])

    @property
    def names(self) -> tuple[str, ...]:
        """Of every block in it."""
        return tuple(part.name for part in self.parts) or (self.name,)

    def laid(self, where: Place, R: np.ndarray) -> tuple[Thing, ...]:
        """Every block in it, when it is let go of at this place by a claw with the axes R."""
        whole = put(Thing(self.kind.name, self.name, 0.0, 0.0, 0.0), where)
        if not self.parts:
            return (whole,)
        x, _, z = _stands(self.base)[0] @ R @ self._axes[:, 1] * self.kind.size[1] / len(self.parts)
        return tuple(replace(put(part, where), x=where.x + n * x, z=where.z + n * z)
                     for part, n in zip(self.parts, np.arange(len(self.parts)) - (len(self.parts) - 1) / 2))

    @property
    def sits(self) -> tuple[np.ndarray, np.ndarray]:
        """Its long, wide and thick side as columns, and its middle, mm, in the claw's frame."""
        return self._axes, self._middle

    def claw_for(self, place: Place, *, crooked: float = CROOKED) -> list[Grip]:
        """Every way to have the claw so that the block is at `place`: as it is, and turned end for end where its shape allows.
        The levelest first. One that leaves it more crooked than that (4 degrees) isn't among them, nor one with the claw in the desk.
        Nobody has asked yet whether the arm gets there."""
        axes, origin = _stands(self.base)
        body, middle = _pose(place, self.kind)
        found: list[tuple[float, Grip]] = []
        for same in looks_the_same(self.kind.size, self.kind.round):
            want = axes.T @ body @ same @ self._axes.T                              # the claw that would have it there exactly
            if want[1, 2] > 0.35:                                                  # from below: never
                continue
            g, off = self._nearest(want, middle, place)
            over_desk = (g.P + fingers(g.width) @ g.R.T) @ axes[1] + origin[1]
            if off < crooked and over_desk.min() > 0.0 and not any(np.abs(g.R - o.R).max() < 0.01 for _, o in found):
                found.append((round(degrees(off), 1), g))
        return [g for _, g in sorted(found, key=lambda f: f[0])]

    def _nearest(self, want: np.ndarray, middle: np.ndarray, place: Place) -> tuple[Grip, float]:
        """The claw nearest to the axes `want` that five joints can make: its own z stays in the arm's upright plane. -> and by
        how much the block is turned because of that, rad

        A block that comes down a little crooked touches with its lowest edge and then falls level. On a slick desk its foot slides out
        and its middle stays where it is, so its middle is what is put over the place."""
        axes, origin = _stands(self.base)
        goal = (middle - origin) @ axes
        half = np.array(self.kind.size) / 2
        R, P = want, goal - want @ self._middle
        for _ in range(8):
            R, lean = _in_plane(want, P)
            drop = height(self.kind, place.up) / 2 - np.abs(axes[1] @ R @ self._axes) @ half      # its lowest corner on the surface
            P = goal - R @ self._middle - axes[1] * drop
        R, lean = _in_plane(want, P)
        turned = _turned(place, self.grip.hold)
        side = R[:, 0] @ axes.T @ np.array([-sin(turned), 0.0, cos(turned)])
        from_middle = float(-self._middle @ R.T @ axes.T @ np.array([cos(turned), 0.0, sin(turned)]))
        hold = replace(self.grip.hold, along=from_middle, side=1 if side > 0 else -1, lean=lean)
        off = float(np.arccos(np.clip((np.trace(R @ want.T) - 1) / 2, -1, 1)))
        return Grip(P, R, lean, atan2(R[2, 0], R[0, 0]), self.grip.width, hold), off

    def where(self, P: np.ndarray, R: np.ndarray) -> Thing:
        """Where the block is while the claw is at P, R: what the eyes should see while it is carried."""
        axes, origin = _stands(self.base)
        return _thing(axes @ R @ self._axes, (P + R @ self._middle) @ axes.T + origin, self.kind, self.name)

    def rocks(self, g: Grip) -> float:
        """mm its middle comes down when it rocks level from where this claw has it, a little crooked, its lowest corner on the desk."""
        upright = np.abs(_stands(self.base)[0][1] @ g.R @ self._axes)
        return float((upright - (upright == upright.max())) @ np.array(self.kind.size) / 2)

    def shape(self, n: int = 400) -> np.ndarray:
        """(about n, 3) points on the block in the claw's frame, to be carried along in every clearance check."""
        return _surface(self.kind.size, self.kind.round, n) @ self._axes.T + self._middle


@dataclass(frozen=True)
class Several:
    """Blocks that lie flat next to each other, taken in one grab. Closing the jaws slides them together."""

    whole: Thing
    """all of them as one, gaps included: what the claw comes down round"""
    kind: Kind
    """what that is like"""
    closed: Kind
    """and when they are together"""
    parts: tuple[Thing, ...]
    """each of them, from one side to the other"""


def side_by_side(things: Sequence[Thing], kind: Kind) -> Several:
    """These blocks of one kind as one. Raises NoWay when they don't lie like that, or are too wide together for a hand."""
    first, names, (long, wide) = things[0], " and ".join(t.name for t in things), outline(kind, "flat")
    if any(t.up != "flat" or t.tilt > LEANS or abs(t.foot - first.foot) > 3.0 or t.kind != kind.name for t in things) or kind.round:
        raise NoWay(f"{names} don't all lie flat at one height, so they can't be taken in one grab")
    turns = [(t.yaw - first.yaw + pi / 2) % pi - pi / 2 for t in things]
    yaw = first.yaw + sum(turns) / len(things)
    x, z = (np.array([getattr(t, axis) for t in things]) for axis in ("x", "z"))
    over, along = x * sin(yaw) - z * cos(yaw), x * cos(yaw) + z * sin(yaw)
    gaps = np.diff(np.sort(over)) - wide
    if np.ptp(turns) > ASKEW or np.ptp(along) > UNEVEN or gaps.min() < -wide / 4:
        raise NoWay(f"{names} don't lie side by side, so they can't be taken in one grab")
    across = float(np.ptp(over)) + wide + 2 * SPARE
    if not isfinite(thumb_down(across)):
        raise NoWay(f"{names} are {across:.0f} mm wide together, gaps and all, and that is too much for one hand: push them closer first")
    mid, out = (over.min() + over.max()) / 2, along.mean()
    whole = Thing(f"{len(things)} {kind.name}s", names, mid * sin(yaw) + out * cos(yaw), out * sin(yaw) - mid * cos(yaw), yaw, first.foot,
                  sure=min(t.sure for t in things))
    loose = replace(kind, name=whole.kind, size=(long, across, kind.size[2]), parts=len(things), grams=kind.grams * len(things))
    return Several(whole, loose, replace(loose, size=(long, len(things) * (wide + ROUGH), kind.size[2])), tuple(things[k] for k in np.argsort(over)))


def _closed_up(g: Grip, it: Several, base: Base) -> tuple[Grip, Thing, Kind]:
    """How they sit once the jaws have closed: the finger stands still, so everything slides over to it, and the middle by half of all the gaps."""
    wide = it.closed.size[1]
    x, _, z = base.axes @ g.R[:, 0] * (it.kind.size[1] - wide) / 2 / hypot(g.R[0, 0], g.R[2, 0])
    return replace(g, width=wide), replace(it.whole, x=it.whole.x + x, z=it.whole.z + z), it.closed


RIDE_HIGH, RIDE_LEAST, RIDE_MOST = (30.0, 40.0, 60.0), (-10.0, 0.0, 4.8), (25.0, 16.5, 7.9)
"""for blocks this high, mm: by how many degrees at least and at most their top leans toward the finger once they are squeezed. One of
30 mm stays as it stood; one of 60 always ends up on the finger's steps"""


def low_for(high: float, *, round: bool = False, on_desk: bool = True) -> float:
    """How far over a block's underside the fingertips go, mm: never closer to the desk than 4, 6.4 where the block is high
    enough. A round one is held deeper, because it squirts out when only its top is held."""
    if round:
        return 8.5
    if high < 22.0:
        return 4.0 if on_desk else 3.0
    return 8.0 if high < 28.0 else 12.5 if high < 50.0 else 18.0


def by_its_ends(kind: Kind, thing: Thing) -> bool:
    """Can it be held by its two ends? When it lies flat and isn't too long for that."""
    long, across = outline(kind, thing.up)
    return thing.up == "flat" and not thing.tilt and not kind.round and kind.parts == 1 and long > across and isfinite(thumb_down(long))


@lru_cache(maxsize=64)
def thumb_down(across: float) -> float:
    """By how much (rad) the line from thumb to finger has to rise so that the thumb's tip is no higher than the finger's. Jaws that are open wide have
    it far above: 18 mm at 75, and a flat log is 15 high, so the thumb would come down on top of it. In the simulator a log
    held by its ends was lost 3 times of 3 with 8 degrees, 3 of 6 with 9 and 10, and none of 12 from 11 on. inf = no claw can be tipped over that far."""
    hand, thumb = np.split(fingers(across), [len(skin("hand"))])
    for tilt in np.radians(np.arange(0.0, MOST_TILT, 0.5)):
        up = np.array([sin(tilt), 0.0, -cos(tilt)])
        if (thumb @ up).min() - (hand @ up).min() <= LEVEL:
            return float(tilt)
    return inf


def tilt_for(kind: Kind, up: str, *, ends: bool = False) -> float:
    """By how much (rad) a block wants the line from thumb to finger to rise, the thumb lower than the finger, so that closing doesn't
    turn it. 0 for most: a claw straight down is best. inf = it is too wide.

    A flat wide one: open to 50 mm the thumb's pad slants, and its upper corner would push on the block's top edge and turn it out of the
    jaws. By its ends: see `thumb_down`. A tall one: it ends up leaning on the finger's steps anyway, so it is taken like that."""
    high, across = height(kind, up), outline(kind, up)[1]
    if ends:
        return thumb_down(outline(kind, up)[0])
    return max(radians(4.5), thumb_down(across)) if high < 20.0 and across > 35.0 else radians(6.5) if high >= 50.0 and across >= 25.0 else 0.0


def ease(kind: Kind) -> float:
    """Squeeze (0..1) for a block of this kind."""
    return min(1.0, max(0.0, kind.squeeze))


def turned_flat(kind: Kind, up: str, slant: float) -> bool:
    """Do jaws that close on it at this slant (rad) turn it flat against their pads? Then it has to be let go of by a claw that stands upright
    beside it, however the one leaned that took it."""
    high = height(kind, up)
    return high <= RIDE_HIGH[0] and not kind.round and _lever_turns(min(PAD, high - low_for(high)), outline(kind, up)[1], slant)


def _lever_turns(deep: float, across: float, slant: float) -> bool:
    return deep * cos(slant) - across * sin(slant) >= STICKS * across


def aimed(g: Grip, where: Place, arm: ArmConfig) -> Grip:
    """Where the claw has to be told to go so that the block ends up at `where`: see `aims_off`."""
    return replace(g, P=g.P + aims_off(np.array([g.yaw]), where, arm)[0])


def aims_off(yaw: np.ndarray, where: Place | Thing, arm: ArmConfig) -> np.ndarray:
    """(n, 3) mm, arm's frame: by how much claws with these headings aim beside the place where they put a block down. A little higher, because
    the jaws let it down the last bit, and off by what letting go has been measured to move it (calibrate.hand)."""
    x, z = arm.base.to_arm(np.array([where.x, 0.0, where.z]))[[0, 2]]
    out, c, s = float(heading(x, z)), np.cos(yaw), np.sin(yaw)
    finger, jaws, ahead, side = arm.landing
    return np.stack([-(finger * c - jaws * s + ahead * sin(out) + side * cos(out)), np.full(len(yaw), SETTLES),
                     -(finger * s + jaws * c - ahead * cos(out) + side * sin(out))], 1)


def room_to_open(kind: Kind, up: str, *, snug: bool = False) -> float:
    """How much free air (mm) the thumb needs beside a block to let go of it: about 26, or 21 when it only opens by 5 mm. That is how
    thick it is and how far it opens, and 4 mm for a neighbour that doesn't stand quite where it should."""
    high, across = height(kind, up), outline(kind, up)[1]
    thumb = fingers(across + opening(snug))[len(skin("hand")):]
    over_foot = low_for(high, round=kind.round) + skin("hand")[:, 2].max() - thumb[:, 2]
    return float(-thumb[over_foot < max(high, 25.0), 0].min() - across + 4.0)


def opening(snug: bool = False) -> float:
    """By how many mm the jaws open to let go."""
    return 5.0 if snug else 10.0


# ------------------------------------------------------------------ where the claw stands
@lru_cache(maxsize=64)
def _stands(base: Base) -> tuple[np.ndarray, np.ndarray]:
    """The arm's axes (as columns) and origin in the desk's frame. A base is asked thousands of times while a plan is made."""
    return base.axes, np.array([base.x, base.y, base.z])


@njit(cache=True, nogil=True)
def _axes(pan: float, lean: float, turn: float) -> np.ndarray:
    """(3, 3) the claw's axes for these angles; `turn` is how far the jaws are turned from closing along the arm."""
    cl, sl, ct, st, cp, sp = cos(lean), sin(lean), cos(turn), sin(turn), cos(pan), sin(pan)
    R = np.empty((3, 3))
    for k, (out, up, side) in enumerate(((ct * cl, ct * sl, st), (-st * cl, -st * sl, ct), (sl, -cl, 0.0))):
        R[0, k], R[1, k], R[2, k] = out * sp + side * cp, up, side * sp - out * cp
    return R


@njit(cache=True, nogil=True)
def _round_it(p: np.ndarray, up: np.ndarray, yaw: float, lean: float, wide: float, high: float, low: float, finger: np.ndarray,
              tips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tool point and axes of a claw whose lowest tip is `low` mm over the block's underside at `p`, the finger TOUCH mm off its far
    side. Height and heading depend on each other a little, so it takes a few rounds."""
    close = np.array([cos(yaw), 0.0, sin(yaw)])
    close = close - up * (close @ up)                                              # level on the desk, however the arm stands on it
    close = close / np.linalg.norm(close)
    P, pan = p + up * (low + 6.0), atan2(p[0], AXLE - p[2])
    R = np.eye(3)
    for _ in range(12):
        for _ in range(12):
            rest = yaw - pan + pi / 2
            turn = atan2(sin(rest) * cos(lean), cos(rest))
            side = SIDE + TOOL[0] * sin(turn) + TOOL[1] * cos(turn)
            was, pan = pan, atan2(P[0], AXLE - P[2]) - asin(side / hypot(P[0], AXLE - P[2]))
            if abs(pan - was) < 1e-7:
                break
        R = _axes(pan, lean, turn)
        upward, closing = up @ R, close @ R                                        # both as the claw sees them
        lowest = 1e9
        for t in tips:
            lowest = min(lowest, upward[0] * t[0] + upward[1] * t[1] + upward[2] * t[2])
        tool = low - lowest
        near, bottom, at_bottom = 1e9, 1e9, 0.0
        for f in finger:
            y = tool + upward[0] * f[0] + upward[1] * f[1] + upward[2] * f[2]
            x = closing[0] * f[0] + closing[1] * f[1] + closing[2] * f[2]
            if 0.0 < y < high and x < near:
                near = x
            if y < bottom:
                bottom, at_bottom = y, x
        if near > 1e8:                            # so leaned that the finger passes over the block: no hold, but a pose
            near = at_bottom
        was_at, P = P, p + up * tool + close * (wide / 2 + TOUCH - near)
        if np.abs(P - was_at).max() < 1e-3:
            break
    return P, R


def _pan_of(P: np.ndarray, R: np.ndarray) -> float:
    """The pan joint of an arm whose claw stands like this: its wrist says it."""
    x, _, z = P - R @ np.array(TOOL)
    return atan2(x, AXLE - z) - asin(min(1.0, SIDE / max(hypot(x, AXLE - z), 1e-6)))


def _in_plane(want: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, float]:
    """The axes nearest to `want` with z in the upright plane the arm has when the tool point is at P, and their lean."""
    R, lean = want, 0.0
    for _ in range(6):
        pan = _pan_of(P, R)
        ahead, side = np.array([sin(pan), 0.0, -cos(pan)]), np.array([cos(pan), 0.0, sin(pan)])
        lean = atan2(want[:, 2] @ ahead, -want[1, 2])
        level = cos(lean) * ahead + np.array([0.0, sin(lean), 0.0])
        R = _axes(pan, lean, atan2(want[:, 0] @ side, want[:, 0] @ level))
    return R, lean


# ------------------------------------------------------------------ how a block lies
def _pose(thing: Thing | Place, kind: Kind) -> tuple[np.ndarray, np.ndarray]:
    """Its long, wide and thick side as columns, and its middle, mm, in the desk's frame."""
    c, s = cos(thing.yaw), sin(thing.yaw)
    level, up, other = np.array([c, 0.0, s]), np.array([0.0, 1.0, 0.0]), np.array([s, 0.0, -c])
    body = np.stack({"flat": (level, other, up), "edge": (level, up, -other), "end": (up, level, other)}[thing.up], 1)
    tilt = getattr(thing, "tilt", 0.0)
    if tilt:
        body = _tipped(tilt, thing.tilt_to) @ body
    return body, np.array([thing.x, thing.foot + np.abs(body[1]) @ np.array(kind.size) / 2, thing.z])


def _thing(body: np.ndarray, middle: np.ndarray, kind: Kind, name: str) -> Thing:
    """The other way round: a block with these sides and this middle, in words."""
    k = int(np.abs(body[1]).argmax())
    up = {0: "end", 1: "edge", 2: "flat"}[k]
    top = np.sign(body[1, k]) * body[:, k]
    tilt, to = float(np.arccos(min(1.0, top[1]))), atan2(top[2], top[0])
    level = (_tipped(tilt, to).T @ body)[:, 1 if k == 0 else 0]
    yaw = (atan2(level[2], level[0]) + pi / 2) % pi - pi / 2
    foot = middle[1] - np.abs(body[1]) @ np.array(kind.size) / 2
    return Thing(kind.name, name, float(middle[0]), float(middle[2]), yaw, foot=float(foot), up=up, tilt=tilt,
                 tilt_to=to if tilt > 1e-6 else 0.0)


def _tipped(tilt: float, to: float) -> np.ndarray:
    """(3, 3) what leaning over by `tilt` toward the heading `to` does to a thing that stood level."""
    x, z, c, s = cos(to), sin(to), cos(tilt), sin(tilt)
    return np.array([[x * x * c + z * z, x * s, x * z * (c - 1)], [-x * s, c, -z * s], [x * z * (c - 1), z * s, z * z * c + x * x]])


@lru_cache(maxsize=32)
def looks_the_same(size: tuple[float, float, float], is_round: bool) -> tuple[np.ndarray, ...]:
    """Every way to turn a block onto itself, in its own axes. A round one, which could be turned by any angle, by every 15 degrees."""
    found = []
    for order, signs in product(permutations(range(3)), product((1.0, -1.0), repeat=3)):
        S = np.zeros((3, 3))
        S[order, range(3)] = signs
        if np.linalg.det(S) > 0 and all(abs(size[o] - size[k]) < 0.1 for k, o in enumerate(order)):
            found.append(S)
    if not is_round:
        return tuple(found)
    spins = [np.array([[cos(a), -sin(a), 0.0], [sin(a), cos(a), 0.0], [0.0, 0.0, 1.0]]) for a in np.radians(range(0, 360, 15))]
    return tuple(a @ S for a in spins for S in (np.eye(3), np.diag([1.0, -1.0, -1.0])))


@lru_cache(maxsize=32)
def _surface(size: tuple[float, float, float], is_round: bool, n: int) -> np.ndarray:
    """(about n, 3) points evenly over a block, every edge and corner among them, its middle at 0."""
    long, wide, thick = size
    step = sqrt(2 * (long * wide + long * thick + wide * thick) / n)
    x, y, z = (np.linspace(-d / 2, d / 2, max(2, int(round(d / step)) + 1)) for d in size)
    if is_round:
        rim = np.linspace(0, 2 * pi, max(8, int(pi * long / step)), endpoint=False)
        side = [(long / 2 * cos(a), long / 2 * sin(a), h) for a in rim for h in z]
        ends = [(u, v, h) for u in x for v in y for h in (z[0], z[-1]) if hypot(u, v) < long / 2]
        return np.array(side + ends)
    P = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).reshape(-1, 3)
    return P[(np.abs(np.abs(P) - np.array(size) / 2) < 1e-9).any(1)]


@lru_cache(maxsize=256)
def _touching(width: float) -> tuple[np.ndarray, np.ndarray]:
    """What counts when the claw is closed on something this wide: the finger's side toward it, and every tip that may be the lowest."""
    finger = skin("hand")
    return np.ascontiguousarray(finger[(finger[:, 2] > -80.0) & (finger[:, 0] < 12.0)]), lowest_tips(width)
