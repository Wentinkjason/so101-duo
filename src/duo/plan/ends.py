"""Both ends of a carry: how the claw comes down round a block, and how the fingers get out from round it again where it is set down.

The hand flies exactly what is found here, and `Moves.refused` asks here as well: so what the plan takes for possible, the hand does.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from math import cos, radians, sin
from typing import NamedTuple

import numpy as np

from duo.config import ArmConfig
from duo.errors import NoWay, OutOfReach
from duo.grip import CROOKED, SETTLES, Grip, Held, aimed, beside, opening
from duo.kinematics import fk, ik, inside
from duo.pacing import DT, pace
from duo.plan.room import CLEAR, Room
from duo.plan.routes import ALOFT, Way, out_of_reach, reached, route
from duo.world import Place

BESIDE, ENOUGH_AIR = (7.0, 5.0, 3.5, 2.0), 4.0
"""mm of air the finger has beside a block on the way down, and the thumb as well: tried in turn, until there is that much on its other side
as well"""
BACK_OFF = 3.5
"""mm the finger backs away from a block that it has let go of"""
TILTS = np.radians([0.0, 0.5, 1.0, 1.5, 2.0])
"""the claw may tilt outward by so much while it does: far out, where 3.5 mm straight back would ask a joint for 15 degrees in no time"""
ROCKS = radians(15.0)
"""a block may be put down this crooked when there is no better way: on its side or its edge it rocks level by itself"""
ROCKS_ALONE = 0.3
"""mm: a block whose middle has farther to come down than this until it lies level is pressed level, not dropped"""
FALLS = 25.0
"""mm before its end that a way is where it is told to be: from there on it goes straight down"""
HOLDS_STILL = 50
"""rows that the finger stays where it is while the thumb opens, half a second"""


class Beside(NamedTuple):
    """Where the open claw comes down beside a block, before it closes on it."""

    air: float
    """mm of it on both sides of the finger, this block's and its neighbour's"""
    off: float
    """mm the finger is beside the block"""
    wide: float
    """mm the jaws are open"""
    q: np.ndarray
    """(5,) the joints there"""


def comes_down(g: Grip, arm: ArmConfig, others: Room) -> tuple[Beside | None, set[str]]:
    """Where the claw that is to close like this comes down, with the most air; None = nowhere. And who bars the rest. others = the desk without
    the block itself."""
    barred: set[str] = set()
    closed = reached(g, arm)
    if closed is None or not others.off_itself(closed, g.width)[0]:
        return None, barred
    best: Beside | None = None
    for off in BESIDE:
        down, wide = beside(g, off), g.width + 2 * off + 1.5
        there = reached(down, arm)
        if there is None:
            continue
        bar = int(others.below(down.P, down.R, wide)[0])
        if bar != CLEAR:
            barred.add(others.names[bar] if bar >= 0 else "the desk")
            continue
        air = min(off, float(others.gaps(there, wide)[0, :-1].min(initial=off)))
        if best is None or air > best.air + 0.5:
            best = Beside(air, off, wide, there)
        if air > ENOUGH_AIR:
            break
    return best, barred


class Down(NamedTuple):
    """One way to set a block down."""

    aim: Grip
    """where the claw goes"""
    way: Way
    """how it gets there with the block"""
    out: Way
    """how the finger gets away from it"""
    widths: np.ndarray
    """mm the jaws are open on each row of that"""


def set_downs(q0: np.ndarray, held: Held, where: Place, arm: ArmConfig, room: Room) -> Iterator[Down]:
    """Every way for this arm to set down what it holds, from joints q0, the levelest first. Those that leave it crooked only come when there is no
    other one. Raises NoWay or OutOfReach when there is none at all.

    An arm whose blocks land 9 mm short is told to go 9 mm farther (`grip.aimed`), and its fingers are where the block lands all the same. So what
    has to keep clear is looked at where the block is to stand, and only the joints are told otherwise."""
    why: NoWay | OutOfReach | None = None
    found = False
    for crooked in (CROOKED,) if where.up == "end" else (CROOKED, ROCKS):
        for g in held.claw_for(where, crooked=crooked):
            over = replace(g, P=g.P + (0.0, SETTLES, 0.0))
            try:
                out, widths = way_out(held, over, arm, room)
                way = route(q0, over, arm, room, held=held)
                aim, way, out = _told(aimed(g, where, arm), way, out, arm)
            except (NoWay, OutOfReach) as no:     # somebody in the way is told before a place out of reach, and of those the nearest
                if why is None or isinstance(why, OutOfReach) and (isinstance(no, NoWay) or no.short < why.short):
                    why = no
                continue
            found = True
            yield Down(aim, way, out, widths)
        if found:
            return
    raise why or OutOfReach(f"held like this, {held.name} can't be set down there by the {arm.name} hand")


def _told(aim: Grip, way: Way, out: Way, arm: ArmConfig) -> tuple[Grip, Way, Way]:
    """These two ways for an arm that is told to end at this claw, a few mm beside the one they were looked up for. It goes there on its way over,
    and comes straight down. Raises OutOfReach."""
    there = reached(aim, arm)
    beside_it = None if there is None else there - way.q[-1]
    if beside_it is not None and np.abs(beside_it).max() < 1e-9:
        return aim, way, out
    if beside_it is not None:
        left = np.linalg.norm(way.hand - way.hand[-1], axis=1)
        share = np.clip((left[0] - left) / max(left[0] - FALLS, 1.0), 0.0, 1.0)[:, None]
        told, off = way.q + share ** 2 * (3 - 2 * share) * beside_it, out.q + beside_it
        if inside(told[1:], arm.low, arm.high, 0.0).all() and inside(off, arm.low, arm.high, 0.0).all():
            return aim, replace(way, q=told, hand=fk(told).P), replace(out, q=off, hand=fk(off).P)
    raise OutOfReach(f"the {arm.name} hand doesn't get as far beside that as its landings ask for")


def way_out(held: Held, aim: Grip, arm: ArmConfig, room: Room) -> tuple[Way, np.ndarray]:
    """How the fingers get out from round the block there: with the jaws opening wide, or as little as does it. One that comes down
    crooked they first press on the desk, until it stands level between them: let go of any sooner, it rocks against the finger and is
    pushed away. Raises NoWay, OutOfReach."""
    rocks = held.rocks(aim)
    pressed = replace(aim, P=aim.P - (rocks + SETTLES) * arm.base.axes[1]) if rocks > ROCKS_ALONE else aim
    for snug in (False, True):
        way, widths = let_go(held, pressed, arm, snug=snug)
        air = room.gaps(way.q[-1], widths[-1])[0]
        if (air >= 0.0).all():
            return way, widths
    who = [name for name, mm in zip([*room.names, "the desk"], air) if mm < 0]
    raise NoWay(f"the {arm.name} hand has no room to open there: {', '.join(who)} in the way", frozenset(who))


def let_go(held: Held, where: Place | Grip, arm: ArmConfig, *, snug: bool = False) -> tuple[Way, np.ndarray]:
    """The last half second of a set-down: (the finger's way back, how far the jaws are open on each row). The thumb is 4 mm
    open before the finger moves at all, or the finger drags the block along. One row every motion.DT; `where` may also be the claw
    that has the block there. Raises OutOfReach."""
    g = where if isinstance(where, Grip) else held.claw_for(where)[0]
    at, _ = g.joints(arm)
    share = np.linspace(0, 1, 9)
    P = g.P + (share * BACK_OFF)[:, None] * np.array([cos(g.yaw), 0.0, sin(g.yaw)])
    best: np.ndarray | None = None
    for tilt in TILTS if abs(g.lean) < ALOFT else TILTS[:1]:
        q, short = ik(P, g.lean + tilt * share, yaw=g.yaw, near=at[4]) if abs(g.lean) < ALOFT else ik(P, np.full(9, g.lean), roll=at[4])
        q[0] = at
        fits = short.max() == 0 and inside(q, arm.low, arm.high, 0.0).all()
        if fits and (best is None or np.abs(q - at).max() < np.abs(best - at).max()):
            best = q
    if best is None:
        raise out_of_reach(replace(g, P=P[-1]), arm, "let go")
    moving = pace(best, arm.speed, arm.push, soft=0.06)
    wide = g.width + opening(snug)
    q = np.vstack([np.repeat(at[None], HOLDS_STILL, 0), moving])
    widths = np.r_[np.full(HOLDS_STILL, g.width), np.full(len(moving), wide)]
    return Way(q, fk(q).P, (HOLDS_STILL, 1), 0.0, len(q) * DT), widths
