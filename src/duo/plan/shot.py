"""One hand pushes a block out of a row with another block, like a billiard cue. The other hand stands there with its jaws open, where the
block comes out, and catches it.

Why a cue: fingers only come straight down. A fingertip can't follow a block into the row, because the row above is in its way; a block
that is held flat by its outer end goes right in after it.

Three things had to be learned the hard way. The cue slides back a little before it goes up: the end of what it is to push may hang over
it. The push ends where the block's middle stands just past the last thing that carries it: there it balances by itself, and farther out it
would tip and sink away between the fingers. And what is caught goes up only when its tail is out from under whatever lay on it, or it
takes the roof along.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product
from math import ceil, cos, sin

import numpy as np

from duo.config import ArmConfig, Config
from duo.errors import NoWay, OutOfReach
from duo.grip import Grip, Held, Hold, beside, grip
from duo.kinematics import ik, inside
from duo.motion import Gate, Ride
from duo.plan import together
from duo.plan.room import Arms, Room, desk_for
from duo.plan.routes import SPARE, Way, reached, route
from duo.world import Desk, Kind, Solid, Thing, height, outline, overlap, solid

END = 11.0
"""mm from its end that a hand holds the cue, and the one that is caught"""
SHORT_OF_IT, BACK, OVER = 6.0, 14.0, 5.0
"""mm: the cue stops so far short of what it is to push; slides back so far before it goes up; and is held so much higher than it"""
PAST = 4.0
"""mm that the block's middle ends up past the middle of the last thing that carries it"""
CLEAR_OF_ROOF, RISES, UP = 4.0, 3.0, 40.0
"""mm: its tail is drawn so far out from under what lay on it; it rises so much meanwhile; and then it goes straight up"""
ROOM = 5.5
"""mm of air on either side of it, for the fingers that wait"""
LEANS, CATCHES = (0.0, 0.1, 0.17), (0.0, 0.1, 0.2, 0.3, 0.45)
"""rad: a cue that leans tips as the shoulder swings, so as little of it as will do; the other hand may"""
TIGHT = 0.5
"""mm of air the cue has to have in the row at the least, on top of the 1 mm round every block"""
APART, STEP = 12.0, 6
"""mm between the two arms, whoever is where; and rows from one pose to the next when they are held against each other"""


@dataclass(frozen=True)
class Shot:
    """All of it, worked out before anything moves. Every path is joints (n, 5), no clock in it yet."""

    pusher: str
    catcher: str
    by: float
    """mm it is pushed"""
    cue: Held
    fetch: Way
    """pusher: from where it is to the cue, its finger still beside it"""
    off: float
    """mm beside it"""
    bring: np.ndarray
    """back a little, up, and over to where the cue points at the block"""
    push: np.ndarray
    star: Held
    come: Way
    """catcher: from where it is to over the place where the block comes out"""
    down: np.ndarray
    """and down round it, the jaws open"""
    draw: np.ndarray
    """with the block, out from under what lay on it, and up"""
    away: np.ndarray
    """(4, 3) mm, desk frame: the corners of that last path, from where the jaws have closed"""
    way: np.ndarray
    """(3,) where it is pushed to, a unit vector in the desk's frame"""


def find(desk: Desk, cue: Thing, star: Thing, config: Config, q0: dict[str, np.ndarray], *, by: float | None = None) -> Shot:
    """How to push `star` out with `cue`, and who does what. by None = until it balances over the last thing that carries it. Raises NoWay,
    OutOfReach."""
    kinds = {**config.kinds, **{k.name: k for k in desk.kinds}}
    along = np.array([cos(star.yaw), sin(star.yaw)])
    way = along * np.sign((star.x - cue.x) * along[0] + (star.z - cue.z) * along[1])       # where it is pushed to, x and z
    by = balances(desk, star, kinds, way) if by is None else by
    draw = _under_the_roof(desk, star, kinds, way, by)
    others = Desk(tuple(t for t in desk.things if t.name not in (cue.name, star.name)), desk.fixed, kinds=desk.kinds)
    near = sorted(config.arms.values(), key=lambda arm: np.hypot(arm.base.x - cue.x, arm.base.z - cue.z))
    why: NoWay | OutOfReach | None = None
    for pusher, catcher in (near, near[::-1]):
        try:
            first = _pushes(desk, others, cue, star, kinds, pusher, way, by, q0[pusher.name])
            second = _catches(others, star, kinds, catcher, way, by, draw, q0[catcher.name])
            shot = Shot(pusher.name, catcher.name, by, *first, *second, np.array([way[0], 0.0, way[1]]))
            _keep_apart(shot, config)
            return shot
        except (NoWay, OutOfReach) as no:
            why = why or no
    raise why


def gates(shot: Shot, push: Sequence[Ride], catch: Sequence[Ride], arms: Arms) -> tuple[Gate, ...]:
    """What makes the catcher wait, on its rides `catch` to where the block comes out, until the pusher is out of its way on its rides
    `push`: to the cue, its jaws closed on it, and with it to the block. () = the two ways never meet, which is so for nearly every tower.
    Then it doesn't matter whether either of them is held up. Raises NoWay when it would have to wait for ever."""
    mine, its = (np.vstack([ride.q for ride in rides])[::STEP] for rides in (push, catch))
    width, its_width = shot.cue.grip.width, shot.star.grip.width + 2 * ROOM

    def near(q: np.ndarray, open_mm: float, held: Held | None) -> np.ndarray:
        if shot.pusher == "left":
            return arms.too_near(q, its, least=APART, open_left=open_mm, open_right=its_width, held_left=held)
        return arms.too_near(its, q, least=APART, open_left=its_width, open_right=open_mm, held_right=held).T

    has_it = ceil(sum(len(ride.q) for ride in push[:-1]) / STEP)
    bad = np.vstack([near(mine[:has_it], width + 2 * shot.off + 1.5, None), near(mine[has_it:], width, shot.cue)])
    bad[:, 0] = False                             # where the catcher stands now it has to be left alone anyway
    found = together.gates(bad, STEP, [(ride.name, len(ride.q)) for ride in push])
    if found is None:
        raise NoWay(f"the {shot.catcher} hand can't come to where the block comes out past the {shot.pusher} one")
    return found


def balances(desk: Desk, star: Thing, kinds: dict[str, Kind], way: np.ndarray) -> float:
    """mm it has to go so that its middle stands just past the middle of the last thing that carries it. Raises NoWay when nothing does."""
    here = solid(kinds[star.kind], star)
    under = [t for t in desk.things if t.name != star.name and abs(t.foot + height(kinds[t.kind], t.up) - star.foot) < 4.0
             and overlap(solid(kinds[t.kind], t), here, -2.0)]
    if not under:
        raise NoWay(f"{star.name} lies on nothing it could balance on")
    return max((t.x - star.x) * way[0] + (t.z - star.z) * way[1] for t in under) + PAST


def _under_the_roof(desk: Desk, star: Thing, kinds: dict[str, Kind], way: np.ndarray, by: float) -> float:
    """mm more it has to be drawn out, until its tail is clear of everything that lies on it or over its way."""
    long, wide = outline(kinds[star.kind], star.up)
    top, edge = star.foot + height(kinds[star.kind], star.up), -np.inf
    lane = Solid("its way", star.x + way[0] * by / 2, star.z + way[1] * by / 2, star.yaw, long + by, wide + 8.0, 0.0, 1.0)
    for t in desk.things:
        shape = solid(kinds[t.kind], t)
        if t.name != star.name and shape.foot + shape.high > top + 2.0 and overlap(shape, lane, 0.0):
            reach = abs(way @ (cos(t.yaw), sin(t.yaw))) * shape.long / 2 + abs(way @ (-sin(t.yaw), cos(t.yaw))) * shape.wide / 2
            edge = max(edge, (t.x - star.x) * way[0] + (t.z - star.z) * way[1] + reach)
    return max(2.0, edge + CLEAR_OF_ROOF - (by - long / 2))


# ------------------------------------------------------------------ the one with the cue
def _pushes(desk: Desk, others: Desk, cue: Thing, star: Thing, kinds: dict[str, Kind], arm: ArmConfig, way: np.ndarray, by: float,
            q0: np.ndarray) -> tuple[Held, Way, float, np.ndarray, np.ndarray]:
    """The cue, its outer end in this hand, and the paths it goes. Raises NoWay, OutOfReach."""
    kind, long = kinds[cue.kind], outline(kinds[cue.kind], cue.up)[0]
    outer = -float(np.sign(way @ (cos(cue.yaw), sin(cue.yaw)))) * (long / 2 - END)
    room, full = desk_for(arm.base, others, kinds), desk_for(arm.base, desk, kinds)
    ahead = np.array([way[0], 0.0, way[1]])
    start = np.array([star.x, star.foot + OVER, star.z]) - ahead * ((long + outline(kinds[star.kind], star.up)[0]) / 2 + SHORT_OF_IT)
    offset = start - (cue.x, cue.foot, cue.z)
    high = np.array([0.0, max(offset[1], 0.0) + BACK, 0.0])
    corners = np.array([0 * ahead, -BACK * ahead + (0, 1, 0), -BACK * ahead + high, offset, offset + ahead * (SHORT_OF_IT + by)])
    why: NoWay | OutOfReach = OutOfReach(f"the {arm.name} hand can't hold the cue by its outer end all the way")
    for lean, side, air in product(LEANS, (1, -1), (7.0, 5.0, 3.5)):
        g = grip(cue, kind, Hold(outer, side, lean, 3.0), arm.base)
        if reached(g, arm) is None or reached(beside(g, air), arm) is None:
            continue
        held = Held(g, cue, kind, arm.base)
        try:
            bring, push = straight(g, corners[:4], arm), straight(g, corners[3:], arm)
            _has_air(room, bring, g.width, held, 1.5, rows_off=6)
            _has_air(room, push, g.width, held, TIGHT)
            return held, route(q0, beside(g, air), arm, full, open_mm=g.width + 2 * air + 1.5), air, bring, push
        except (NoWay, OutOfReach) as no:
            why = no if isinstance(no, NoWay) or not isinstance(why, NoWay) else why
    raise why


# ------------------------------------------------------------------ the one that catches
def _catches(others: Desk, star: Thing, kinds: dict[str, Kind], arm: ArmConfig, way: np.ndarray, by: float, draw: float,
             q0: np.ndarray) -> tuple[Held, Way, np.ndarray, np.ndarray, np.ndarray]:
    """Open jaws where the block comes out, and the paths there and away with it. Raises NoWay, OutOfReach."""
    kind, long = kinds[star.kind], outline(kinds[star.kind], star.up)[0]
    nose = float(np.sign(way @ (cos(star.yaw), sin(star.yaw)))) * (long / 2 - END)
    there, room = replace(star, x=star.x + by * way[0], z=star.z + by * way[1]), desk_for(arm.base, others, kinds)
    ahead, up = np.array([way[0], 0.0, way[1]]), np.array([0.0, 1.0, 0.0])
    out = np.array([0 * up, RISES * up, draw * ahead + (RISES + 0.5) * up, (draw + 2.0) * ahead + UP * up])
    why: NoWay | OutOfReach = OutOfReach(f"the {arm.name} hand doesn't get to where {star.name} comes out")
    for lean, side in product(CATCHES, (1, -1)):
        g = grip(there, kind, Hold(nose, side, lean), arm.base)
        waits, wide = beside(g, ROOM), g.width + 2 * ROOM
        if reached(g, arm) is None or reached(waits, arm) is None:
            continue
        held = Held(g, there, kind, arm.base)
        try:
            down = straight(waits, np.array([UP * up, 0 * up]), arm)
            _has_air(room, down, wide, None, 0.0)
            lift = straight(g, out, arm)
            _has_air(room, lift, g.width, held, -1.6, rows_off=3)                  # until it is off what carries it
            above = replace(waits, P=arm.base.to_arm(arm.base.to_desk(waits.P) + UP * up))
            return held, route(q0, above, arm, room, open_mm=wide, fall=0), down, lift, out
        except (NoWay, OutOfReach) as no:
            why = no if isinstance(no, NoWay) or not isinstance(why, NoWay) else why
    raise why


# ------------------------------------------------------------------ what both need
def straight(g: Grip, corners: np.ndarray, arm: ArmConfig) -> np.ndarray:
    """(n, 5) the claw along straight lines from corner to corner: mm from where `g` has it, desk frame. It neither turns nor leans on the way.
    Raises OutOfReach."""
    rows = [corners[:1]]
    for a, b in zip(corners, corners[1:]):
        rows.append(a + (b - a) * np.linspace(0, 1, max(3, round(float(np.linalg.norm(b - a)) / 3.0)))[1:, None])
    P = arm.base.to_arm(arm.base.to_desk(g.P) + np.concatenate(rows))
    q, short = ik(P, g.lean, yaw=g.yaw, near=g.joints(arm)[0][4])
    if short.max() > 0 or not inside(q, arm.low, arm.high, SPARE / 2).all():
        raise OutOfReach(f"the {arm.name} hand doesn't get all the way there", float(short.max()))
    return q


def _has_air(room: Room, q: np.ndarray, open_mm: float, held: Held | None, least: float, *, rows_off: int = 0) -> None:
    """Raises NoWay with the names of what these poses come nearer to than `least`. The first `rows_off` rows, where it still lies among its
    neighbours, don't count."""
    bad = (room.gaps(q[rows_off:], open_mm, held) < least).any(0)
    if bad[:-1].any():
        who = [name for name, b in zip(room.names, bad) if b]
        raise NoWay(f"{', '.join(who)} in the way", frozenset(who))


def _keep_apart(shot: Shot, config: Config) -> None:
    """From when the cue is taken and the jaws are over the place: do the two arms keep their distance, whoever is where? Raises NoWay. About the
    ways there see `gates`."""
    push, catch = np.vstack([shot.bring, shot.push])[::3], np.vstack([shot.down, shot.draw])[::3]
    left, right = (push, catch) if shot.pusher == "left" else (catch, push)
    mm, who, *_ = Arms(config).between(left, right, open_left=35.0, open_right=35.0)
    if mm < APART:
        raise NoWay(f"{who} would come within {mm:.0f} mm of each other")
