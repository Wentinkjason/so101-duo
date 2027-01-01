"""All the ways to hold one block where it lies, or to push it from there, and whom each of them would meet.

A plan asks thousands of times "can this hand take that block there?", and while it is thinking nearly everything stays where it
is. What makes the answers quick: who is in whose way is asked pair by pair, "this claw round this block, and that thing over
there". The answer depends on where those two are and on nothing else. So it is worked out once and holds for every desk that has
them there, and when a block moves, only the pairs it is in are new.

A set of ways to hold a block is one whole number, bit i for WAYS[i]. Two sets are cut with one `&`.
"""
from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np
from numba import njit

from duo import kinematics as kin
from duo.config import ArmConfig, Config
from duo.grip import BITE, CROOKED, LEVEL, Hold, aims_off, by_its_ends, fingers, grip, turned_flat
from duo.kinematics import Base
from duo.plan.room import ITSELF, Room, from_the_edge
from duo.world import RESTS, Kind, Place, Solid, Thing, apart, corners, height, level_at, outline, overlap, slices, solid, stands_on

# ------------------------------------------------------------------ the ways to hold a block
ALONG = (0.0, 16.0, -16.0, 23.5, -23.5)
"""mm off a block's middle that it may be held at. 23.5 is 14 mm from the end of a log: how it is taken over in the air"""
TO_THE_END = 12.0
"""mm of block there has to be between the middle of the claw and the block's end"""
LEANS = (0.0, 0.1, 0.2, 0.3)
"""rad the claw may lean outward: for what lies far out or stands high up"""
WAYS = (*(Hold(along, side, lean) for along in ALONG for side in (1, -1) for lean in LEANS), *(Hold(side=side, lean=lean, ends=True) for side in (1, -1) for lean in LEANS))
"""every way to hold a block: by its sides, and by its ends"""
N = len(WAYS)
UPRIGHT = sum(1 << i for i, way in enumerate(WAYS) if way.lean == 0.0)
"""the ways in which the claw doesn't lean"""

ROOMS = ((7.0, 16.0), (3.5, 9.0), (3.5, 5.5), (2.0, 5.5))
"""how an open claw comes down round a block, and how it stands when it has let go: (the finger this far off the block's side, the
jaws this much wider than the block), mm. First with room to spare; then when a block is let go of and the jaws open as they usually do; then as
little as they can (`grip.opening`); then as tight as it goes when one is taken"""
EASY, WIDELY, LEAVING, TAKING = range(4)
LETS_GO = (WIDELY, LEAVING)
NOTHING = (0,) * len(ROOMS)
TILT = 0.035
"""rad the claw may tilt outward while its finger moves off the block"""
PAD, PAD_FIXED = 1.0, 4.0
"""mm of air to other blocks, and to what never moves"""
EDGE = "the edge of the desk"
"""the name of what is in the way where a block would stand over it"""
LIFT = 25.0
"""mm straight up from where it takes a block that the hand has to be able to go"""
CLOSE_BY = 130.0
"""mm from its pan axle: a block nearer than this may be where the hand runs into its own foot or shoulder"""
CLAW = 105.0
"""no part of an open claw is farther than this from its tool point, mm"""
TIGHT, OFF_MIDDLE, LEANING, BY_THE_ENDS = (0.0, 0.4, 0.8, 1.5), 0.02, 1.0, 4.0
"""what a hold costs, as seconds: at each end of the way for which of ROOMS it has, for every mm off the middle, for every rad of lean; and that it
is by the ends, where the thumb has little to hold: only when no finger fits beside it"""

_ALONG, _SIDE, _LEAN, _ENDS = (np.array([getattr(way, name) for way in WAYS], float) for name in ("along", "side", "lean", "ends"))
_TURNED = [WAYS.index(replace(way, along=-way.along, side=-way.side)) for way in WAYS]
"""the same claw on the same block, when the block is turned end for end"""
TAKEN = np.tile(np.arange(N), 2)
LEFT = np.concatenate([np.arange(N), _TURNED])
"""Bit k of a set of 2 N bits is one claw that takes a block with WAYS[TAKEN[k]] and leaves it with WAYS[LEFT[k]]: for the first N with
the block as it is, for the others with the block turned end for end on the way"""
PRICE = (OFF_MIDDLE * np.abs(_ALONG[TAKEN]) + LEANING * _LEAN[TAKEN] + BY_THE_ENDS * _ENDS[TAKEN]).tolist()


def members(ways: int) -> Iterator[int]:
    """The numbers of the ways in this set."""
    while ways:
        low = ways & -ways
        yield low.bit_length() - 1
        ways ^= low


def those(yes: np.ndarray, which: np.ndarray | None = None) -> int:
    """(n,) yes or no -> the set of those with a yes; `which` = the number of each, when they aren't simply 0, 1, 2 ..."""
    return sum(1 << i for i in (np.flatnonzero(yes) if which is None else which[yes]).tolist())


def as_taken(ways: int) -> int:
    """Ways to take a block -> the set of 2 N claws they belong to."""
    return ways | ways << N


@lru_cache(maxsize=4096)
def as_left(ways: int) -> int:
    """Ways to leave a block -> the set of 2 N claws they belong to."""
    return ways | sum(1 << N + _TURNED[i] for i in members(ways))


# ------------------------------------------------------------------ ways to push one
FARTHEST = 60.0
"""mm: nothing is pushed or drawn farther than this in one go"""
STEEP = 0.45
"""rad: a block that slopes more than this along its length is not taken"""
ROLLED = {"flat": 0.42, "edge": 0.70, "end": 0.15}
"""rad: a block that leans over sideways is put straight by the jaws as they close, up to here. Farther over it would be turned the other way
or slip out"""
STEPS = np.array([-6.0, 0.0, 7.0, 14.0, 22.0, 30.0, 37.0, 45.0, 52.0, FARTHEST])
"""mm a block has gone each time it is looked at whether all is well. The first one is the finger coming down 6 mm behind it"""
TIPS = (4.5, 14.0)
"""mm over the block's underside that the tips go. The higher one passes over a low thing that never moves, and still has a log on edge"""
WIDE_OPEN, SHUT = 100.0, 0.0
"""mm between the pads: for a hook, the thumb up out of the way; for a shove, the claw closed"""
BROAD, NARROW, MIDDLE = 7.0, 18.0, -6.0
"""the closed claw, seen from above: how far it reaches from its middle toward what it pushes, with its broad side there or with its narrow
one; and where its middle is, mm from the tool point along the line the jaws close on"""
UPRIGHT_TO = 262.0
"""mm from its pan axle that an arm can work with the claw upright, and come down there"""


# ------------------------------------------------------------------ one block in one place
class Spot:
    """One block in one place, or one thing that never moves."""

    def __init__(self, number: int, shape: Solid, thing: Thing | None = None, kind: Kind | None = None) -> None:
        self.number, self.shape, self.thing, self.kind = number, shape, thing, kind
        pad = PAD if thing else PAD_FIXED
        self.bare = (shape.x, shape.z, math.cos(shape.yaw), math.sin(shape.yaw), shape.long / 2, shape.wide / 2, shape.foot + shape.high,
                     float(shape.round))
        self.rows = [(s.x, s.z, math.cos(s.yaw), math.sin(s.yaw), s.long / 2 + pad, s.wide / 2 + pad, s.foot + s.high + pad, float(s.round))
                     for s in (slices(kind, thing) if thing else [shape])]
        """with the air round it that a claw has to leave; one row for every slice of a block with one end up"""
        self.top = shape.foot + shape.high + pad
        self.size = math.hypot(shape.long, shape.wide) / 2 + pad
        self.claws: dict[str, Claws] = {}
        self.pushes: dict[tuple, Pushes] = {}
        self.from_edge: float | None = None
        """see Memory.from_edge"""
        self._stands_on: dict[int, bool] = {}
        self._is_over: dict[int, bool] = {}

    def near(self, other: Spot, reach: float) -> bool:
        """Is any of the other one within `reach` mm of the middle of this one?"""
        return (self.shape.x - other.shape.x) ** 2 + (self.shape.z - other.shape.z) ** 2 < (reach + other.size) ** 2

    def stands_on(self, other: Spot) -> bool:
        """Does this other one carry it, be it only at one end?"""
        if other.number not in self._stands_on:
            self._stands_on[other.number] = stands_on(self.thing, self.shape, other.thing, other.shape)
        return self._stands_on[other.number]

    def is_over(self, other: Spot) -> bool:
        """Does it stand on the other one, or is it over some of it like a bridge? Either way that one can't be lifted."""
        if other.number not in self._is_over:
            above = self.shape.foot > other.shape.foot + other.shape.high - RESTS and overlap(self.shape, other.shape, 1.0)
            self._is_over[other.number] = above or self.stands_on(other)
        return self._is_over[other.number]


class Claws:
    """One hand, all of WAYS, round one block in one place.

        reached   the ways the arm gets to, its own ranges kept, and the hand off its own foot and shoulder
        open      the ways that run neither into the desk nor into what never moves, for each of ROOMS. A way to leave a block is one to have
                  taken it: where the jaws have turned it flat against their pads since (`grip.turned_flat`), the claw that leaves it there is the
                  one that stands upright
        still     for what never moves the ways it bars, by name, for each of ROOMS
        turn      for every way how far the jaws are turned against the arm, rad
        level     the ways in which both pads stand upright beside the block. One that leans the way its jaws close has them slanted, and a
                  block that is taken over from it in the air is turned by that
        met       for every other block asked about so far the ways it bars, for each of ROOMS, by its number
    """

    def __init__(self, thing: Thing, kind: Kind, arm: ArmConfig, still: Sequence[tuple[str, Spot]]) -> None:
        self.reached, self.open, self.turn, self.level = 0, NOTHING, np.zeros(N), 0
        self.still: dict[str, tuple[int, ...]] = {}
        self.met: dict[int, tuple[int, ...]] = {}
        base, (long, across) = arm.base, outline(kind, thing.up)
        ways = np.flatnonzero((np.abs(_ALONG) <= max(0.0, long / 2 - TO_THE_END)) & (by_its_ends(kind, thing) | (_ENDS == 0)))
        if thing.tilt * abs(math.cos(thing.tilt_to - thing.yaw)) > STEEP or thing.tilt * abs(math.sin(thing.tilt_to - thing.yaw)) > ROLLED[thing.up]:
            return
        along, lean, yaw = _ALONG[ways], _LEAN[ways], thing.yaw + (_SIDE[ways] + _ENDS[ways]) * math.pi / 2 - base.turn
        ends = _ENDS[ways] > 0
        wide = np.where(ends, long, across)                                # what is between the fingers
        middle = np.empty((len(ways), 3))
        middle[:, 0], middle[:, 2] = thing.x + along * math.cos(thing.yaw), thing.z + along * math.sin(thing.yaw)
        foot = {a: level_at(kind, thing, a).foot for a in ALONG}
        middle[:, 1] = [foot[a] + height(kind, thing.up) / 2 for a in along.tolist()]
        middle = P = base.to_arm(middle)
        far = kin.reach(middle[0, 0], middle[0, 2])
        if not 60.0 < far < 340.0:
            return
        room = _itself(base) if far < CLOSE_BY else None
        tool, bites = (np.stack(both) for both in zip(*(_tool(kind, thing.up, thing.foot < 5.0, e) for e in (False, *([True] if ends.any() else [])))))
        for _ in range(2):                                                 # where the claw stands and how the arm is turned depend on each other
            q = kin.ik(P, lean, yaw=yaw)[0]
            R, turn = kin.fk(q).R, yaw - q[:, 0]
            which = ends.astype(int), ways % len(LEANS), np.rint(turn / _TURN).astype(int) % _TURNS
            P = middle + np.einsum("nij,nj->ni", R, tool[which])
        n = len(ways)
        # Here as it is, and then up; on the way up it may lean out as `routes.climb` does.
        q, short = kin.ik(np.concatenate([P, *[P + (0.0, LIFT, 0.0)] * len(LEANS)]), np.concatenate([lean, *(lean + more for more in LEANS)]),
                          yaw=np.tile(yaw, 1 + len(LEANS)))
        ok = ((short == 0.0) & kin.inside(q, arm.low, arm.high)).reshape(-1, n)
        q = np.concatenate([q[:n], q[n:].reshape(-1, n, 5)[ok[1:].argmax(0), np.arange(n)]])
        ok = ok[0] & ok[1:].any(0) & bites[which]
        if room is not None:
            ok &= room.off_itself(q, np.tile(wide, 2)).reshape(2, n).all(0) & _off_the_shoulder(q[n:, 0] + base.turn, solid(kind, level_at(kind, thing, 0.0)), base)
        self.turn[ways], self._ways = turn, ways[ok]
        slant = np.abs(lean * np.sin(turn))
        self.level = those(slant < CROOKED, ways)
        self._flat = those((slant >= CROOKED) & ~ends, ways) if turned_flat(kind, thing.up, CROOKED) else 0
        self.reached = those(ok, ways)
        if not self.reached:
            return
        aims = [P[ok] + aims_off(yaw[ok], thing, arm) if n in LETS_GO else P[ok] for n in range(len(ROOMS))]
        beside = [self._gets_beside(at, R[ok], lean[ok], yaw[ok], off, wide[ok] + wider, arm, room) for at, (off, wider) in zip(aims, ROOMS, strict=True)]
        self._R = np.ascontiguousarray(base.axes @ R[ok])
        P, to_finger = base.to_desk(P[ok]), self._R[:, :, 0] * (1.0, 0.0, 1.0)
        alike = [(np.flatnonzero(wide[ok] == width), width) for width in sorted({*wide[ok].tolist()})]
        self._stands = [[(which, np.ascontiguousarray((P + off * to_finger)[which]), _from_the_tips_up(width + wider)) for which, width in alike] for off, wider in ROOMS]
        tips = np.empty((len(ROOMS), len(P)))
        for its, stands in zip(tips, self._stands):
            for which, stand, claw in stands:
                its[which] = _lowest(stand, self._R[which], claw)
        self._tips = float(np.min(tips))
        here = Spot(0, solid(kind, thing), thing, kind)
        near = [(name, o) for name, o in still if here.near(o, CLAW)]
        self.meet([o for _, o in near])
        found = [those((tip > 1.0) & gets_there, self._ways) for tip, gets_there in zip(tips, beside, strict=True)]
        for n in LETS_GO:
            found[n] = self._as_it_leaves(found[n])
        for name, o in near:
            found = [ways & ~barred for ways, barred in zip(found, self.met[o.number])]
            self.still[name] = tuple(a | b for a, b in zip(self.met[o.number], self.still.get(name, NOTHING)))
        self.open = tuple(found)

    def _as_it_leaves(self, ways: int) -> int:
        """The same said of the claws that leave a block -> said of those that have taken it: see `open`."""
        upright = ways & UPRIGHT                  # the leans of one hold are neighbours in WAYS, no lean first
        return ways & ~self._flat | sum(upright << n for n in range(len(LEANS))) & self._flat

    @staticmethod
    def _gets_beside(P: np.ndarray, R: np.ndarray, lean: np.ndarray, yaw: np.ndarray, off: float, wide: np.ndarray, arm: ArmConfig,
                     room: Room | None) -> np.ndarray:
        """(n,) does the arm also get to where its finger is this far beside the block? It comes from there and goes back there. It may tilt by
        up to 2 degrees on the way: far out, straight back asks a joint for a lot. room = when its own foot and shoulder are near: the jaws
        are `wide` (n,) mm open then, and have to keep clear of them."""
        spot, yes = P + off * R[:, :, 0] * (1.0, 0.0, 1.0), np.zeros(len(P), bool)
        for tilt in (0.0, TILT):
            q, short = kin.ik(spot, lean + tilt, yaw=yaw)
            yes |= (short == 0.0) & kin.inside(q, arm.low, arm.high) & (room is None or room.off_itself(q, wide))
        return yes

    def meet(self, others: Sequence[Spot]) -> None:
        """Find out which ways these bar, and keep it in `met`."""
        new = []
        for o in others:
            if o.number not in self.met:
                if o.top <= self._tips:                                    # what the block stands on lies under the tips
                    self.met[o.number] = NOTHING
                else:
                    new.append(o)
        if not new:
            return
        rows = np.array([row for o in new for row in o.rows])
        hit = np.zeros((len(ROOMS), len(self._ways), len(rows)), bool)
        look = np.ones(len(self._ways), bool)
        for room, stands in enumerate(self._stands):                       # a way that has room to spare is clear the tighter ways too
            for which, stand, claw in stands:
                its = look[which]
                if its.any():
                    hit[room, which[its]] = _barred(stand[its], self._R[which[its]], claw, rows)
            look = hit[room].any(1)
        j = 0
        for o in new:
            met = [those(h[:, j:j + len(o.rows)].any(1), self._ways) for h in hit]
            for n in LETS_GO:
                met[n] = self._as_it_leaves(met[n])
            self.met[o.number] = tuple(met)
            j += len(o.rows)


class Pushes:
    """One hand, one block, several ways to push it, or to draw it with one finger behind it (a hook).

        ways     for each of them (hook or shove, heading)
        reach    (n,) mm it can go that way: as far as the arm comes, and what never moves lets it
        met      for everybody asked about so far how far he lets it go: number -> (n,) mm
    """

    def __init__(self, spot: Spot, arm: ArmConfig, ways: Sequence[tuple[str, float]], still: Sequence[tuple[str, Spot]]) -> None:
        t, base, (long, wide), rows = spot.thing, arm.base, outline(spot.kind, spot.thing.up), []
        for what, way in ways:
            c, s = abs(math.cos(way - t.yaw)), abs(math.sin(way - t.yaw))
            edge = min(long / 2 / max(c, 1e-6), wide / 2 / max(s, 1e-6))            # from its middle back to where it is pushed
            if what == "hook":
                rows += [(what, way, way + math.pi, edge, 0.0, t.foot + tip) for tip in TIPS if tip < spot.shape.high - 8.0]
            else:
                rows.append((what, way, way + math.pi / 2, edge + BROAD, -MIDDLE, t.foot + TIPS[0]))
                rows.append((what, way, way + math.pi, edge + NARROW - MIDDLE, 0.0, t.foot + TIPS[0]))
        self.met: dict[int, np.ndarray] = {}
        self.ways, self.spot, n = [(what, way) for what, way, *_ in rows], spot, len(STEPS)
        way, jaws, back, aside, tip = np.repeat(np.array([r[1:] for r in rows], float), n, axis=0).T
        go = np.tile(STEPS, len(rows)) - back
        P = base.to_arm(np.stack([t.x + go * np.cos(way) + aside * np.cos(jaws), tip, t.z + go * np.sin(way) + aside * np.sin(jaws)], 1))
        away = kin.reach(P[:, 0], P[:, 2])
        far = away.reshape(-1, n).max(1)
        lean = np.repeat(np.clip((far - UPRIGHT_TO) / 190.0, 0.0, LEANS[-1]), n)    # as upright as will do all along the way
        hooks = np.repeat([what == "hook" for what, _ in self.ways], n)
        self._sorts = [(which, _from_the_tips_up(wide)) for which, wide in ((hooks, WIDE_OPEN), (~hooks, SHUT)) if which.any()]
        for _ in range(2):
            R = kin.fk(kin.ik(P, lean, yaw=jaws - base.turn)[0]).R
            for which, claw in self._sorts:
                P[which, 1] += tip[which] - base.y - _lowest(P[which], R[which], claw)
        q, short = kin.ik(P, lean, yaw=jaws - base.turn)
        gets_there = (short == 0.0) & kin.inside(q, arm.low, arm.high)
        if away.min() < CLOSE_BY:
            gets_there &= _itself(base).off_itself(q, np.where(hooks, WIDE_OPEN, SHUT))
        self._P, self._R = np.ascontiguousarray(base.to_desk(P)), np.ascontiguousarray(base.axes @ R)
        x, z = t.x + STEPS * np.cos(way).reshape(-1, n), t.z + STEPS * np.sin(way).reshape(-1, n)
        self._outlines = np.stack([x, z, np.full_like(x, t.yaw)], -1).reshape(-1, 3)
        near = [o for _, o in still if spot.near(o, spot.size + FARTHEST + CLAW)]
        self.meet(near)
        self.reach = np.min([self._mm(gets_there), *(self.met[o.number] for o in near)], axis=0)

    def meet(self, others: Sequence[Spot]) -> None:
        """Find out how far these let it go, and keep it in `met`. The claw must not run into anybody; the block's outline may slide along
        a neighbour it touches and never goes into one."""
        new = [o for o in others if o.number not in self.met]
        if not new:
            return
        rows = np.array([row for o in new for row in o.rows])
        hit, j = np.zeros((len(self._P), len(rows)), bool), 0
        for which, claw in self._sorts:
            hit[which] = _barred(self._P[which], self._R[which], claw, rows)
        good = np.ones((len(self._P), len(new)), bool)
        for i, o in enumerate(new):
            good[:, i], j = ~hit[:, j:j + len(o.rows)].any(1), j + len(o.rows)
        me = self.spot.shape
        room = np.array([min(apart(me, o.shape), 0.0) for o in new]) - 0.5          # a neighbour that touches may stay that near
        good &= clear_of(self._outlines, me.long / 2 + room, me.wide / 2 + room, np.array([o.bare for o in new])) | np.array([o.top <= me.foot + PAD + 0.5 for o in new])
        for j, o in enumerate(new):
            self.met[o.number] = self._mm(good[:, j])

    def _mm(self, good: np.ndarray) -> np.ndarray:
        """Good or not at every step of every way -> how far the block gets each way, mm; 0 when the claw can't even come down behind it."""
        bad = ~good.reshape(len(self.ways), -1)
        steps = np.where(bad.any(1), bad.argmax(1), bad.shape[1])
        return np.maximum(0.0, STEPS[np.maximum(steps, 1) - 1])


# ------------------------------------------------------------------ what has been worked out
class Memory:
    """What is known about blocks in places. Nothing in here depends on a whole desk, so one of these serves every desk that is thought of
    while the things that never move stay the same."""

    def __init__(self, config: Config, fixed: Sequence[Solid] = ()) -> None:
        self.config = config
        self.kinds = tuple(config.kinds.values())
        self._kind = {k.name: k for k in self.kinds}
        self._spots: dict[tuple, Spot] = {}
        self._same: dict[tuple, int] = {}
        self._parking: dict[tuple, np.ndarray] = {}
        fixed = list(dict.fromkeys((*fixed, *config.desk.fixed)))
        self.still = [(s.name, Spot(-1 - i, s)) for i, s in enumerate(fixed)]
        """what never moves"""
        arms = {name: Spot(-1 - len(fixed) - i, folded(arm)) for i, (name, arm) in enumerate(config.arms.items())}
        self.round = {hand: self.still + [(s.shape.name, s) for name, s in arms.items() if name != hand] for hand in arms}
        """the same for each hand, with the other arm in it, out of the way at home"""
        self.hands = tuple(arms)

    def spot(self, thing: Thing) -> Spot:
        """This block in this place, whatever its name."""
        key = (thing.kind, thing.up, round(thing.x, 1), round(thing.z, 1), round(thing.yaw, 3), round(thing.foot, 1),
               round(thing.tilt, 2), round(thing.tilt_to, 1))
        if key not in self._spots:
            kind = self._kind[thing.kind]
            self._spots[key] = Spot(len(self._spots), solid(kind, thing), thing, kind)
        return self._spots[key]

    def claws(self, spot: Spot, hand: str) -> Claws:
        if hand not in spot.claws:
            spot.claws[hand] = Claws(spot.thing, spot.kind, self.config.arm(hand), self.round[hand])
        return spot.claws[hand]

    def pushes(self, spot: Spot, hand: str, ways: Sequence[tuple[str, float]]) -> Pushes:
        key = hand, *((what, round(way, 2)) for what, way in ways)
        if key not in spot.pushes:
            spot.pushes[key] = Pushes(spot, self.config.arm(hand), ways, self.round[hand])
        return spot.pushes[key]

    def reachable(self, spot: Spot, *, leaving: bool) -> frozenset[str]:
        """The hands that get to a block that is here (leaving=True: that could set one down here) if no other block were in the way. One
        that lies too close to something that never moves counts as reached: it can still be drawn out of there."""
        return frozenset(hand for hand in self.hands if (self.claws(spot, hand).open[LEAVING] if leaving else self.claws(spot, hand).reached))

    def graspable(self, spot: Spot) -> bool:
        """Could a hand simply pick up a block that is here, if no other block were in the way? Not when it lies close beside something that
        never moves: then it has to be drawn out of there first, if that is possible at all."""
        return any(self.claws(spot, hand).open[TAKING] for hand in self.hands)

    def from_edge(self, spot: Spot) -> float:
        """mm from the outline of a block that is here to the edge of the desk; below 0 = some of it is over the edge."""
        if spot.from_edge is None:
            spot.from_edge = float(from_the_edge(corners(spot.kind, spot.thing), self.config.desk.outline).min())
        return spot.from_edge

    def stands_there(self, spot: Spot) -> str:
        """The name of something that never moves and stands where this block would be, or EDGE; "" = nothing does."""
        if self.from_edge(spot) < 0.0:
            return EDGE
        return next((name for name, o in self.still if spot.near(o, spot.size) and o.shape.foot + o.shape.high > spot.shape.foot + 2.0
                     and overlap(o.shape, spot.shape, 0.5)), "")

    def same_hold(self, here: Spot, there: Spot, hand: str) -> int:
        """The claws (a set of 2 N) that take a block here and leave it there, as far as what never moves lets them, so that it comes down
        level. A claw that leans, leans the way the arm points: turned against the block on the way, it would leave it crooked by as much."""
        key = here.number, there.number, hand
        if key not in self._same:
            a, b = self.claws(here, hand), self.claws(there, hand)
            both = as_taken(a.open[TAKING]) & as_left(b.open[LEAVING])
            if both:
                d, lean = a.turn[TAKEN] - b.turn[LEFT], _LEAN[TAKEN]
                both &= those((lean == 0.0) | (np.cos(d) > 0.0) & (lean * np.abs(np.sin(d)) < CROOKED))
            self._same[key] = both
        return self._same[key]

    def parking(self, kind: str, up: str, hand: str, room: float) -> np.ndarray:
        """(n, 3) x, z, yaw: everywhere on the desk, 13 mm apart, left to right and away from the arms, where this hand could lay such a block
        down and fetch it again, `room` mm clear of everything that never moves."""
        key = kind, up, hand, room
        if key not in self._parking:
            (near, far), edge, base = self.config.desk.reach, np.array(self.config.desk.outline), self.config.arm(hand).base
            low, high = edge.min(0) + 45.0, edge.max(0) - 45.0
            x, z, yaw = (g.ravel() for g in np.meshgrid(np.arange(low[0], high[0], 13.0), np.arange(low[1], high[1], 13.0), (0.0, math.pi / 2), indexing="ij"))
            P = base.to_arm(np.stack([x, np.zeros(len(x)), z], 1))
            away = kin.reach(P[:, 0], P[:, 2])
            long, wide = outline(self._kind[kind], up)
            inward = from_the_edge(np.stack([x, z], 1), self.config.desk.outline) > max(44.9, math.hypot(long, wide) / 2)
            spots = np.stack([x, z, yaw], 1)[(away > near) & (away < far) & inward]
            rows = np.array([row for s in {s.number: s for of in self.round.values() for _, s in of}.values() for row in s.rows])
            self._parking[key] = spots[clear_of(spots, long / 2 + room, wide / 2 + room, rows).all(1)]
        return self._parking[key]


@lru_cache(maxsize=8)
def _itself(base: Base) -> Room:
    """An empty desk: nothing in the hand's way but its own arm."""
    return Room([], base)


def _off_the_shoulder(pan: np.ndarray, block: Solid, base: Base) -> np.ndarray:
    """(n,) yes or no: does a block that is lifted straight up from here pass the shoulder of an arm that is turned like this (n,)?"""
    (x, _, z), yes = base.to_desk((0.0, 0.0, kin.AXLE)), np.ones(len(pan), bool)
    for _, box in ITSELF[1:]:
        if block.foot + block.high + LIFT > box.foot:
            at = np.stack([x + box.x * np.cos(pan) - box.z * np.sin(pan), z + box.x * np.sin(pan) + box.z * np.cos(pan), pan], 1)
            yes &= clear_of(at, box.long / 2 + PAD, box.wide / 2 + PAD, np.array([Spot(0, block).bare]))[:, 0]
    return yes


def folded(arm: ArmConfig, thick: float = 36.0) -> Solid:
    """An arm that is folded up at home, as one box for the other one to go round."""
    joints = np.vstack([arm.base.to_desk(kin.links(arm.home)[0]), arm.base.to_desk((0.0, 0.0, kin.AXLE))])
    low, high = joints.min(0) - thick, joints.max(0) + thick
    (x, _, z), (long, _, wide) = (low + high) / 2, high - low
    return Solid(f"the {arm.name} arm", float(x), float(z), 0.0, float(long), float(wide), 0.0, float(high[1]))


# ------------------------------------------------------------------ shapes against shapes
X, Z, COS, SIN, LONG, WIDE, TOP, ROUND = range(8)
"""the columns of Spot.rows: half its length and width, and where its top is"""

_TURNS = 24
_TURN = 2 * math.pi / _TURNS


@lru_cache(maxsize=256)
def _tool(kind: Kind, up: str, on_desk: bool, ends: bool) -> tuple[np.ndarray, np.ndarray]:
    """(leans, _TURNS, 3) mm: where the tool point is, seen from the middle of such a block, in the claw's own axes; and (leans, _TURNS) yes or
    no: do both fingers have enough of it? That depends on the lean and on how the jaws are turned against the arm, and not on where the
    block is. So `grip` is asked once for every 15 degrees of that, and from then on the answer is only moved."""
    table, bites, high = np.empty((len(LEANS), _TURNS, 3)), np.empty((len(LEANS), _TURNS), bool), height(kind, up)
    claw = fingers(outline(kind, up)[0 if ends else 1])
    for i, lean in enumerate(LEANS):
        for k in range(_TURNS):
            there = Place(0.0, -170.0, k * _TURN - math.pi / 2 * (1 + ends), 0.0 if on_desk else 25.0, up, kind.name)
            g = grip(there, kind, Hold(lean=lean, ends=ends), Base())
            table[i, k] = g.R.T @ (g.P - (there.x, there.foot + high / 2, there.z))
            tips = g.P[1] - there.foot + claw @ g.R[1]
            finger, thumb = tips[claw[:, 0] >= 0.0].min(), tips[claw[:, 0] < 0.0].min()
            bites[i, k] = max(finger, thumb) < high - BITE and (not ends or thumb < finger + LEVEL)
    return table, bites


@lru_cache(maxsize=256)
def _from_the_tips_up(open_mm: float) -> np.ndarray:
    """The shape of an open claw, its tips first: what is high up only has to be looked at when something high stands there."""
    claw = fingers(open_mm)
    return np.ascontiguousarray(claw[np.argsort(-claw[:, 2])])


def clear_of(boxes: np.ndarray, long: np.ndarray | float, wide: np.ndarray | float, rows: np.ndarray) -> np.ndarray:
    """Boxes (n, 3) x, z, yaw, all of them half as long and wide as given, against shapes (m, 8) as in Spot.rows: -> (n, m) are the two
    apart, seen from above? The same test as world.apart, for many at once."""
    x, z, yaw = (boxes[:, i, None] for i in range(3))
    dx, dz, c, s = rows[:, X] - x, rows[:, Z] - z, np.cos(yaw), np.sin(yaw)
    with_, across = np.abs(c * rows[:, COS] + s * rows[:, SIN]), np.abs(c * rows[:, SIN] - s * rows[:, COS])
    out, off = np.abs(c * dx + s * dz) - long, np.abs(c * dz - s * dx) - wide
    boxes_apart = ((out > with_ * rows[:, LONG] + across * rows[:, WIDE]) | (off > across * rows[:, LONG] + with_ * rows[:, WIDE])
                   | (np.abs(rows[:, COS] * dx + rows[:, SIN] * dz) > rows[:, LONG] + with_ * long + across * wide)
                   | (np.abs(rows[:, COS] * dz - rows[:, SIN] * dx) > rows[:, WIDE] + across * long + with_ * wide))
    from_disc = np.hypot(np.maximum(out, 0.0), np.maximum(off, 0.0)) + np.minimum(np.maximum(out, off), 0.0)
    return np.where(rows[:, ROUND] > 0.0, from_disc > rows[:, LONG], boxes_apart)


@njit(cache=True, nogil=True)
def _slant(R: np.ndarray) -> float:
    """No point of this claw is higher or lower by more than this, mm, than it would be if the claw stood upright."""
    return 60.0 * (abs(R[1, 0]) + abs(R[1, 1])) + 10.0


@njit(cache=True, nogil=True)
def _lowest(P: np.ndarray, R: np.ndarray, claw: np.ndarray) -> np.ndarray:
    """(k,) how high the lowest point of each of these claws is."""
    low = np.full(len(P), 1e9)
    for i in range(len(P)):
        for p in claw:
            high = P[i, 1] + R[i, 1, 0] * p[0] + R[i, 1, 1] * p[1] + R[i, 1, 2] * p[2]
            if high >= low[i] + _slant(R[i]):
                break
            low[i] = min(low[i], high)
    return low


@njit(cache=True, nogil=True)
def _barred(P: np.ndarray, R: np.ndarray, claw: np.ndarray, solids: np.ndarray) -> np.ndarray:
    """Claws (k, 3), (k, 3, 3) that come straight down to there, against solids (m, 8): -> (k, m), does this one run into that one?

    A claw that comes straight down meets a thing exactly when a point of it ends up lower than the thing's top, inside its outline:
    one test, no path. Room.below asks the same and stops at the first one in the way; to make a plan one has to know them all."""
    hit = np.zeros((len(P), len(solids)), np.bool_)
    highest = solids[:, TOP].max()
    for i in range(len(P)):
        for k in range(len(claw)):
            a, b, c = claw[k, 0], claw[k, 1], claw[k, 2]
            high = P[i, 1] + R[i, 1, 0] * a + R[i, 1, 1] * b + R[i, 1, 2] * c
            if high >= highest:
                if high >= highest + _slant(R[i]):
                    break                         # from here on everything is higher still
                continue
            x, z = P[i, 0] + R[i, 0, 0] * a + R[i, 0, 1] * b + R[i, 0, 2] * c, P[i, 2] + R[i, 2, 0] * a + R[i, 2, 1] * b + R[i, 2, 2] * c
            for j in range(len(solids)):
                if hit[i, j] or high >= solids[j, TOP]:
                    continue
                u, v = x - solids[j, X], z - solids[j, Z]
                if solids[j, ROUND] > 0.0:
                    hit[i, j] = u * u + v * v < solids[j, LONG] ** 2
                else:
                    hit[i, j] = (abs(u * solids[j, COS] + v * solids[j, SIN]) < solids[j, LONG]
                                 and abs(v * solids[j, COS] - u * solids[j, SIN]) < solids[j, WIDE])
    return hit
