"""What a hand can do to a block, and what the desk looks like afterwards.

    carry    take it, set it down where it belongs. Held at its middle or 16 mm toward either end
    hook     one finger behind its far end, the thumb up out of the way, drawn toward the arm along its length: for one that lies
             so tight among others that no finger fits beside it, and for one close beside something fixed
    shove    the closed claw comes down beside it and pushes it over open desk: by its end along its length, by its side, or along
             the slant of whatever it touches, so that nothing is squeezed
    park     carry it out of the way: onto open desk, or flat on top of another one
    across   from one hand to the other, in the air. This turns a block onto its other side, and nothing else does. It is no way to get
             one across as it lies: both claws would have to hold it from the same side, and two palms don't fit next to each other

Each question is asked thousands of times while a plan is made. plan.claws remembers every answer together with the two things it
depended on, a block where it lies and one neighbour, so a block that moves changes the answers for its neighbours and for nobody
else.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import numpy as np

from duo import kinematics as kin
from duo.config import Config
from duo.errors import NoWay, OutOfReach
from duo.grip import Held, Hold, beside, grip
from duo.plan import handover, routes
from duo.plan.claws import (CLAW, EASY, FARTHEST, LEAVING, LEFT, N, PRICE, TAKEN, TAKING, TIGHT, TO_THE_END, UPRIGHT, WAYS, WIDELY, Memory, Spot,
                            as_left, as_taken, clear_of, members, those)
from duo.plan.ends import comes_down, set_downs
from duo.plan.room import desk_for
from duo.world import LEANS as TIPS_OVER
from duo.world import Desk, Kind, Place, Thing, apart, leans_on, level_at, outline, overlap, put, rests, same_way_up

SECONDS = {"carry": 4.7, "park": 5.0, "across": 7.3, "hook": 5.0, "shove": 4.5}
"""what a move costs: the median of real ones. A hook and a shove fly in 3 s; but nobody knows exactly where they end, and that costs too"""
PER_MM = 0.001
"""seconds more for every mm of way"""
LETS_DOWN = 4.0
"""seconds more when something that leans on the block comes down after it: nobody knows how it will lie, and it may have to be picked up"""

MIDDLE, FARTHER, NEAR_AN_END = (sum(1 << i for i, way in enumerate(WAYS) if abs(way.along) == mm and not way.ends) for mm in (0.0, 16.0, 23.5))
"""how a block is held by the one who passes it across, and by the one who takes it over in the air and sets it down: 16 and 23.5 mm off its
middle; or, when it is shorter than SHORT, at its middle and 16 mm off. Where exactly, plan.handover works out from its length"""
SHORT = 2 * (23.5 + TO_THE_END)
"""mm"""

HOOKS = (30.0, 45.0, 60.0)
SHOVES = (30.0, 50.0)
"""mm"""
TOUCHES = 5.0
"""mm: nearer than this to each other, two blocks count as touching"""
WARY, AGAIN = 3.0, 10.0
"""seconds more for doing again what went wrong before: some other way is tried first, and the same one again when there is no other. The
second is for a pass to the same place: how two hands meet in the air is their business, so another way means another place"""
UNSURE = 10.0
"""mm that a block which is pushed has to stay from the edge of the desk: it may go a little farther than it should, or turn. One that lies
nearer already may be pushed along there"""
NEAR_IT = 10.0
"""mm: what has no way to a place has none to one this near to it"""
ROUND_IT = 3.0
"""mm of air round a parked block"""
LIFTED = 20.0
"""mm straight up: so far a hand has the block off what it lay on, and out from between its neighbours, before it looks for its way on"""
PATIENCE = 40
"""how many parking spots are looked at closely before it gives up"""


@dataclass(frozen=True)
class Move:
    """One thing one hand does (or both, for "across")."""

    kind: Literal["carry", "hook", "shove", "park", "across"]
    thing: str
    hand: str
    """"left" or "right"; for "across" the one that takes it up"""
    to: Place
    """where it will be afterwards"""
    hold: Hold | None
    """None for hook and shove"""
    seconds: float
    look: bool = False
    """nobody can say exactly where it ends up (a shove, something that was leaning): plan no further than this, look first"""
    why: str = ""
    """"its place", "frees log 4", "out of the way" """


@dataclass(frozen=True)
class Holds:
    """Every way one hand can take (or leave) one block where it is."""

    ways: tuple[Hold, ...]
    blockers: frozenset[str]
    """who is in the way of the others; empty and no ways = out of reach"""


class Moves:
    """All the questions about one desk. `after` gives the same for the next desk and brings along what still holds."""

    def __init__(self, desk: Desk, config: Config, memory: Memory | None = None, *, wary: Sequence[Move] = ()) -> None:
        """memory = that of another Moves with the same config and the same fixed things: nothing it knows is worked out again.
        wary = what went wrong before. One of them that takes `inf` seconds has no way at all, from where its block lies on this desk to there, or
        to anywhere (see `refused`); once the block lies elsewhere that says nothing any more."""
        self.config, self.memory = config, memory or Memory(config, desk.fixed)
        self._wary = {(m.thing, m.hand, _sort(m.hold)) if m.hold else (m.thing, m.hand, m.kind) for m in wary
                      if m.kind != "across" and m.seconds < math.inf}
        self._refused = [(m.thing, m.to) for m in wary if m.kind in ("across", "park")]
        self.desk = replace(desk, kinds=self.memory.kinds)
        self._here = {t.name: self.memory.spot(t) for t in desk.things}
        self._barred = []
        self._untakable: dict[tuple[int, str, str], int] = {}
        """(where it lies, hand, which block) -> the set of WAYS in which that hand doesn't get to it"""
        for m in (m for m in wary if m.seconds == math.inf and m.hold is not None and m.thing in self._here):
            here = self._here[m.thing]
            if m.kind != "across" and m.to == _place_of(desk.find(m.thing)):
                way = those(np.array([w == replace(m.hold, low=None) for w in WAYS]))
                self._untakable[here.number, m.hand, m.thing] = self._untakable.get((here.number, m.hand, m.thing), 0) | way
            else:
                self._barred.append((here.number, m))
        self._start()

    def _start(self) -> None:
        self._free_now: dict[tuple, tuple[tuple[int, ...], dict[str, tuple[int, ...]]]] = {}
        self._on_it: dict[str, frozenset[str]] = {}
        self._tipping = self._rows_that_hold_something_up() if any(t.tilt > TIPS_OVER for t in self.desk.things) else {}

    def after(self, move: Move) -> Moves:
        """The desk once this has been done. Something that leant on the block is taken to have come down where it stood, onto whatever is
        there: a guess, and the next look says how it really lies."""
        later = object.__new__(Moves)
        down = self.leaning(move.thing)
        later.config, later.memory = self.config, self.memory
        later._wary, later._refused, later._barred, later._untakable = self._wary, self._refused, self._barred, self._untakable
        later.desk = self.desk.moved(move.thing, move.to)
        if down:
            later.desk = replace(later.desk, things=tuple(self._come_down(t, later.desk) if t.name in down else t for t in later.desk.things))
        later._here = {**self._here, **{name: self.memory.spot(later.desk.find(name)) for name in (move.thing, *down)}}
        later._start()
        return later

    def _come_down(self, t: Thing, desk: Desk) -> Thing:
        level = replace(t, tilt=0.0, tilt_to=0.0, foot=0.0)
        here = self.memory.spot(level).shape
        under = [o for o in (self.memory.spot(o).shape for o in desk.things if o.name != t.name and not o.tilt) if overlap(here, o, -3.0)]
        return replace(level, foot=max((o.foot + o.high for o in under), default=0.0))

    def looks(self) -> tuple[int, ...]:
        """The same for two desks that look the same: whose name is where makes no difference."""
        return tuple(sorted(spot.number for spot in self._here.values()))

    # ---- who can take what
    def holds(self, thing: str | Thing, hand: str, *, leaving: bool = False) -> Holds:
        """How could this hand take it? leaving=True: how could it let go of it there and get its fingers out again? Nothing may
        stand or lean on it. The likeliest way first. About 1 ms when asked for the first time, a few microseconds after that."""
        t = self.desk.find(thing) if isinstance(thing, str) else thing
        spot = self.memory.spot(t)
        first = self._lies_in(spot, t.name) if leaving else self.on_it(t.name) | self.leaning(t.name)
        if first:
            return Holds((), first)
        (free, bars), room = self._free(spot, hand, t.name), LEAVING if leaving else TAKING
        bars = {**bars, **self.memory.claws(spot, hand).still}
        ways = sorted(members(free[room]), key=lambda i: PRICE[i] + _tight(free, i))
        return Holds(tuple(WAYS[i] for i in ways), frozenset(name for name, barred in bars.items() if barred[room]))

    def free_hands(self, thing: str | Thing, *, leaving: bool = False) -> frozenset[str]:
        """Which hands could take it now, letting down what leans on it (leaving=True: set it down there)?"""
        t = self.desk.find(thing) if isinstance(thing, str) else thing
        spot = self.memory.spot(t)
        if self._lies_in(spot, t.name) if leaving else self.on_it(t.name):
            return frozenset()
        return frozenset(hand for hand in self.memory.hands if self._free(spot, hand, t.name)[0][LEAVING if leaving else TAKING])

    def free(self, thing: str, hand: str, *, leaving: bool = False) -> int:
        """The set of WAYS this hand has round this block where it is now, to take it or to let go of it, whatever may stand on it."""
        return self._free(self._here[thing], hand, thing)[0][LEAVING if leaving else TAKING]

    def on_it(self, thing: str) -> frozenset[str]:
        """What stands or lies on it, also with one end only, or is over it like a bridge. Nothing is ever taken from under something."""
        if thing not in self._on_it:
            here = self._here.get(thing)
            self._on_it[thing] = frozenset(n for n, o in self._here.items() if n != thing and here.near(o, here.size) and o.is_over(here)) if here else frozenset()
        return self._on_it[thing]

    def leaning(self, thing: str) -> frozenset[str]:
        """What tips over and is held up by it, or by the row it is in. It can be let down, but that is the last thing to try."""
        return frozenset({self._tipping[thing][0]}) if thing in self._tipping else frozenset()

    def carry(self, thing: str, to: Place) -> Move | None:
        """The best hand and the best hold that work at both ends, or None. Same side up: see `across`."""
        t, here, there = self._from_to(thing, to)
        if t.sure < 0.5 or not same_way_up(t, to, here.kind) or self.on_it(thing) or self._lies_in(there, thing):
            return None
        best: tuple[float, str, int, Place] | None = None
        for hand, quarter in itertools.product(self.memory.hands, _quarters(here.kind, to.up)):
            turned_to = replace(to, yaw=to.yaw + quarter)
            there = self.memory.spot(put(t, turned_to))
            take, leave = self._free(here, hand, thing)[0], self._free(there, hand, thing)[0]
            if take[TAKING] and leave[LEAVING]:
                both = self.memory.same_hold(here, there, hand) & as_taken(take[TAKING]) & as_left(leave[LEAVING])
                barred = [m.hold for number, m in self._barred if number == here.number and m.hand == hand and m.kind != "across"
                          and math.hypot(m.to.x - to.x, m.to.z - to.z) < NEAR_IT]
                both = sum(1 << k for k in members(both) if _sort(WAYS[TAKEN[k]]) not in {_sort(h) for h in barred}) if barred else both
                if both:
                    price, k = min((PRICE[k] + _tight(take, int(TAKEN[k])) + _tight(leave, int(LEFT[k])) + self._warily(thing, hand, WAYS[TAKEN[k]]), k)
                                   for k in members(both))
                    price += self._far(hand, here, there)
                    if best is None or price < best[0]:
                        best = price, hand, k, turned_to
        if best is None:
            return None
        price, hand, k, to = best
        to = replace(to, yaw=to.yaw + math.pi) if k >= N else to               # the same place; said so that the hold stays what it was
        return Move("carry", thing, hand, to, WAYS[TAKEN[k]], SECONDS["carry"] + price + self._lets_down(thing), self._look_after(t), "its place")

    def across(self, thing: str, to: Place) -> Move | None:
        """Hand to hand, to a place where it is to lie on its other side."""
        t, here, there = self._from_to(thing, to)
        if t.sure < 0.5 or not turns_over(here.kind, t.up, to.up) or self.on_it(thing) or self._lies_in(there, thing):
            return None
        gives, takes = (FARTHER, NEAR_AN_END) if here.kind.size[0] >= SHORT else (MIDDLE, FARTHER)
        best: tuple[float, str, int] | None = None
        barred = {m.hand for number, m in self._barred if number == here.number and m.kind == "across" and math.hypot(m.to.x - to.x, m.to.z - to.z) < NEAR_IT}
        for giver, taker in itertools.permutations(self.memory.hands):
            if giver in barred:
                continue
            give = self._free(here, giver, thing)[0][TAKING] & gives & self.memory.claws(here, giver).level
            take = self._free(there, taker, thing)[0][WIDELY] & takes & self.memory.claws(there, taker).level
            if give and take:
                price, i = min((PRICE[i], i) for i in members(give))
                price += self._far(giver, here, there) + (AGAIN if self._was_refused(thing, to) else 0.0)
                if best is None or price < best[0]:
                    best = price, giver, i
        if best is None:
            return None
        price, giver, i = best
        return Move("across", thing, giver, to, WAYS[i], SECONDS["across"] + price + self._lets_down(thing), self._look_after(t), "its place")

    def _was_refused(self, thing: str, to: Place) -> bool:
        return any(name == thing and math.hypot(p.x - to.x, p.z - to.z) < 20.0 and p.up == to.up for name, p in self._refused)

    def _warily(self, thing: str, hand: str, how: Hold | str) -> float:
        if not self._wary:
            return 0.0
        return WARY if (thing, hand, how if isinstance(how, str) else _sort(how)) in self._wary else 0.0

    def _lets_down(self, thing: str) -> float:
        return LETS_DOWN if self.leaning(thing) else 0.0

    def _look_after(self, t: Thing) -> bool:
        """Is anything about this uncertain, so that one has to look before the next move?"""
        return t.tilt > TIPS_OVER or bool(self.leaning(t.name))

    # ---- getting one out from between others
    def hooks(self, thing: str) -> list[Move]:
        """Drawn 30, 45 or 60 mm toward the arm."""
        t, found = self.desk.find(thing), []
        if self._loose(t):
            for hand in self.memory.hands:
                x, z = self._axle(hand)
                toward = math.cos(t.yaw) * (x - t.x) + math.sin(t.yaw) * (z - t.z)
                if abs(toward) > 0.5 * math.hypot(x - t.x, z - t.z):           # else it lies across, and would come no nearer
                    found += self._pushed(t, hand, [("hook", t.yaw if toward > 0 else t.yaw + math.pi)], HOOKS)
        return found

    def shoves(self, thing: str) -> list[Move]:
        """Pushed 30 or 50 mm, only where the block's whole outline passes its neighbours without running into one."""
        t, found = self.desk.find(thing), []
        if self._loose(t):
            own = [("shove", t.yaw + k * math.pi / 2) for k in range(4)]
            along = [("shove", o.thing.yaw + k * math.pi) for o in self._touching(thing) if abs(math.sin(2 * (o.thing.yaw - t.yaw))) > 0.1 for k in range(2)]
            for hand, ways in itertools.product(self.memory.hands, (own, along)):
                found += self._pushed(t, hand, ways, SHOVES) if ways else []
        return found

    def _loose(self, t: Thing) -> bool:
        """May it be pushed about at all? Not when it stands upright, lies crooked, or something is on it."""
        return t.sure >= 0.5 and t.up != "end" and t.tilt <= TIPS_OVER and not self.on_it(t.name)

    def _touching(self, thing: str) -> list[Spot]:
        here = self._here[thing]
        return [o for n, o in self._here.items() if n != thing and here.near(o, here.size + TOUCHES) and apart(o.shape, here.shape) < TOUCHES]

    def _pushed(self, t: Thing, hand: str, ways: Sequence[tuple[str, float]], how_far: Sequence[float]) -> list[Move]:
        """Whatever of this is possible: for every heading the farthest and the nearest it goes. What holds up something that is tipping over
        goes the way that one tips, the outermost of the row first; any other way the tipping one comes down."""
        here, found, row = self._here[t.name], {}, self._tipping.get(t.name)
        pushes = self.memory.pushes(here, hand, ways)
        others = [o for n, o in self._here.items() if n != t.name and here.near(o, here.size + FARTHEST + CLAW)]
        pushes.meet(others)
        far = np.min([pushes.reach, *(pushes.met[o.number] for o in others)], axis=0)
        for (what, way), most in zip(pushes.ways, far.tolist()):
            price = SECONDS[what] + (0.0 if row is None or row[1] and math.cos(way - row[2]) > 0.7 else LETS_DOWN) + self._warily(t.name, hand, what)
            places = [(mm, Place(t.x + mm * math.cos(way), t.z + mm * math.sin(way), t.yaw, t.foot, t.up, t.kind)) for mm in how_far if mm <= most]
            places = [(mm, to) for mm, to in places if self._within_reach(to.x, to.z) and self._carried(t, to)]
            for mm, to in {mm: to for mm, to in (*places[-1:], *places[:1])}.items():
                found[what, round(way, 2), mm] = Move(what, t.name, hand, to, None, price + PER_MM * mm, look=True)
        return list(found.values())

    def _carried(self, t: Thing, to: Place) -> bool:
        """Pushed to there, does it still stand on what it stands on now? On the desk that means well inside its edge."""
        here, there = self._here[t.name], self.memory.spot(put(t, to))
        if self.memory.from_edge(there) < min(UNSURE, max(self.memory.from_edge(here), 0.0)):
            return False
        if t.foot < 1.0:
            return True
        return rests(there.shape, [o.shape for n, o in self._here.items() if n != t.name and here.stands_on(o)])

    # ---- out of the way
    def parks(self, thing: str, keep: Keep, n: int = 2, *, up: str | None = None, then: Place | None = None) -> list[Move]:
        """The nearest `n` spots where it is in nobody's way. up = the side it is to lie on there: another one means hand to hand. then = where
        it is to go right afterwards: only spots count from which it gets there, or it would be carried to and fro for ever."""
        t, found = self.desk.find(thing), []
        up = up or t.up
        for spot in itertools.islice((p for p in self.open_spots(thing, keep, up=up) if not self._was_refused(thing, p)), PATIENCE):
            move = self.carry(thing, spot) if up == t.up else self.across(thing, spot)
            if move is not None and (keep.later(put(t, spot)) if then is None else self._goes_on(move, then)):
                if move.kind == "carry":
                    move = replace(move, kind="park", seconds=move.seconds + SECONDS["park"] - SECONDS["carry"])
                found.append(replace(move, why="out of the way"))
                if len(found) == n:
                    break
        return found

    def _goes_on(self, move: Move, then: Place) -> bool:
        """Parked like this, does it get to that place in one carry? A square one has to whichever way the eyes will say that it is turned."""
        turned = (replace(move, to=replace(move.to, yaw=move.to.yaw + quarter)) for quarter in _quarters(self._here[move.thing].kind, then.up))
        return all(self.after(there).carry(move.thing, then) for there in turned)

    def open_spots(self, thing: str, keep: Keep, *, up: str = "", takers: Collection[str] = ()) -> Iterator[Place]:
        """Everywhere that has room for it, the nearest first: open desk that no hand will ever come near; then flat on top of another
        flat one; then open desk where a hand comes near and still gets by. takers = the hands that may set it down; () = whoever can."""
        t = self.desk.find(thing)
        up = up or t.up
        if not takers:
            takers = self.free_hands(t)
            if up != t.up:
                takers = {other for hand in takers for other in self.memory.hands if other != hand}
        if not takers:
            return
        spots = np.concatenate([self.memory.parking(t.kind, up, hand, ROUND_IT) for hand in sorted(takers)])
        spots = spots[np.argsort(np.hypot(spots[:, 0] - t.x, spots[:, 1] - t.z), kind="stable")]
        spots = spots[self._where_it_is_fetched(t, up, keep, spots)]
        like = self._has_to_lean(t, up, takers, keep)
        if like is not None:
            (x, z), at = self._axle(like[0]), like[1]
            spots = np.column_stack([spots[:, :2], at.yaw + np.arctan2(spots[:, 1] - z, spots[:, 0] - x) - math.atan2(at.z - z, at.x - x)])
        long, wide = (d / 2 + ROUND_IT for d in outline(self._here[t.name].kind, up))
        taken = np.array([row for n, o in self._here.items() if n != t.name for row in o.rows] + keep.outlines).reshape(-1, 8)
        near: list[Place] = []
        for some in np.array_split(spots, max(1, len(spots) // 150)):
            some = some[clear_of(some, long, wide, taken).all(1)]
            no_hand_comes = clear_of(some, long, wide, np.array(keep.room).reshape(-1, 8)).all(1)
            for (x, z, yaw), good in zip(some.tolist(), no_hand_comes.tolist()):
                place = Place(x, z, yaw, 0.0, up, t.kind)
                if good:
                    yield place
                elif len(near) < PATIENCE:
                    near.append(place)
        for name, o in self._here.items():
            under = o.thing
            if (name != t.name and up == "flat" == under.up and under.kind == t.kind and under.sure >= 0.5 and not under.tilt
                    and under.foot < 1.0 and not self.on_it(name) and name not in keep.wanted):
                yield Place(under.x, under.z, under.yaw, o.shape.high, up, t.kind)
        yield from (place for place in near if keep.free(put(t, place)))

    def _where_it_is_fetched(self, t: Thing, up: str, keep: Keep, spots: np.ndarray) -> np.ndarray:
        """(n,) yes or no: can the hand that brings it to its place later, if it has one, reach over there?"""
        later = keep.wanted.get(t.name)
        if later is None or later.up != up:
            return np.ones(len(spots), bool)
        (near, far), yes = self.config.desk.reach, np.zeros(len(spots), bool)
        for x, z in map(self._axle, self.memory.reachable(self.memory.spot(put(t, later)), leaving=True)):
            away = np.hypot(spots[:, 0] - x, spots[:, 1] - z)
            yes |= (away > near) & (away < far)
        return yes

    def _has_to_lean(self, t: Thing, up: str, takers: Collection[str], keep: Keep) -> tuple[str, Thing | Place] | None:
        """Where a claw can't come down upright, be it here or at the place it goes to later: (which hand, where). A block held by a leaning
        claw comes down level only if it is turned against the arm as it was when it was taken, so it has to be laid down turned like that."""
        if up == t.up and not any(self._free(self._here[t.name], hand, t.name)[0][TAKING] & UPRIGHT for hand in takers):
            return min(takers), t
        later = keep.wanted.get(t.name)
        if later is None or later.up != up:
            return None
        there = self.memory.spot(put(t, later))
        hands = self.memory.reachable(there, leaving=True)
        if not hands or any(self._free(there, hand, t.name)[0][LEAVING] & UPRIGHT for hand in hands):
            return None
        return min(hands), later

    # ---- what stands in the way
    def blockers(self, thing: str, to: Place | None = None) -> frozenset[str]:
        """Who has to go before this one can be taken (and, with `to`, set down there): the fewest that will do. Empty when nobody has to,
        or when it would be no use."""
        groups = self.ways_out(thing, to, n=1)
        return groups[0] if groups else frozenset()

    def ways_out(self, thing: str, to: Place | None = None, n: int = 3) -> list[frozenset[str]]:
        """Up to `n` groups of blocks, the smallest first: once one of them is gone, this one can be taken (and, with `to`, be carried
        there by the same hand). One empty group: nobody has to go. No group at all: it would be no use."""
        if to is None:
            return self._who_goes(self._here[thing], self.on_it(thing), thing, n)
        _, here, there = self._from_to(thing, to)
        return self._who_goes(here, self.on_it(thing) | self._lies_in(there, thing), thing, n, there)

    def ways_in(self, to: Place, n: int = 3) -> list[frozenset[str]]:
        """The same for an empty place: who has to go before anybody can set something down there."""
        there = self.memory.spot(Thing(to.kind, "", to.x, to.z, to.yaw, to.foot, to.up))
        return self._who_goes(there, self._lies_in(there, ""), "", n)

    def _who_goes(self, here: Spot, always: frozenset[str], but: str, n: int, there: Spot | None = None) -> list[frozenset[str]]:
        """Of every hold that would do here (and there), who bars it. always = those who have to go in any case."""
        found: dict[frozenset[str], float] = {}
        if not always <= self._here.keys():
            return []                             # something that never moves lies there
        taking = but in self._here
        for hand in self.memory.hands:
            room = TAKING if taking else LEAVING
            bars = {name: barred[room] for name, barred in self._free(here, hand, but)[1].items() if barred[room]}
            if there is None:
                may = self.memory.claws(here, hand).open[room] & ~self._untakable.get((here.number, hand, but), 0)
            else:
                may = self.memory.same_hold(here, there, hand) & ~as_taken(self._untakable.get((here.number, hand, but), 0))
                bars = {name: as_taken(ways) for name, ways in bars.items()}
                for name, barred in self._free(there, hand, but)[1].items():
                    bars[name] = bars.get(name, 0) | as_left(barred[LEAVING])
            names, sets, cheapest = list(bars), list(bars.values()), {}
            for k in members(may):
                who = sum((ways >> k & 1) << j for j, ways in enumerate(sets))
                cheapest[who] = min(cheapest.get(who, 99.0), who.bit_count() + 0.1 * PRICE[k])
            for who in sorted(cheapest, key=cheapest.__getitem__)[:n + len(always)]:
                group = always.union(names[j] for j in members(who))
                found[group] = min(found.get(group, 99.0), cheapest[who])
        groups = sorted(found, key=lambda g: (len(g), found[g], sorted(g)))[:n]
        return [frozenset()] if frozenset() in groups else groups

    # ---- the long look
    def route_ok(self, move: Move) -> bool:
        """The whole flight, not only its two ends. Slower (5 to 20 ms), so it is asked only of moves that are about to be
        used."""
        return self.refused(move) is None

    def refused(self, move: Move) -> Move | None:
        """The same long look: None = it can be flown. Else what can't, as `wary` takes it (`inf` seconds): this move; or, when the hand doesn't even
        get to the block like that, a move to where the block lies, and that one bars the hold whatever place it was for."""
        if move.hold is None:
            return None                           # a hook and a shove have been looked at all along their way
        t, arm, home = self.desk.find(move.thing), self.config.arm(move.hand), {n: a.home for n, a in self.config.arms.items()}
        never = replace(move, seconds=math.inf)
        if move.kind == "across":
            if len(set(self._here[t.name].kind.size[1:])) == 1:
                return None                       # one with a square end can also go over the desk: Duo.pass_across looks that up itself
            try:
                handover.find(self.desk, move.thing, move.to, self.config, home, giver=move.hand)
                return None
            except (NoWay, OutOfReach):
                return never
        kind, kinds = self._here[move.thing].kind, {k.name: k for k in self.desk.kinds}
        try:
            level = level_at(kind, t, move.hold.along)                             # as the hand takes one that leans
            g, own = grip(level, kind, move.hold, arm.base), partial(desk_for, arm.base, self.desk, kinds)
            best, _ = comes_down(g, arm, own(without=(t.name,), at=level))
            if best is None:
                return replace(never, to=_place_of(t))
            routes.route(arm.home, beside(g, best.off), arm, own(at=level), open_mm=best.wide)
        except (NoWay, OutOfReach):
            return replace(never, to=_place_of(t))
        try:
            lifted, to = routes.climb(g.joints(arm)[0], LIFTED, arm)[-1], replace(move.to, kind=t.kind)
            next(set_downs(lifted, Held(g, level, kind, arm.base), to, arm, own(without=(t.name,), at=to)))
            return None
        except (NoWay, OutOfReach):
            return never

    # ---- the desk, looked at pair by pair
    def _from_to(self, thing: str, to: Place) -> tuple[Thing, Spot, Spot]:
        t = self.desk.find(thing)
        return t, self._here[thing], self.memory.spot(put(t, to))

    def _free(self, spot: Spot, hand: str, but: str) -> tuple[tuple[int, ...], dict[str, tuple[int, ...]]]:
        """Which of WAYS this hand may use round a block that is here, when `but` isn't in the way, for each of ROOMS; and for everybody who
        bars some of them, which."""
        key = spot.number, hand, but
        if key not in self._free_now:
            claws, bars = self.memory.claws(spot, hand), {}
            free = claws.open
            if free[TAKING]:
                near = [(n, o) for n, o in self._here.items() if n != but and spot.near(o, CLAW)]
                claws.meet([o for _, o in near])
                for n, o in near:
                    barred = claws.met[o.number]
                    if any(barred):
                        bars[n] = barred
                        free = tuple(ways & ~bar for ways, bar in zip(free, barred))
            if never := self._untakable.get(key, 0):
                free = tuple(ways & ~never for ways in free)
            self._free_now[key] = free, bars
        return self._free_now[key]

    def _lies_in(self, spot: Spot, but: str) -> frozenset[str]:
        """Who lies where this block is to go, or so that it would be let down onto them."""
        return frozenset([n for n, o in self._here.items() if n != but and spot.near(o, spot.size) and o.shape.foot + o.shape.high > spot.shape.foot + 2.0
                          and overlap(o.shape, spot.shape, 0.5)] + [n for n in (self.memory.stands_there(spot),) if n])

    def _rows_that_hold_something_up(self) -> dict[str, tuple[str, bool, float]]:
        """Something that tips over sideways is held up by what it leans on, and by everything in the row behind that.
        -> name: (who tips, is this the outermost of the row, which way that one tips)"""
        rows = {}
        for tipping, t in self._here.items():
            row = [n for n, o in self._here.items() if n != tipping and leans_on(t.thing, t.shape, o.shape)]
            for prop in row:                      # grows while it is walked through: who stands behind this one?
                behind = [n for n, o in self._here.items() if n not in row and n != tipping and leans_on(t.thing, self._here[prop].shape, o.shape)]
                rows[prop] = tipping, not behind, t.thing.tilt_to
                row += behind
        return rows

    def _axle(self, hand: str) -> tuple[float, float]:
        """Where this arm turns, on the desk."""
        x, _, z = self.config.arm(hand).base.to_desk((0.0, 0.0, kin.AXLE))
        return float(x), float(z)

    def _within_reach(self, x: float, z: float) -> bool:
        """Could a thing that is here be fetched again?"""
        near, far = self.config.desk.reach
        return any(near <= math.hypot(x - a, z - b) <= far for a, b in map(self._axle, self.memory.hands))

    def _far(self, hand: str, here: Spot, there: Spot) -> float:
        """What the way costs, and a little for being far from the arm: of two hands that can, the nearer one."""
        (x, z), a, b = self._axle(hand), here.shape, there.shape
        return PER_MM * (math.hypot(a.x - b.x, a.z - b.z) + 0.2 * (math.hypot(a.x - x, a.z - z) + math.hypot(b.x - x, b.z - z)))


def _sort(h: Hold) -> tuple[float, int, bool]:
    """What two holds have in common that go wrong together: everything but the lean."""
    return h.along, h.side, h.ends


def _place_of(t: Thing) -> Place:
    """Where it lies."""
    return Place(t.x, t.z, t.yaw, t.foot, t.up, t.kind)


def _quarters(kind: Kind, up: str) -> tuple[float, ...]:
    """By how much a block may be turned and still look the same: a square or round one may just as well come down turned by a quarter."""
    long, wide = outline(kind, up)
    return (0.0, math.pi / 2) if long == wide else (0.0,)


def turns_over(kind: Kind, up: str, to: str) -> bool:
    """Is that the same block a quarter turn round its length, and is there room for two claws on it?"""
    square = kind.size[1] == kind.size[2]
    return "end" not in (up, to) and kind.size[0] >= handover.LEAST_LONG and not kind.round and (up != to or square)


class Keep:
    """Room that must stay free: where a hand will have to come down for every grab and every set-down that is still to come, and
    every place in the drawing that is still empty."""

    def __init__(self, desk: Desk, todo: Sequence[tuple[str, Place]], config: Config, memory: Memory | None = None) -> None:
        """todo = (which block, where it is going), in any order. memory as in Moves."""
        self.memory = memory or Memory(config, desk.fixed)
        self.wanted = {name: place for name, place in todo}
        things = {t.name: t for t in desk.things}
        self._ends = {name: (self.memory.spot(things[name]), self.memory.spot(put(things[name], place)))
                      for name, place in todo if name in things}
        places = [there for _, there in self._ends.values()]
        self.outlines = [s.rows[0] for s in places if s.shape.foot < 1.0]
        """the places on the desk that are still empty, as rows for `clear_of`"""
        self.room = [_hands_room(end) for ends in self._ends.values() for end in ends]
        """a box round every grab and every set-down that is big enough for any claw"""
        self._places = [s.shape for s in places]

    def free(self, thing: Thing) -> bool:
        """Would it be out of everybody's way there?"""
        spot = self.memory.spot(thing)
        if any(spot.shape.foot + spot.shape.high > p.foot and overlap(spot.shape, p, ROUND_IT) for p in self._places):
            return False
        return all(self._stays_open(end, spot) for name, ends in self._ends.items() if name != thing.name for end in ends)

    def later(self, thing: Thing) -> bool:
        """If it has a place of its own to go to: could a hand bring it from there to that place?"""
        place, here = self.wanted.get(thing.name), self.memory.spot(thing)
        if place is None or not same_way_up(thing, place, here.kind):
            return True
        there = self.memory.spot(put(thing, place))
        return any(self.memory.same_hold(here, there, hand) for hand in self.memory.hands)

    def _stays_open(self, end: Spot, spot: Spot) -> bool:
        """With `spot` taken, is there still a claw with room to spare that gets to this block or this place, an upright one if there was
        one? Nothing is lost where there was none."""
        had = False
        for hand in self.memory.hands if end.near(spot, CLAW) else ():
            claws = self.memory.claws(end, hand)
            ways = claws.open[EASY] & UPRIGHT or claws.open[EASY]
            if ways:
                claws.meet([spot])
                if ways & ~claws.met[spot.number][EASY]:
                    return True
                had = True
        return not had


def _hands_room(spot: Spot, along: float = 26.0, across: float = 32.0) -> tuple[float, ...]:
    """A box round a block that holds every claw that could come down there, held at its middle or 16 mm off it, as a row for `clear_of`."""
    x, z, c, s, long, wide, *rest = spot.rows[0]
    return x, z, c, s, min(long, along), wide + across, *rest


def _tight(free: tuple[int, ...], way: int) -> float:
    """What it costs that this way has no more room than it has."""
    return next(price for ways, price in zip(free, TIGHT) if ways >> way & 1)
