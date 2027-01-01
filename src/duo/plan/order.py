"""From the desk as it is to the desk as it should be: which block goes where, in which order, and what has to get out of the way.

Every building job is this and a drawing. A tower, a house, a tidy desk, "everything to the side": each is a list of places, and
any block of the right kind may fill any of them.

How it thinks (docs/DESIGN.md, section 9): best first over whole desks. From each desk it tries every block that can be taken
now for every place that is ready for it. Where a wanted block can't be taken, or a place can't be reached, it asks who is in the
way and tries to get those out of it: to their own place if they have one, else parked, else hooked or shoved. Desks are valued by
the seconds spent so far plus the seconds still needed at the very least, and a block that nobody can get hold of counts as not
there yet, so that freeing it is progress.

Nothing is worked out before its turn comes: a desk is valued when it is the most promising one, and what could be done on it is
looked at one idea at a time, the best idea first. Most of what is thought of never has its turn.
"""
from __future__ import annotations

import heapq
import itertools
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from duo.config import Config
from duo.plan.claws import EDGE, Memory
from duo.plan.moves import PER_MM, SECONDS, Keep, Move, Moves, turns_over
from duo.world import RESTS, Desk, Place, Solid, Thing, near, overlap, put, rests, same_way_up, solid

STUCK = 3.0
"""seconds for every block that has to get out of the way first and has no place of its own to go to"""
GREEDY, CAREFUL = 3.0, 1.3
"""how many times as much as what is done the rest counts: first much, to be quick about finding any way at all; then little, to find a
quicker one"""
SECOND_BEST = 2.0
"""seconds that the second spot to park a block in, or the second way to push it, counts as worse than the first: it is there for when the
first one turns out to be no good"""
WORTH = 0.5
"""a quicker plan has to save this many seconds, or it isn't worth looking for"""
DESKS_A_SECOND = 150
"""how many desks it looks at for every second it may think. It counts desks and not time, so that the same desk gives the same plan"""
IN_PLACE, TURNED = 6.0, 8.0
"""mm and degrees: a block no farther than this from a place stands in it"""
SLACK = 3.0
"""mm and degrees more for one that counted as standing there before. Else a wall that is just right now and a hair off in the next look
would bring down everything that has been built on it since"""
CLOSE_LOOKS = 8
"""how many pairs of a place and a block are looked at closely on one desk"""
NEVER, LACKING = 1e4, 30.0
"""seconds: for what can't be done, and for a place that nobody can fill"""


NOBODY: Mapping[str, str] = {}


@dataclass(frozen=True)
class Plan:
    """What to do, in order."""

    moves: tuple[Move, ...]
    fills: dict[str, str]
    """place -> the block that will stand there"""
    whole: bool
    """False: it leads closer to the drawing but not all the way; `stuck` says why"""
    seconds: float
    """of arm time"""
    thought: float
    """seconds it took to find"""
    stuck: str = ""
    cut_short: bool = False
    """it isn't whole, and there was more to try: with more time it might be"""


def arrange(desk: Desk, goal: Sequence[Place], config: Config, *, think: float = 2.0, wary: Sequence[Move] = (),
            settled: Mapping[str, str] = NOBODY) -> Plan:
    """The quickest way it finds within `think` seconds. Blocks that already stand where the drawing wants one stay there.

    Always comes back with something: the whole way, or as far as it got and what it got stuck on. The same desk and drawing give
    the same plan. wary = moves that went wrong: the same block is then rather held another way; one of them that takes `inf` seconds has no
    way at all on this desk, and when it says no hold either, this block doesn't go to that place from anywhere. settled = who stood in
    which place before (place -> block, see `standing`). Nothing in here looks or moves: `duo.build.build` does, one move at a time."""
    return _Search(desk, goal, config, wary, settled).run(think)


def adjust(plan: Plan, desk: Desk, goal: Sequence[Place], config: Config, *, wary: Sequence[Move] = (),
           settled: Mapping[str, str] = NOBODY) -> Plan | None:
    """The same plan on the desk as it has turned out: every move worked out anew from where things really are, in a few milliseconds.
    None when one of them isn't possible any more, or doesn't lead to the drawing."""
    began = time.perf_counter()
    found = _Search(desk, goal, config, wary, settled).again(plan.moves)
    return found and Plan(found.path, found.stage.filled, True, found.spent, time.perf_counter() - began)


def standing(desk: Desk, goal: Sequence[Place], config: Config, *, settled: Mapping[str, str] | None = None) -> dict[str, str]:
    """Which places of the drawing are filled, and by whom: place -> block. By the measure that `arrange` uses: what lies on something has to
    be right as seen from what carries it. settled = the same from the look before; None = there was none, and then whatever is there already
    gets the benefit of the doubt: nobody takes a tower apart for a few mm."""
    search = _Search(desk, goal, config, (), settled or NOBODY)
    search.in_place = IN_PLACE if settled is not None else IN_PLACE + SLACK
    return search.stage(search.first).filled


def match(desk: Desk, goal: Sequence[Place], config: Config) -> dict[str, str]:
    """A first guess of who goes where (place -> block), the nearest and the right way up first. Only a starting point: the
    search may change it."""
    search = _Search(desk, goal, config)
    stage = search.stage(search.first)
    return {**stage.filled, **stage.pairs}


class At(NamedTuple):
    """An empty place, where it is talked about in one breath with blocks: one of those may have the same name."""

    place: str


Tries = Callable[[], Iterator[tuple[Move, float]]]
"""something worth trying, not worked out yet: -> the moves it comes to, and by how many seconds less there is left to do after each"""


@dataclass
class _Stage:
    """One desk on the way there."""

    moves: Moves
    filled: dict[str, str]
    """place -> the block that stands in it"""
    open: dict[str, Place]
    """the empty places, moved by as much as what they stand on is off"""
    ready: tuple[str, ...]
    """those of them that have all they stand on"""
    spare: tuple[str, ...]
    """the blocks that don't stand in a place"""
    price: dict[tuple[str, str], float] = field(default_factory=dict)
    """(place, block) -> seconds"""
    pairs: dict[str, str] = field(default_factory=dict)
    """place -> block: who goes where, as it looks from here"""
    barred: frozenset[str | At] = frozenset()
    """the blocks nobody can take now, and the ready places where nobody can set anything down now"""
    bars: dict[str | At, list[frozenset[str]]] = field(default_factory=dict)
    """for those of them that matter: the groups of blocks that bar them"""
    now: list[tuple[str, str]] = field(default_factory=list)
    """(place, block): what can be done right now"""
    twice: list[tuple[str, str]] = field(default_factory=list)
    """(place, block): what could be done if the block were held another way, so it has to be taken twice"""
    left: float = 0.0
    """seconds still to go, everything that is in the way counted in"""
    least: float = 0.0
    """seconds still to go if nothing were in the way"""


@dataclass
class _Found:
    """The best there is so far."""

    spent: float
    path: tuple[Move, ...]
    stage: _Stage


class _Search:
    """One drawing, one desk to start from."""

    def __init__(self, desk: Desk, goal: Sequence[Place], config: Config, wary: Sequence[Move] = (), settled: Mapping[str, str] = NOBODY) -> None:
        self.config, self.memory, self.settled = config, Memory(config, desk.fixed), settled
        self.first = Moves(desk, config, self.memory, wary=wary)
        named = [replace(p, name=p.name or f"place {i + 1}") for i, p in enumerate(goal)]
        self.goal = {p.name: p for p in sorted(named, key=lambda p: p.foot)}      # what carries comes before what is carried
        self._together = {n: [o for o, q in self.goal.items() if o != n and (q.on and set(q.on) == set(p.on) or any({n, o} <= set(r.on) for r in self.goal.values()))]
                          for n, p in self.goal.items()}
        """for every place those that carry something together with it, or lie on the same ones beside it"""
        self._never = {(m.to.name, m.thing) for m in wary if m.seconds == math.inf and m.hold is None}
        """(place, block): what doesn't go together, wherever the block lies"""
        self.in_place = IN_PLACE
        self.looked = 0
        self._stages: dict[tuple, _Stage] = {}
        self._prices: dict[tuple[int, int], float] = {}

    # ---- the search
    def run(self, think: float) -> Plan:
        """First any way at all, in a hurry; then, with what time is left, a quicker one."""
        began = time.perf_counter()
        self._until, self._most = began + think, think * DESKS_A_SECOND
        found, closest = self._best_first(GREEDY, None)
        if found is not None:
            better, _ = self._best_first(CAREFUL, found)
            found = self._without_detours(better or found)
            return Plan(found.path, found.stage.filled, True, found.spent, time.perf_counter() - began)
        return Plan(closest.path, {**closest.stage.filled, **closest.stage.pairs}, False, closest.spent, time.perf_counter() - began,
                    self._why(closest.stage), self._ran_out)

    def _best_first(self, hurry: float, best: _Found | None) -> tuple[_Found | None, _Found]:
        """Look at the most promising desk, think of everything that could be done on it, go on with the most promising of all that. Without
        a `best` it ends with the first whole way it finds. -> (the best whole way, how near it came)"""
        turn = itertools.count(step=-1)           # of two that look the same the newer one comes first: on toward the end
        heap: list = [(0.0, next(turn), 0.0, (), self.first)]
        seen: dict[tuple, float] = {}
        closest: _Found | None = None
        refine = best is not None
        while heap and (closest is None or self.looked < self._most and time.perf_counter() < self._until):
            _, _, spent, path, what = heapq.heappop(heap)
            if isinstance(what, Moves):
                looks = what.looks()
                if seen.get(looks, np.inf) <= spent:
                    continue
                seen[looks], what = spent, self.stage(what)
                if closest is None or (len(what.open), what.left, spent) < (len(closest.stage.open), closest.stage.left, closest.spent):
                    closest = _Found(spent, path, what)
                if not what.open:
                    if best is None or spent < best.spent:
                        best = _Found(spent, path, what)
                        if not refine:
                            break
                    continue
                value = spent + hurry * what.left
                if heap and value > heap[0][0]:
                    heapq.heappush(heap, (value, next(turn), spent, path, what))
                    continue
            stage, tries = what if isinstance(what, tuple) else (what, None)
            if best is not None and spent + stage.least > best.spent - WORTH:
                continue
            if tries is None:
                for seconds, gain, idea in self._ideas(stage):
                    heapq.heappush(heap, (spent + seconds + hurry * (stage.left - gain), next(turn), spent, path, (stage, idea)))
            else:
                for n, (move, gain) in enumerate(tries()):
                    later = spent + move.seconds
                    value = later + hurry * (stage.left - gain) + n * SECOND_BEST
                    heapq.heappush(heap, (value, next(turn), later, (*path, move), stage.moves.after(move)))
        self._ran_out = bool(heap)
        return best, closest

    def _without_detours(self, found: _Found) -> _Found:
        """The same plan without what it can do without: a block that was put out of the way may turn out not to have been in it."""
        for i, move in enumerate(found.path):
            if move.kind in ("park", "hook", "shove"):
                shorter = self.again((*found.path[:i], *found.path[i + 1:]))
                if shorter is not None and shorter.spent < found.spent:
                    return self._without_detours(shorter)
        return found

    def again(self, path: Sequence[Move]) -> _Found | None:
        """These moves once more from the start, each worked out anew, those to a place in the drawing aimed at where that place is now. None
        when one of them isn't possible any more or the drawing isn't finished at the end."""
        now, done = self.first, []
        for move in path:
            to = move.to
            if to.name in self.goal:
                stage = self._in_place(now)
                if to.name in stage.filled:
                    continue
                to = stage.open[to.name]
            if move.kind in ("carry", "park"):
                same = now.carry(move.thing, to)
                same = same and replace(same, kind=move.kind, why=move.why)
            elif move.kind == "across":
                same = now.across(move.thing, to)
                same = same and replace(same, why=move.why)
            else:
                every = now.hooks(move.thing) + now.shoves(move.thing)
                same = next((replace(m, why=move.why) for m in every if m.kind == move.kind and np.hypot(m.to.x - to.x, m.to.z - to.z) < 8.0), None)
            if same is None:
                return None
            done.append(same)
            now = now.after(same)
        stage = self._in_place(now)
        return None if stage.open else _Found(sum(m.seconds for m in done), tuple(done), stage)

    # ---- what one desk is worth
    def stage(self, moves: Moves) -> _Stage:
        """What is in its place, what is missing, who should go there, and how long that will take at least."""
        key = tuple((t.name, self.memory.spot(t).number) for t in moves.desk.things)
        if key not in self._stages:
            self.looked += 1
            stage = self._stages[key] = self._in_place(moves)
            if stage.open:
                self._hand_out(stage)
                self._add_up(stage)
        return self._stages[key]

    def _in_place(self, moves: Moves) -> _Stage:
        desk, filled, open_, ready = moves.desk, {}, {}, []
        free = {t.name: t for t in desk.things}
        for name, place in self.goal.items():
            on = [filled.get(o) for o in place.on]
            if not all(on):
                open_[name] = place
                continue
            place, kind = self._aimed(place, desk, filled), self.config.kinds[place.kind]
            there = [t for t in free.values() if near(t, place, mm=self.in_place, deg=TURNED, kind=kind)]
            before = free.get(self.settled.get(name, ""))
            if before is not None and near(before, place, mm=IN_PLACE + SLACK, deg=TURNED + SLACK, kind=kind):
                there = [before]
            if there:
                filled[name] = min(there, key=lambda t: np.hypot(t.x - place.x, t.z - place.z)).name
                del free[filled[name]]
            else:
                open_[name] = place
                ready.append(name)
        return _Stage(moves, filled, open_, tuple(ready), tuple(n for n, t in free.items() if t.sure >= 0.5))

    def _aimed(self, place: Place, desk: Desk, filled: dict[str, str]) -> Place:
        """Where a piece really has to go, given how the others really stand. That is what keeps 2 mm here and 2 mm there from adding up.

        It goes along with what it stands on. And it keeps its distance from the pieces that belong beside it: a wall goes along with the
        other wall, a log laid across two walls goes along with the ones that lie there already, as long as it stays well on the walls."""
        def off(names: Sequence[str]) -> tuple[float, float]:
            far = [(t.x - p.x, t.z - p.z) for n in names if n in filled for t, p in ((desk.find(filled[n]), self.goal[n]),)]
            return (sum(x for x, _ in far) / len(far), sum(z for _, z in far) / len(far)) if far else (0.0, 0.0)

        beside = off(self._together[place.name])
        if not place.on:
            return replace(place, x=place.x + beside[0], z=place.z + beside[1])
        below, c, s = off(place.on), math.cos(place.yaw), math.sin(place.yaw)
        aimed = replace(place, x=place.x + below[0], z=place.z + below[1])
        if beside == (0.0, 0.0):
            return aimed
        across = (beside[1] - below[1]) * c - (beside[0] - below[0]) * s           # how much farther sideways the others lie than what carries them
        supports = [solid(self.config.kinds[t.kind], t) for t in (desk.find(filled[o]) for o in place.on)]
        for share in (1.0, 0.5):
            moved = replace(aimed, x=aimed.x - share * across * s, z=aimed.z + share * across * c)
            if rests(solid(self.config.kinds[place.kind], moved), supports, spare=4.0):
                return moved
        return aimed

    def _hand_out(self, stage: _Stage) -> None:
        """Give every open place a block, so that it all takes the fewest seconds. Somebody who is in the way gets a place of his own if he
        can: then he has to be carried only once."""
        moves, places, blocks = stage.moves, list(stage.open), list(stage.spare)
        there = {p: self.memory.spot(_ghost(place)) for p, place in stage.open.items()}
        things = [moves.desk.find(b) for b in blocks]
        cost = np.array([[NEVER if (p, t.name) in self._never else self._price(t, stage.open[p], there[p].number) for t in things]
                         for p in places]).reshape(len(places), len(blocks))
        stage.price = {(p, b): float(cost[i, j]) for i, p in enumerate(places) for j, b in enumerate(blocks)}
        stage.barred = frozenset([b for b in blocks if not moves.free_hands(b)]
                                 + [At(p) for p in stage.ready if not moves.free_hands(there[p].thing, leaving=True)])
        waits = np.array([STUCK * (b in stage.barred) for b in blocks])
        stage.pairs = _cheapest(places, blocks, cost, waits)
        nuisance = {b for who in _all_wanted(stage) for group in self._who_bars(stage, who)[:1] for b in group}
        if nuisance:
            stage.pairs = _cheapest(places, blocks, cost, waits - [STUCK * (b in nuisance) for b in blocks])
        least = _cheapest(places, blocks, cost)
        stage.least = sum(stage.price[pair] for pair in least.items()) + LACKING * (len(places) - len(least))

    def _who_bars(self, stage: _Stage, who: str | At) -> list[frozenset[str]]:
        """The groups of blocks that keep this block from being taken, or keep anything from being set down in this place."""
        if who not in stage.barred:
            return []
        if who not in stage.bars:
            stage.bars[who] = stage.moves.ways_in(stage.open[who.place]) if isinstance(who, At) else stage.moves.ways_out(who)
        return stage.bars[who]

    def _add_up(self, stage: _Stage) -> None:
        """What is left to do: everybody to his place, and out of the way with those who have no place of their own."""
        on_the_move, standing, in_the_way = set(stage.pairs.values()), set(stage.filled.values()), set()
        for who in _all_wanted(stage):
            if who in stage.barred:
                in_the_way |= min((group - on_the_move for group in self._who_bars(stage, who)), key=len, default=frozenset({who}))
        stage.left = (sum(stage.price[pair] for pair in stage.pairs.items()) + LACKING * (len(stage.open) - len(stage.pairs))
                      + STUCK * (len(in_the_way) + self._jam(stage)) + SECONDS["carry"] * len(in_the_way & standing))

    def _jam(self, stage: _Stage) -> int:
        """How many blocks have to move for nothing before any one can be brought to any place. This is what tells a desk on which the next
        block is nearly free from one that is as tight as ever. What can be done right now is noted on the way."""
        pairs = [(b in stage.barred, b != stage.pairs.get(p), stage.price[p, b], p, b) for p in stage.ready for b in stage.spare if stage.price[p, b] < NEVER]
        fewest = 3
        for stuck, _, _, p, b in sorted(pairs)[:CLOSE_LOOKS]:
            if stuck and fewest < 2:
                break
            t, to, moves = stage.moves.desk.find(b), stage.open[p], stage.moves
            if stage.price[p, b] < SECONDS["across"]:                              # one hand: it needs a hold that works at both ends
                groups = moves.ways_out(b, to)
                if frozenset() not in groups and b not in stage.barred and At(p) not in stage.barred:
                    stage.twice.append((p, b))    # each of the two is free, and only no hold fits both
                    fewest = min(fewest, 1)
            else:
                nobody = [frozenset()]
                groups = [x | y for x in (self._who_bars(stage, At(p)) if At(p) in stage.barred else nobody)
                          for y in (self._who_bars(stage, b) if b in stage.barred else nobody)]
            few = min((len(group - {b}) for group in groups), default=3)
            if few == 0:
                stage.now.append((p, b))
            fewest = min(fewest, few)
        return fewest

    def _price(self, block: Thing, place: Place, there: int) -> float:
        """Seconds to bring this block to this place when no other block is in the way: a carry, a pass, or both one after the other."""
        if block.kind != place.kind:
            return NEVER
        key = self.memory.spot(block).number, there
        if key not in self._prices:
            self._prices[key] = self._worked_out(block, place)
        return self._prices[key]

    def _worked_out(self, block: Thing, place: Place) -> float:
        kind = self.config.kinds[block.kind]
        there = self.memory.spot(put(block, place))
        take, leave = self.memory.reachable(self.memory.spot(block), leaving=False), self.memory.reachable(there, leaving=True)
        if self.memory.stands_there(there):
            return NEVER
        if not take or not leave:
            return NEVER
        far = PER_MM * float(np.hypot(block.x - place.x, block.z - place.z)) + (0.0 if self.memory.graspable(self.memory.spot(block)) else 2 * STUCK)
        if same_way_up(block, place, kind):                                        # from one hand's side to the other's by way of the middle
            return (SECONDS["carry"] if take & leave else SECONDS["park"] + SECONDS["carry"]) + far
        if not turns_over(kind, block.up, place.up):
            return NEVER
        return SECONDS["across"] + far + (SECONDS["carry"] if len(take | leave) == 1 else 0.0)

    # ---- what to try
    def _ideas(self, stage: _Stage) -> Iterator[tuple[float, float, Tries]]:
        """Everything worth trying on this desk, roughly: (seconds it takes at least, seconds less to go afterwards, how to work it out)."""
        keep = Keep(stage.moves.desk, [(b, stage.open[p]) for p, b in stage.pairs.items()], self.config, self.memory)
        for place, block in stage.now:
            price = stage.price[place, block]
            other = 0.0 if stage.pairs.get(place) == block else SECOND_BEST        # any log will do; to try them all would take for ever
            yield price + other, price, partial(self._bring, stage, block, place, keep)
        for place, block in stage.twice:
            yield SECONDS["park"], STUCK, partial(self._take_twice, stage, block, place, keep)
        worth, why = self._in_the_way(stage)
        for name, gain in worth.items():
            yield SECONDS["shove"], gain, partial(self._clear, stage, name, why[name], gain, keep)

    def _in_the_way(self, stage: _Stage) -> tuple[dict[str, float], dict[str, str]]:
        """Who would have to go, for whose sake, and how much that is worth. Somebody who is in several people's way is worth the most; one
        who can't be taken himself passes half of it on to those who bar him."""
        worth: dict[str, float] = {}
        why: dict[str, str] = {}
        wanted = [(who, STUCK) for who in _all_wanted(stage) if who in stage.barred]
        seen = set()
        while wanted:
            who, gain = wanted.pop(0)
            if who in seen:
                continue
            seen.add(who)
            if not isinstance(who, At):                                            # he could also be pushed out from between the others
                worth[who] = worth.get(who, 0.0) + gain
                why.setdefault(who, "out of its corner")
            for group in self._who_bars(stage, who):
                for name in group:
                    worth[name] = worth.get(name, 0.0) + gain / len(group)
                    why.setdefault(name, f"makes room for {who.place}" if isinstance(who, At) else f"frees {who}")
                    if name in stage.barred or not stage.moves.free_hands(name):
                        stage.barred |= {name}
                        wanted.append((name, gain / 2 / len(group)))
        return worth, why

    def _bring(self, stage: _Stage, block: str, place: str, keep: Keep) -> Iterator[tuple[Move, float]]:
        """This block to this place; on the wrong side, by way of the other hand."""
        moves, to, price = stage.moves, stage.open[place], stage.price[place, block]
        move = moves.carry(block, to) or moves.across(block, to)
        if move is not None:
            yield move, price
        else:
            for move in moves.parks(block, keep, up=to.up):
                turned = "turned on its flat side" if to.up == "flat" else "turned on edge"
                yield replace(move, why=turned if move.kind == "across" else "to where the other hand gets it, too"), price - SECONDS["carry"]

    def _take_twice(self, stage: _Stage, block: str, place: str, keep: Keep) -> Iterator[tuple[Move, float]]:
        for move in stage.moves.parks(block, keep, then=stage.open[place]):
            yield replace(move, why="to take it another way"), STUCK

    def _clear(self, stage: _Stage, name: str, why: str, gain: float, keep: Keep) -> Iterator[tuple[Move, float]]:
        """Get this one out of the way: park it, or if nobody can pick it up or there is no room for it, hook it or push it."""
        parked = stage.moves.parks(name, keep) if name not in stage.barred else []
        for move in parked or stage.moves.hooks(name) + stage.moves.shoves(name):
            yield replace(move, why=why), gain

    # ---- why not
    def _why(self, stage: _Stage) -> str:
        """What it got stuck on, for a person."""
        lacking = [p for p in stage.open if p not in stage.pairs]
        if lacking:
            p = stage.open[lacking[0]]
            there = self.memory.spot(_ghost(p))
            if self.memory.stands_there(there):
                return f"{p.name!r} can't be filled: {self.memory.stands_there(there)} is in the way, and that never moves"
            if not self.memory.reachable(there, leaving=True):
                return f"{p.name!r} can't be filled: no hand can set anything down there"
            return f"nobody can fill {', '.join(repr(n) for n in lacking)}: that takes a {p.kind} a hand can reach, {HOW[p.up]}"
        stuck = [b for b in stage.pairs.values() if b in stage.barred]
        if stuck:
            beside = {b: self._too_close_to(stage.moves.desk.find(b)) for b in sorted(stuck)}
            why = "; ".join(f"{b} lies too close to {who}" for b, who in beside.items() if who)
            return f"no way found to get hold of {', '.join(beside)}{f' ({why})' if why else ''}"
        return f"no way found to fill {', '.join(repr(p) for p in stage.open)}"

    def _too_close_to(self, t: Thing) -> str:
        """What never moves and keeps every hand from this block, two of them at most; "" = nothing does."""
        spot = self.memory.spot(t)
        if self.memory.graspable(spot):
            return ""
        return " and ".join(sorted({name for hand in self.memory.hands for name in self.memory.claws(spot, hand).still})[:2])


def _all_wanted(stage: _Stage) -> list[str | At]:
    """The blocks that are to go somewhere, and the places that can be filled next."""
    return [*stage.pairs.values(), *map(At, stage.ready)]


HOW = {"flat": "lying flat", "edge": "on its long edge", "end": "upright"}


def _ghost(place: Place) -> Thing:
    """A block as it will stand there."""
    return Thing(place.kind, "", place.x, place.z, place.yaw, place.foot, place.up)


def _cheapest(places: list[str], blocks: list[str], cost: np.ndarray, extra: np.ndarray | float = 0.0) -> dict[str, str]:
    """Hand out the blocks to the places at the lowest price altogether; places that nobody can fill are left out."""
    rows, cols = linear_sum_assignment(cost + extra)
    return {places[i]: blocks[j] for i, j in zip(rows, cols) if cost[i, j] < NEVER}


def check(goal: Sequence[Place], config: Config) -> list[str]:
    """What is wrong with a drawing by itself, as sentences; [] = it can stand. Two in the same place, something in the air,
    something out of reach, no order in which a hand could build it."""
    named = [replace(p, name=p.name or f"place {i + 1}") for i, p in enumerate(goal)]
    names, shape = {p.name: p for p in named}, {p.name: solid(config.kinds[p.kind], p) for p in named}
    wrong = [f"two places are called {n!r}" for n in names if sum(p.name == n for p in named) > 1]
    wrong += [f"{p.name!r} stands on {o!r}, and there is no such place" for p in named for o in p.on if o not in names]
    if wrong:
        return wrong
    for a, b in itertools.combinations(named, 2):
        if overlap(shape[a.name], shape[b.name], -2.0) and min(_top(shape[a.name]), _top(shape[b.name])) > max(a.foot, b.foot) + 2.0:
            wrong.append(f"{a.name!r} and {b.name!r} are in the same place")
    for p in named:
        if p.foot >= 1.0 and not p.on:
            wrong.append(f"{p.name!r} is {p.foot:.0f} mm over the desk, and the drawing doesn't say what it stands on")
        elif p.on and not all(abs(_top(shape[o]) - p.foot) < RESTS for o in p.on):
            wrong.append(f"{p.name!r} doesn't touch everything it is to stand on")
        elif p.on and not rests(shape[p.name], [shape[o] for o in p.on]):
            wrong.append(f"{p.name!r} would fall off what it stands on")
    memory = Memory(config)
    far = [p.name for p in named if not memory.reachable(memory.spot(_ghost(p)), leaving=True)]
    wrong += [f"{p.name!r} would stand over {it}" if it == EDGE else f"{p.name!r} is where {it} stands, and that never moves"
              for p in named if (it := memory.stands_there(memory.spot(_ghost(p))))]
    if far:
        return [*wrong, f"no hand reaches {', '.join(map(repr, far))}"]
    # Taking it apart is building it backwards, and with every piece that goes it only gets easier. So whoever can be taken, is.
    left = Moves(Desk(tuple(replace(_ghost(p), name=p.name) for p in named), config.desk.fixed), config, memory)
    while left.desk.things:
        loose = [t.name for t in left.desk.things if any(left.free(t.name, hand, leaving=True) for hand in memory.hands) and not left.on_it(t.name)]
        if not loose:
            return [*wrong, f"no hand could let go of any of {', '.join(repr(t.name) for t in left.desk.things)} with the others in place"]
        left = Moves(left.desk.without(*loose[:1]), config, memory)
    return wrong


def _top(shape: Solid) -> float:
    return shape.foot + shape.high
