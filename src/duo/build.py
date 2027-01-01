"""Build any drawing, by yourself: look, think, do one thing, look again.

    build(duo, shows.tower.drawing(duo.look(), duo.config))

This is the only runner there is for building jobs. A tower, a house, a tidy desk differ in their drawing and in nothing else.

While a move flies, the next one is already being thought out on the desk as it should be afterwards. The picture is taken as
soon as the hand is off the block. If it shows what was expected, the next move starts at once; if not, the plan is made again
from what is really there.
"""
from __future__ import annotations

import contextlib
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from duo import sketch
from duo.config import Config
from duo.errors import Bumped, Dropped, Missed, NotSeen, NoWay, OutOfReach
from duo.plan.moves import Move, Moves
from duo.plan.order import IN_PLACE, TURNED, Plan, adjust, arrange, standing
from duo.trust import SAME, STACK, Trust
from duo.world import NAMELESS, Change, Desk, Place, Solid, Thing, level_at, near

if TYPE_CHECKING:
    from duo.duo import Duo

FRESH = 1.5
"""seconds: after a longer time than this since the last picture somebody may have been there and be gone again, without anybody noticing"""
LOOKS = 6
"""how many times at the most the eyes are asked how high something lies"""
THINK, THINK_HARD = 2.0, 8.0
"""seconds: for a plan, and once more for a plan when the first try found none"""
PICTURE = "plan.png"
"""where a dry run draws its plan, in the folder for runs"""
GONE_WRONG = (Missed, Dropped, Bumped, NoWay, OutOfReach, NotSeen)
"""what can happen to a hand and is no reason to stop: look at what came of it and think again"""


@dataclass(frozen=True)
class Done:
    """One move that was made."""

    move: Move
    ok: bool
    off: float | None
    """mm between where it was meant to go and where the eyes have it; None = they couldn't see it"""
    seconds: float
    why: str = ""


@dataclass(frozen=True)
class Report:
    """How it went."""

    finished: bool
    """every place filled, by the eyes' word and not by the hand's: both arms were out of the way when they looked"""
    moves: tuple[Done, ...]
    plans: int
    """how many times it had to think anew"""
    seconds: float
    """wall clock, first look to last"""
    arm_seconds: float
    why: str = ""


def build(duo: Duo, goal: Sequence[Place], *, dry: bool = False, tries: int = 3, say: Callable[[str], None] = print,
          stacks: bool = False, partly: bool = False, again: Callable[[Desk], Sequence[Place]] | None = None) -> Report:
    """Until the desk looks like the drawing. dry=True: only say what would be done. Gives up, arms home and nothing in the jaws,
    when the same move has failed `tries` times or nothing it can do brings the desk nearer to the drawing.

    stacks = True: what stands in a stack may be used as well (see duo.trust). partly = True: when not all of it can be done, do
    what can; a house with one wall is of no use to anybody, a desk with one log lying about is. again = draws it anew, round a log that won't come:
    it may lie where another one was to go."""
    with ThreadPoolExecutor(1, "think ahead") as ahead:
        job = _Job(duo, goal, tries, say, ahead, Trust(duo.config, goal, stacks=stacks), partly, again)
        return job.only_say() if dry else job.run()


def drawn(draw: Callable[[Desk], list[Place]], seen: Desk, config: Config, *, stacks: bool = False) -> list[Place]:
    """This drawing for the desk as `trust.first_look` has it, somewhere beside whatever stands there. But when it stands there already, or as
    much of it that it counts as a stack, it is that one, and only what is missing has to be built. Raises NoWay when there is no place for
    it."""
    if not stacks and any(t.foot >= STACK for t in seen.things):
        with contextlib.suppress(NoWay):
            desk = Trust(config, stacks=True).of(seen)
            goal = draw(desk)
            if any(t.foot >= STACK and near(t, p, mm=2 * IN_PLACE, deg=TURNED, kind=config.kinds[p.kind]) for t in desk.things for p in goal):
                return goal
    return draw(Trust(config, stacks=stacks).of(seen))


def surprises(expected: Desk, seen: Desk, touched: Sequence[str]) -> list[Change]:
    """What in `seen` the plan can't live with. A block a few mm off where it was put isn't one: the next moves are aimed at where
    it really is."""
    moved = expected.changes(seen, mm=IN_PLACE, deg=TURNED)
    return [c for c in moved if c.name in touched] + [c for c in expected.changes(seen) if c.name not in touched]


def _nameless(desk: Desk) -> set[Solid]:
    """The boxes round what the eyes have no name for, a telephone or a hand that lies still: one may come and go between two looks."""
    return {s for s in desk.fixed if s.name.startswith(NAMELESS)}


def in_words(move: Move) -> str:
    """One move as a person would say it."""
    other = {"left": "right", "right": "left"}[move.hand]
    words = {"carry": f"{move.hand} hand: {move.thing}", "park": f"{move.hand} hand: {move.thing} out of the way",
             "across": f"{move.hand} hand passes {move.thing} across, the {other} one sets it down",
             "hook": f"{move.hand} hand hooks {move.thing} out, one finger behind it", "shove": f"{move.hand} hand pushes {move.thing} aside"}[move.kind]
    to = f" to {move.to.name}" if move.to.name and move.kind == "carry" else f" as {move.to.name}" if move.to.name else ""
    return words + to + (f" ({move.why})" if move.why not in ("", "its place", "out of the way") else "")


class _Job:
    """One drawing on its way to the desk."""

    def __init__(self, duo: Duo, goal: Sequence[Place], tries: int, say: Callable[[str], None], ahead: ThreadPoolExecutor, trust: Trust,
                 partly: bool, again: Callable[[Desk], Sequence[Place]] | None = None) -> None:
        self.duo, self.goal, self.tries, self.say, self.ahead, self.trust, self.partly = duo, tuple(goal), tries, say, ahead, trust, partly
        self.config, self.again = duo.config, again
        self.pushed_from: tuple[Place, ...] = ()
        """where the building was to stand before somebody pushed it along; () = nobody has"""
        self.drawing, self.had, self.left = self.goal, {}, set()
        """all of it, what there was at the first look, and who won't come: `goal` is without the places that nobody is there for any more"""
        self.done: list[Done] = []
        self.failed: Counter[tuple[str, str, str]] = Counter()
        self.wary: list[Move] = []
        """what went wrong, so that it is tried another way"""
        self.stands: dict[str, str] | None = None
        """place -> the block that has been found standing there"""
        self.plans = 0
        self.most = self.turns = 0
        """how many moves it may take, and how many times it has been about to make one"""
        self.no_way: list[Move] = []
        """what no hand can fly on the desk as it is now"""
        self.never: Counter[tuple[str, str]] = Counter()
        """(block, place) -> from how many spots no hand could fly it there. From `tries` of them, and it isn't tried again until another place is
        filled: else it would be carried to and fro, each time to one more spot from which it might go"""
        self.filled = 0
        """how many places were filled when that was last forgotten"""
        self.barred = 0
        """how many plans in a row began with a move that no hand can fly"""
        self.stuck = ""
        """why an arm can't come home, if it can't"""
        self.looked = 0.0
        """when the last look began, by this computer's clock"""
        self.sets_off, self.refused = 0.0, False
        """when the hand of the last move set off, by the arms' clock; and whether it was refused before that"""
        self.out: set[str] = set()
        """the hands that may be out over the desk: after a pass that went wrong either of them"""

    # ---- from the first look to the last
    def only_say(self) -> Report:
        """What would be done, in words and as a picture."""
        began, desk = time.perf_counter(), self._look()
        plan = self._think(desk)
        moves = self._worth_doing(plan) if self.partly else plan.moves
        lines = [f"{n}. {in_words(move)}, {move.seconds:.0f} s" + ("  (then look again)" if move.look else "") for n, move in enumerate(moves, 1)]
        if moves or plan.whole:
            lines.append(f"{sum(m.seconds for m in moves):.0f} s of arm time, thought out in {plan.thought:.1f} s")
        if not plan.whole:
            how = "Not all of it can" if self.partly and moves else "It can't"
            lines.append(f"{how} be done: {plan.stuck}")
        lines += [f"Left alone: {self.trust.words()}"] if self.trust.words() else []
        for line in lines:
            self.say(line)
        self.config.runs.mkdir(parents=True, exist_ok=True)
        sketch.draw(desk, self.config, self.goal, moves, lines, path=self.config.runs / PICTURE)
        self.say(f"As a picture: {self.config.runs / PICTURE}")
        return Report(plan.whole and not plan.moves, (), self.plans, time.perf_counter() - began, 0.0, plan.stuck)

    def run(self) -> Report:
        """Until nothing is left to do, and then once more with both arms out of the way: what the last hand hovered over nobody has seen yet, and
        it may have slipped. If it has, on it goes."""
        began, seen = time.perf_counter(), self._look()
        plan, why = self._think(seen), ""
        self.most = 4 * len(plan.moves) + 12      # moves that go wrong in ever new ways would otherwise go on for ever
        while self._worth_doing(plan) and not why:
            self.duo.ready()
            expected, plan, why = self._as_far_as_it_goes(seen, plan)
            why = self._home() or why
            seen = self._look()
            self._seen_at_last(seen)
            if not why and (surprises(expected, seen, [d.move.thing for d in self.done]) or plan.whole and len(self.stands) < len(self.goal)):
                self.say("   with the arms out of the way it looks different: think again")
                plan = self._think(seen)
        finished = not why and plan.whole and not self.left
        why = "" if finished else "; ".join(w for w in (why or plan.stuck, self.trust.words()) if w)
        self.say("It stands." if finished else f"That is as far as it goes: {why}" if self.partly and self.done else f"I give up: {why}")
        return Report(finished, tuple(self.done), self.plans, time.perf_counter() - began, sum(d.seconds for d in self.done), why)

    def _as_far_as_it_goes(self, seen: Desk, plan: Plan) -> tuple[Desk, Plan, str]:
        """One move after another. -> what was seen after the last one, the plan that is left then, and why it ended before its time"""
        why = ""
        while self._worth_doing(plan) and not why:
            self.turns += 1
            if self.turns > 3 * self.most:        # somebody is playing with the blocks, or the eyes say something else every time
                return seen, plan, f"{self.turns} looks, and what is on the desk never stays as it was"
            if not self._as_high_as_it_looks(seen.find(plan.moves[0].thing)):
                seen = self._look()
                plan = self._think(seen)
                continue
            if not self._nobody_reached_in():
                now = self._look()
                if surprises(seen, now, ()) or _nameless(seen) != _nameless(now):
                    self.say("   somebody has changed something: think again")
                    seen, plan = now, self._think(now)
                    continue
            move = self._one_that_flies(plan, seen)
            if move is None:
                plan, why = self._another_way(plan.moves[0], seen)
                continue
            expected = Moves(seen, self.config).after(move).desk
            self.barred, self.no_way = 0, []
            self.say(f"{len(self.done) + 1}. {in_words(move)}")
            guess = self.ahead.submit(arrange, expected, self.goal, self.config, think=THINK, wary=self._not_again(), settled=self.stands)
            seen, as_planned = self._do(move, seen, expected)
            plan, why = self._go_on(plan, guess, seen) if as_planned else self._start_over(move, guess, seen)
            if len(self.done) >= self.most:
                why = f"{self.most} moves, and it still isn't finished"
            why = self.stuck or why
        return seen, plan, why

    def _worth_doing(self, plan: Plan) -> tuple[Move, ...]:
        """All of a whole plan. Of one that doesn't lead to the end nothing, or, when a part is better than nothing, as far as the last thing
        that gets to its place."""
        if plan.whole:
            return plan.moves
        places = {p.name for p in self.goal} if self.partly else set()
        return plan.moves[:max((n for n, move in enumerate(plan.moves, 1) if move.to.name in places), default=0)]

    def _one_that_flies(self, plan: Plan, seen: Desk) -> Move | None:
        """The plan looks at both ends of a move, the hand at the whole way. So before a hand sets out its way is looked at here, and when it is
        barred the same is tried with every other hold. And nobody carries a block to a spot from which it doesn't get any farther: when it is to go
        on from there later, that way is looked at, too. None = there is none, and the next plan had better do without."""
        first, *rest = plan.moves
        move, bars = self._held_right(Moves(seen, self.config, wary=(*self.wary, *self.no_way)), first)
        self.no_way += bars
        if move is None:
            if any(bar.to == first.to for bar in bars):      # else the hand didn't even get to the block
                self._no_way_there(first)
            return None
        later = Moves(seen, self.config, wary=self.wary).after(move)
        for then in rest if first.kind in ("park", "across") else ():
            if then.thing == first.thing:
                if self._held_right(later, then)[0] is None:
                    self.no_way.append(replace(first, seconds=math.inf))
                    self._no_way_there(then)
                    return None
                break
            later = later.after(then)
        return move

    def _held_right(self, moves: Moves, move: Move) -> tuple[Move | None, list[Move]]:
        """This move with a hold that it can be flown with, None when there is none; and what can't. A pass across takes half a second and more to
        look up, and the hands do that themselves before they set off: see `_start_over`."""
        bars: list[Move] = []
        while move.kind in ("carry", "park") and (bar := moves.refused(move)) is not None:
            bars.append(bar)
            other = Moves(moves.desk, self.config, moves.memory, wary=(*self.wary, *self.no_way, *bars)).carry(move.thing, move.to)
            if other is None:
                return None, bars
            move = replace(other, kind=move.kind, why=move.why)
        return move, bars

    def _no_way_there(self, move: Move) -> None:
        self.never[move.thing, move.to.name] += bool(move.to.name)
        if self.never[move.thing, move.to.name] == self.tries:
            self.barred = 0

    def _not_again(self) -> tuple[Move, ...]:
        """What went wrong, and what can't be done, for the next plan."""
        never = (Move("carry", thing, "", place, None, math.inf) for thing, name in (pair for pair, n in self.never.items() if n >= self.tries)
                 for place in self.goal if place.name == name)
        return *self.wary, *self.no_way, *never

    def _another_way(self, move: Move, seen: Desk) -> tuple[Plan, str]:
        """No hand can fly this one. Nothing has been tried, so it is no failure; but when plan after plan ends like that, and nothing else gets
        done in between, that is the end."""
        self.barred += 1
        if self.barred >= self.tries and self.partly:
            return self._think(self._leave(move.thing)), ""
        if self.barred >= 4 * self.tries:
            return Plan((), {}, False, 0.0, 0.0), f"{in_words(move)}: neither hand finds a clear way for that"
        return self._think(seen), ""

    def _nobody_reached_in(self) -> bool:
        """Before every move: wait as long as somebody has a hand over the desk. -> True when nobody has been there since the last look, so that
        what was seen then still counts. Raises NotClear when the hand doesn't go away; the arms then hold still where they are. (In the simulator
        there are no hands.)"""
        fresh = time.perf_counter() - self.looked < FRESH or getattr(self.duo, "camera", None) is None
        return self.duo.body.clear() and fresh

    # ---- looking
    def _look(self) -> Desk:
        """What is there, as far as it may be believed."""
        self.looked = time.perf_counter()
        seen = self.duo.look()
        self._go_along(seen)
        desk = self.trust.of(seen)
        self._without_who_is_gone(desk)
        self.stands = standing(desk, self.goal, self.config, settled=self.stands)
        if len(self.stands) > self.filled:
            self.filled = len(self.stands)
            self.never.clear()
        return desk

    def _go_along(self, seen: Desk) -> None:
        """Has somebody pushed all that stands of a building along, and it stands as it stood? Then that is where the rest of it goes."""
        at, places = {t.name: t for t in seen.things}, {p.name: p for p in self.goal}
        off = np.array([(at[name].x - places[place].x, at[name].z - places[place].z) for place, name in (self.stands or {}).items() if name in at])
        if self.partly or len(off) < 2 or len(off) < len(self.stands) or not any(p.on for p in self.goal):
            return
        x, z = np.median(off, axis=0).tolist()
        if math.hypot(x, z) <= IN_PLACE or np.hypot(*(off - (x, z)).T).max() > IN_PLACE:
            return
        self.say(f"   all of it stands {math.hypot(x, z):.0f} mm from where it was drawn: so that is where the rest goes")
        self.trust.gone_along(self.stands.values(), x, z)
        self.pushed_from = self.pushed_from or self.goal
        self._draw(tuple(replace(p, x=p.x + x, z=p.z + z) for p in self.goal))

    def _draw(self, goal: Sequence[Place]) -> None:
        self.goal = self.drawing = self.trust.goal = tuple(goal)

    def _without_who_is_gone(self, desk: Desk) -> None:
        """When a part is better than nothing, what somebody has taken away or what won't come needs no place any more: as many empty ones go
        as there are of those, and rather one where a thing was to lie the way that one did. Who comes back gets his place back."""
        if not self.partly:
            return
        here = {t.name: t for t in self.duo.desk.things if t.name not in self.left}
        self.had = self.had or here
        filled, self.goal = standing(desk, self.drawing, self.config, settled=self.stands), self.drawing
        fewer = Counter(t.kind for t in self.had.values()) - Counter(t.kind for t in here.values())
        for t in (t for name, t in self.had.items() if name not in here):
            empty = [p for p in reversed(self.goal) if p.kind == t.kind and p.name not in filled]
            if fewer[t.kind] > 0 and empty:
                fewer[t.kind] -= 1
                needless = min(empty, key=lambda p: p.up != t.up)
                self.goal = tuple(p for p in self.goal if p is not needless)

    def _as_high_as_it_looks(self, thing: Thing) -> bool:
        """Before a hand goes to something raised that it hasn't set down itself: more looks, by eyes that aren't told how high it was
        before, until two of them say the same. False = it is higher or lower than the plan has it, or nobody can say: think again."""
        names = self.trust.unclear(thing)
        for n in range(LOOKS if names else 0):
            desk = self.duo.desk
            high = self.trust.told(names, self.duo.eyes.look(desk.without(*names), arms=self.duo.body.state()).desk)
            if high is not None:
                # The eyes keep to what they were told, so they have to be told this.
                self.duo.desk = replace(desk, things=tuple(replace(t, foot=high.get(t.name, t.foot)) for t in desk.things))
                return all(abs(high[t.name] - t.foot) < SAME for t in desk.things if t.name in high)
            if n == 0:                            # an arm may be in front of it
                self._home_with(self.out)
        if names:
            self.trust.doubt(thing)
            self.say(f"   {thing.name}: no two looks have it at the same height, so nobody touches it")
        return not names

    # ---- thinking
    def _think(self, desk: Desk) -> Plan:
        """A plan from scratch. Where none is found, once more and harder: it may only have been short of time."""
        self.plans += 1
        plan = arrange(desk, self.goal, self.config, think=THINK, wary=self._not_again(), settled=self.stands)
        if not plan.whole and self.pushed_from:   # nobody can finish it there: so back to where it was
            self._draw(self.pushed_from)
            self.pushed_from, self.stands = (), standing(desk, self.goal, self.config)
            return self._think(desk)
        if plan.cut_short and not self.partly:
            plan = arrange(desk, self.goal, self.config, think=THINK_HARD, wary=self._not_again(), settled=self.stands)
        return plan

    def _go_on(self, plan: Plan, guess: Future[Plan], seen: Desk) -> tuple[Plan, str]:
        """All is as it should be: what is left of the plan, or what has been thought out meanwhile if that is quicker, aimed at where
        everything really is."""
        self.failed.pop(self._same(plan.moves[0]), None)
        rest = adjust(replace(plan, moves=plan.moves[1:]), seen, self.goal, self.config, wary=self._not_again(), settled=self.stands)
        better = adjust(guess.result(), seen, self.goal, self.config, wary=self._not_again(), settled=self.stands)
        choice = min((p for p in (rest, better) if p is not None), key=lambda p: p.seconds, default=None)
        return choice or self._think(seen), ""

    def _start_over(self, move: Move, guess: Future[Plan], seen: Desk) -> tuple[Plan, str]:
        """Something is not as it should be. Another plan, unless the same thing has gone wrong too often."""
        last = self.done[-1]
        if last.ok:
            self.failed.pop(self._same(move), None)                                # three times in a row, and not in the whole job
        elif move.kind == "across" and self.refused and self.never[move.thing, move.to.name] < self.tries:
            self.no_way.append(replace(move, seconds=math.inf))                    # the hands have found no way, and nothing has moved
            self._no_way_there(move)
        else:
            self.failed[self._same(move)] += 1
            if move.kind != "across" or not last.seconds or self.failed[self._same(move)] > 1:
                self.wary.append(move)            # (a pass that went wrong in the air once may well go right the next time)
            if self.failed[self._same(move)] >= self.tries and self.partly:       # the others can be tidied all the same
                seen = self._leave(move.thing)
            elif self.failed[self._same(move)] >= self.tries:
                guess.result()
                return Plan((), {}, False, 0.0, 0.0), f"{in_words(move)}: tried {self.tries} times. The last time {last.why}"
        guess.result()                            # (it was made for a desk that isn't so: of no use, but the thinking has to be over)
        return self._think(seen), ""

    def _leave(self, name: str) -> Desk:
        """Nobody touches this one again. -> the desk as a plan has to see it then"""
        self.barred = 0
        self.say(f"   {name} is left where it is")
        self.trust.leave(name)
        self.left.add(name)
        desk = self.trust.of(self.duo.desk)
        if self.again is not None:
            self._draw(self.again(desk))
            self.had, self.stands = {t.name: t for t in self.duo.desk.things if t.name not in self.left}, standing(desk, self.goal, self.config)
            self.never.clear()
        self._without_who_is_gone(desk)
        return desk

    def _same(self, move: Move) -> tuple[str, str, str]:
        return move.kind, move.thing, move.to.name

    # ---- doing
    def _do(self, move: Move, seen: Desk, expected: Desk) -> tuple[Desk, bool]:
        """Make this move and look. -> what is there now, and is it as it should be?"""
        began, why, self.refused = self.duo.body.state().t, "", False
        try:
            self._fly(move, seen)
            if move.hold is not None:             # of a push nobody can say exactly where it ends
                self.trust.laid(move.thing, move.to)
        except GONE_WRONG as wrong:
            why = str(wrong)
            self.refused = isinstance(wrong, (NoWay, OutOfReach)) and self.duo.body.state().t == self.sets_off
            if isinstance(wrong, Missed) and not wrong.in_the_air:
                self.trust.missed(seen.find(move.thing))
            self._put_down(move, seen, only_back=isinstance(wrong, NotSeen))
        took = self.duo.body.state().t - began
        now = self._look()
        self.duo.body.look_first()                # somebody may have reached in meanwhile: no next move, and no way home, without asking
        odd = surprises(expected, now, [move.thing])
        if move.hold is None and not why and move.thing not in {c.name for c in surprises(seen, now, [move.thing])}:
            why = "it hasn't moved"
        for change in odd:
            if change.name != move.thing:
                self.say(f"   {change.name} {change.what}" + (f" by {change.mm:.0f} mm" if change.what == "moved" else ""))
            elif not why and not move.look:
                why = {"gone": "it is nowhere to be seen", "moved": f"it is {change.mm:.0f} mm from where it should be"}.get(change.what, f"it {change.what}")
        if why:
            self.say(f"   {why}")
        self.done.append(Done(move, not why, self._off(move, now), took, why))
        came_down = move.look and any(t.tilt for t in seen.things)               # something that leant is now wherever it is
        return now, not why and not odd and not came_down

    def _fly(self, move: Move, seen: Desk) -> None:
        """One move, as orders to the hands."""
        duo, thing = self.duo, seen.find(move.thing)
        self._home_with(self.out - {move.hand})
        self.sets_off = duo.body.state().t
        hand = duo.hand(move.hand)
        self.out.add(move.hand)
        if move.kind == "hook":
            self._order(hand.hook, thing, math.hypot(move.to.x - thing.x, move.to.z - thing.z))
        elif move.kind == "shove":
            self._order(hand.shove, thing, move.to)
        else:
            thing = level_at(self.config.kinds[thing.kind], thing, move.hold.along)
            if move.kind == "across":
                self.out = {"left", "right"}
                self._order(duo.pass_across, thing, move.to, giver=move.hand)
                self.out = {"left", "right"} - {move.hand}
            else:
                self._order(hand.pick, thing, hold=move.hold)
                self._still_carried(move, seen)
                self._order(hand.place, move.to)

    def _home_with(self, hands: set[str]) -> None:
        for name in sorted(hands):
            self.duo.hand(name).home()
        self.out = self.out - hands

    def _still_carried(self, move: Move, seen: Desk) -> None:
        """Was an arm in front of what this one is to lie on, in the last look? Now it is elsewhere: a look before anything is laid on top.
        Raises NotSeen when it isn't where it should be."""
        under = {(self.stands or {}).get(name) for name in move.to.on} & set(self.duo.unseen)
        if under:
            for change in surprises(seen, self._look(), sorted(under)):
                if change.name in under:
                    raise NotSeen(f"{change.name}, which it was to lie on, isn't as it was: {change.what}")

    def _order(self, what: Callable[..., object], *how: object, **more: object) -> None:
        """The loop flies no ride that leaves the joints' ranges, and says so with a ValueError before anything has moved. For a plan that is one
        more way that there isn't."""
        try:
            what(*how, **more)
        except ValueError as refused:
            if any(self.duo.body.state().flying.values()):
                raise
            raise NoWay(f"the loop refuses that way: {refused}") from refused

    def _put_down(self, move: Move, seen: Desk, *, only_back: bool = False) -> None:
        """A hand that still holds the block after something went wrong: to where it was going after all (unless only_back), or back to where it
        was, or wherever there is room."""
        was, hands = seen.find(move.thing), [self.duo.hand(name) for name in ("left", "right")]
        back = Place(was.x, was.z, was.yaw, was.foot, was.up, was.kind)
        for hand in hands:
            for to in (move.to, back)[only_back:] if hand.held is not None else ():
                try:
                    self._order(hand.place, to)
                    break
                except GONE_WRONG:
                    if hand.held is None:
                        break
        if any(hand.held is not None for hand in hands):
            if not self._home():                  # on the way there it puts down what it still holds
                self.duo.ready()

    def _home(self) -> str:
        """Both arms folded up. That somebody has brushed against one is no reason to leave it out there: once more. -> why it still is"""
        for _ in range(2):
            try:
                self._order(self.duo.home)
                self.out, self.stuck = set(), ""
                break
            except GONE_WRONG as wrong:
                self.stuck = f"not both arms are home: {wrong}"
                self.say(f"   {wrong}")
        return self.stuck

    def _seen_at_last(self, now: Desk) -> None:
        """How far off those are that an arm was in front of right after they were set down."""
        for n in {d.move.thing: n for n, d in enumerate(self.done)}.values():
            if self.done[n].off is None:
                self.done[n] = replace(self.done[n], off=self._off(self.done[n].move, now))

    def _off(self, move: Move, now: Desk) -> float | None:
        thing: Thing | None = next((t for t in now.things if t.name == move.thing and t.name not in self.duo.unseen), None)
        return None if thing is None else math.hypot(thing.x - move.to.x, thing.z - move.to.z)
