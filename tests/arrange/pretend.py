"""Two hands and a pair of eyes that aren't there: the same calls as duo.duo.Duo, and things happen on a Desk.

They are about as good as real ones on a bad day. What is set down lands a few mm off. One grab in ten closes on nothing. Sometimes a log
slides farther than it was pushed, or a neighbour gets a nudge, or what was carried is dropped. And what a hand can't do, it can't do here
either: whoever asks for it gets a NotPossible, and the test fails."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np

from duo.config import Config
from duo.errors import Bumped, Dropped, Missed, NoWay
from duo.world import Desk, Place, Thing, put

from .replay import NotPossible, carried, cloud, inside, no_finger_in_anybody, nothing_over_it, size, top


@dataclass
class Luck:
    """How clumsy they are."""

    mm: float = 3.0
    """how far off a block usually lands"""
    deg: float = 1.5
    eyes: float = 1.0
    """mm"""
    misses: float = 0.1
    drops: float = 0.02
    nudges: float = 0.1
    """how often a neighbour gets a push when a hand comes down close beside him"""
    blind: float = 0.0
    """how often the eyes overlook a block"""
    wrong_heights: float = 0.0
    """for how many of the logs that lie on something the eyes guess the height, and guess wrong; until they are told how high it is"""


@dataclass(frozen=True)
class Landing:
    """As in duo.hand."""

    thing: Thing
    seconds: float


@dataclass(frozen=True)
class Caught:
    """As in duo.duo."""

    ok: bool
    thing: str
    moved: tuple[str, ...]
    seconds: float


@dataclass
class Claw:
    """What is in the jaws: the block as it was, and how it is held."""

    name: str
    was: Thing
    hold: object

    def claw_for(self, place: Place) -> list:
        """It may be set down turned by no more than 40 degrees against how it was caught."""
        return [self] if abs(math.sin(place.yaw - self.was.yaw)) < 0.65 else []


class PretendHand:
    def __init__(self, duo: PretendDuo, name: str) -> None:
        self.duo, self.name, self.held, self.folded = duo, name, None, True

    def pick(self, thing: Thing, *, hold=None) -> Claw:
        duo, real = self.duo, self.duo.real(thing.name)
        self._out(2.3)
        if self.held is not None:
            raise NotPossible(f"the {self.name} hand picks up {thing.name} and still holds {self.held.name}")
        if hold is not None and (math.hypot(real.x - thing.x, real.z - thing.z) > 8 or abs(real.foot - thing.foot) > 8 + 20 * bool(real.tilt)
                                 or duo.by_chance(duo.luck.misses)):
            raise Missed(f"the {self.name} jaws closed to 1 mm where {thing.name} should have been")
        duo.nothing_on(real)
        if hold is not None:
            duo.fingers_fit(self.name, real, hold)
        duo.nudge_somebody(real)
        duo.take_away(real)
        self.held = Claw(real.name, real, hold)
        return self.held

    def place(self, where: Place) -> Landing:
        duo, held = self.duo, self.held
        self._out(2.4)
        if held is None:
            raise NotPossible(f"the {self.name} hand sets something down and holds nothing")
        if duo.by_chance(duo.luck.drops):
            self.held = None
            duo.drop(held.was, where)
            raise Dropped(f"{held.name} slipped out of the {self.name} hand on the way")
        there = duo.land(held.was, where)
        deep = duo.deep_in_somebody(there)
        if deep > 4:                              # it met somebody on the way down, and goes back to where it was
            self.held = None
            duo.things.append(duo.settled(held.was))
            raise Bumped(f"the {self.name} arm met something with its wrist on the way with {held.name}, and took it back", self.name, "wrist")
        self.held = None
        duo.things.append(duo.settled(there))
        return Landing(there, 2.4)

    def hook(self, thing: Thing, mm: float) -> Thing:
        real = self.duo.real(thing.name)
        x, _, z = self.duo.config.arm(self.name).base.to_desk((0.0, 0.0, 30.4))
        toward = math.cos(real.yaw) * (x - real.x) + math.sin(real.yaw) * (z - real.z)
        way = real.yaw if toward > 0 else real.yaw + math.pi
        return self._push(real, real.x + mm * math.cos(way), real.z + mm * math.sin(way), 5.0)

    def shove(self, thing: Thing, to: Place) -> Thing:
        real = self.duo.real(thing.name)
        return self._push(real, real.x + to.x - thing.x, real.z + to.z - thing.z, 4.5)

    def _push(self, real: Thing, x: float, z: float, seconds: float) -> Thing:
        duo = self.duo
        self._out(seconds)
        duo.nothing_on(real)
        far, turn = duo.random.normal(1.0, 0.08), duo.random.normal(0, math.radians(6))
        for k in np.linspace(1.0, 0.1, 10):       # it stops when it meets somebody
            there = replace(real, x=real.x + k * far * (x - real.x), z=real.z + k * far * (z - real.z), yaw=real.yaw + k * turn)
            if duo.deep_in_somebody(there, but=real.name) <= duo.deep_in_somebody(real, but=real.name) + 2.0:
                break
        duo.take_away(real)
        duo.things.append(duo.settled(there))
        return there

    def home(self) -> None:
        if self.held is not None:
            raise ValueError("put it down first")
        if not self.folded:
            self.duo.clock += 1.5
        self.folded = True

    def _out(self, seconds: float) -> None:
        if not self.duo.awake:
            raise NotPossible("the arms are limp: nobody has woken them")
        self.duo.clock += seconds
        self.folded = False
        other = self.duo.left if self.name == "right" else self.duo.right
        if not other.folded and self.held is None:
            raise NotPossible("both arms are out over the desk, and nobody keeps them apart")


class PretendEyes:
    """Same calls as duo.eyes.look.Eyes."""

    def __init__(self, duo: PretendDuo) -> None:
        self.duo = duo

    def look(self, before: Desk | None = None, *, arms=None, frames: int = 3, after: float | None = None) -> SimpleNamespace:
        """A mm or so off. Of a raised log they often guess the height, unless they know it from before."""
        duo, seen, told = self.duo, [], {t.name: t for t in before.things} if before else {}
        for t in duo.things:
            if duo.by_chance(duo.luck.blind):
                continue
            dx, dz, turn = duo.random.normal(0, 0.7, 3)
            was = told.get(t.name)
            foot = t.foot
            if was is not None and math.hypot(was.x - t.x, was.z - t.z, was.foot - t.foot) < 16:      # else the picture says otherwise
                foot = was.foot
            elif t.foot > 1 and duo.by_chance(duo.luck.wrong_heights):
                foot = float(duo.random.choice([h for h in (0.0, 15.0, 25.0, 30.0) if abs(h - t.foot) > 4]))
            seen.append(replace(t, x=t.x + duo.luck.eyes * dx, z=t.z + duo.luck.eyes * dz, yaw=t.yaw + math.radians(turn), foot=foot))
        return SimpleNamespace(desk=Desk(tuple(sorted(seen, key=lambda t: t.name)), duo.fixed, duo.clock), frames=(), hidden=(), doubts=())


class PretendDuo:
    """A Duo whose desk is a list of things."""

    def __init__(self, desk: Desk, config: Config, *, luck: Luck | None = None, seed: int = 0) -> None:
        self.config, self.luck, self.random = config, luck or Luck(), np.random.default_rng(seed)
        self.things, self.fixed, self.clock = list(desk.things), desk.fixed, 0.0
        self.left, self.right = PretendHand(self, "left"), PretendHand(self, "right")
        home, still = {name: arm.home for name, arm in config.arms.items()}, {"left": 20.0, "right": 20.0}
        self.body = SimpleNamespace(look_first=lambda: None, clear=lambda: True, state=lambda: SimpleNamespace(
            t=self.clock, flying={"left": "", "right": ""}, q=home, jaws=still, jaws_goal=still, awake={"left": self.awake, "right": self.awake}))
        self.eyes, self.was_ready, self.events, self.pushes = PretendEyes(self), False, [], []
        self.desk = Desk()

    def hand(self, name: str) -> PretendHand:
        return {"left": self.left, "right": self.right}[name]

    def ready(self) -> None:
        self.was_ready = self.awake = True

    def look(self) -> Desk:
        found = self.eyes.look(self.desk)
        self.desk, self.unseen = found.desk, found.hidden
        return self.desk

    def pass_across(self, thing: Thing, to: Place, *, giver: str | None = None) -> Landing:
        taker = self.hand({"left": "right", "right": "left"}[giver])
        self.hand(giver).pick(thing)
        held, self.hand(giver).held = self.hand(giver).held, None
        self.hand(giver).home()
        self.clock += 2.4
        if self.by_chance(self.luck.misses / 2):
            self.things.append(self.settled(held.was))
            raise Missed(f"the {taker.name} jaws closed on nothing in the air; {thing.name} is back where it was", in_the_air=True)
        taker.held = replace(held, was=held.was)
        taker.folded = False
        return taker.place(to)

    def push_and_catch(self, cue: Thing, star: Thing, *, by: float | None = None) -> Caught:
        """What the old films show: with too little wall under its end the push takes the tower along; and now and then the catch closes on
        nothing, and the log stays where it was pushed to. Afterwards both hands are clear of the tower, each with its log."""
        way = 1.0 if star.x > cue.x else -1.0
        pusher, catcher = (self.left, self.right) if way > 0 else (self.right, self.left)
        if not pusher.folded or not catcher.folded or not self.awake:
            raise NotPossible("a push and a catch begin with both arms folded, and awake")
        stick, real, was = self.real(cue.name), self.real(star.name), self.truth()
        if max(math.hypot(a.x - b.x, a.z - b.z) for a, b in ((cue, stick), (star, real))) > 8:
            raise NotPossible("the cue or the one to be pushed isn't where it was said to be")
        self.nothing_on(stick)
        outer = np.array([[stick.x - way * 26.0, stick.z + side * u] for side in (1, -1) for u in (16.0, 22.0)])
        barred = frozenset(o.name for o in self.things if o.name != cue.name and inside(self.config, o, outer, 1.0).any())
        if barred:
            raise NoWay(f"the {pusher.name} hand has no room there: {', '.join(barred)} in the way", barred)
        self.take_away(stick)
        pusher.held = Claw(cue.name, stick, None)
        self.clock, pusher.folded, catcher.folded = self.clock + 6.0, False, False
        pushed = replace(real, x=real.x + way * by + self.random.normal(0, 0.7))
        wall = max((o for o in self.things if o.foot < 1 and o.up == "edge" and abs(o.z - real.z) < 30), key=lambda o: way * o.x if abs(o.x - real.x) < 60 else -1e3)
        self.pushes.append((way * by, way * (real.x - wall.x) + 45.0))
        self.things[self.things.index(real)] = pushed
        if self.pushes[-1][1] < 6.0 or not carried(self.config, pushed, [o for o in self.things if o.name != real.name], 0.0):
            self.events.append("the push took the tower along")
            for t in [t for t in self.things if t.foot > 1 and math.hypot(t.x - real.x, t.z - real.z) < 90]:
                self.things.remove(t)
                self.things.append(self._beside(replace(t, foot=0.0)))
        elif not self.by_chance(self.luck.misses):
            self.things.remove(pushed)
            catcher.held = Claw(star.name, pushed, None)
        moved = tuple(c.name for c in was.changes(self.truth()) if c.name not in (cue.name, star.name))
        return Caught(catcher.held is not None, star.name, moved, 6.0)

    def home(self, **how: bool) -> None:
        for hand in (self.left, self.right):
            if hand.held is not None:             # as the real one: first somewhere where there is room
                self.things.append(self._beside(replace(hand.held.was, foot=0.0, tilt=0.0, tilt_to=0.0)))
                hand.held = None
            hand.home()
        self.awake = False

    def close(self) -> None:
        self.closed = True

    closed = awake = False
    unseen = ()

    # ---- what really happens
    def truth(self) -> Desk:
        return Desk(tuple(sorted(self.things, key=lambda t: t.name)), self.fixed, self.clock)

    def real(self, name: str) -> Thing:
        return next(t for t in self.things if t.name == name)

    def by_chance(self, share: float) -> bool:
        return bool(self.random.random() < share)

    def take_away(self, t: Thing) -> None:
        """What leant on it, or lay on it with one end, comes down."""
        self.things.remove(t)
        self.things = [self.settled(o) if o.tilt and math.hypot(o.x - t.x, o.z - t.z) < 80 else o for o in self.things]

    def nothing_on(self, real: Thing) -> None:
        """Whoever takes something from under something else has made a bad plan, and no bad luck is an excuse."""
        if not real.tilt:
            nothing_over_it(self.config, real, [o for o in self.things if o.name != real.name and not o.tilt], f"{real.name} is taken")

    def fingers_fit(self, hand: str, real: Thing, hold) -> None:
        """Where the eyes were a little off, or somebody has been nudged, a finger may come down on a neighbour. Then the hand feels it."""
        try:
            no_finger_in_anybody(self.config, real, hold, [o for o in self.things if o.name != real.name], self.fixed, "")
        except NotPossible as why:
            self.events.append(f"bump beside {real.name}")
            raise Bumped(f"the {hand} arm met something with its lift on the way to {real.name}", hand, "lift") from why

    def land(self, t: Thing, where: Place) -> Thing:
        """About where it was to go."""
        dx, dz = self.random.normal(0, self.luck.mm / 1.25, 2)
        there = put(t, where)
        return replace(there, x=where.x + dx, z=where.z + dz, yaw=where.yaw + math.radians(self.random.normal(0, self.luck.deg)))

    def deep_in_somebody(self, t: Thing, but: str = "") -> float:
        """By how many mm it would be inside of another block or of something fixed, at its own level."""
        p, high, deep = cloud(self.config, t), t.foot + size(self.config, t)[2], 0.0
        for o in self.things:
            if o.name not in (t.name, but) and o.foot + 2 < high and float(top(self.config, o)) > t.foot + 2:
                deep = max([deep, *(mm for mm in (1.0, 2.0, 3.0, 4.0, 5.0, 7.0) if inside(self.config, o, p, mm).any())])
        return deep

    def settled(self, t: Thing) -> Thing:
        """Where it comes to rest when it is let go of here: on what is under it if that carries it, else down beside it."""
        level = replace(t, tilt=0.0, tilt_to=0.0)
        if t.tilt:                                # one end was up: it comes down onto whatever level thing is under it, or the desk
            under = [float(top(self.config, o)) for o in self.things
                     if o.name != t.name and not o.tilt and o.foot < 1 and inside(self.config, o, cloud(self.config, level), 8.0).any()]
            level = replace(level, foot=max(under, default=0.0))
        others = [o for o in self.things if o.name != t.name]
        if carried(self.config, level, others, 0.0):
            return level
        self.events.append(f"{t.name} fell")
        return self._beside(replace(level, foot=0.0, up="flat" if level.up == "end" else level.up))

    def drop(self, was: Thing, where: Place) -> None:
        self.events.append(f"{was.name} was dropped")
        self.things.append(self._beside(replace(was, x=(was.x + where.x) / 2, z=(was.z + where.z) / 2, foot=0.0, tilt=0.0, tilt_to=0.0)))

    def _beside(self, t: Thing) -> Thing:
        """The nearest spot on the desk where it fits."""
        for far in range(0, 400, 12):
            for way in self.random.uniform(0, 2 * math.pi, 10):
                there = replace(t, x=t.x + far * math.cos(way), z=t.z + far * math.sin(way))
                if self.deep_in_somebody(there) < 1 and self._on_open_desk(there):
                    return there
        raise RuntimeError("there is no room left on this desk")

    def _on_open_desk(self, t: Thing) -> bool:
        p = cloud(self.config, t)
        return t.z < -5 and all(np.hypot(p[:, 0] - f.x, p[:, 1] - f.z).min() > f.long / 2 + 5 for f in self.fixed)

    def nudge_somebody(self, t: Thing) -> None:
        if not self.by_chance(self.luck.nudges):
            return
        near = [o for o in self.things if o.name != t.name and o.foot < 1 and not o.tilt and math.hypot(o.x - t.x, o.z - t.z) < 60
                and not any(q.foot > 1 and math.hypot(q.x - o.x, q.z - o.z) < 60 for q in self.things)]
        if near:
            o = near[int(self.random.integers(len(near)))]
            way = math.atan2(o.z - t.z, o.x - t.x)
            pushed = replace(o, x=o.x + 9 * math.cos(way), z=o.z + 9 * math.sin(way), yaw=o.yaw + math.radians(self.random.normal(0, 5)))
            if self.deep_in_somebody(pushed) < 1:
                self.events.append(f"{o.name} got a nudge")
                self.things[self.things.index(o)] = pushed
