"""One hand: pick this up, put it there.

    left = duo.left
    left.pick(desk.find("cube 1"))
    left.place(Place(x=-60, z=-190, yaw=0))

Each of these looks up the way with plan/, flies it with motion, and tells the truth about how it went: `pick` raises Missed when
the jaws closed on nothing, `place` says where the block is believed to be. It doesn't look afterwards: `duo.build` or whoever
called does that, because one look can serve several moves.

Ways are planned on `hand.desk`, the desk as both hands know it: Duo sets it after every look, and a hand works in what it has
done itself.

For shows that want both hands busy at once, `plan_pick` and `plan_place` think without moving and `fly` moves without waiting.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import count
from math import atan2, cos, degrees, hypot, pi, radians, sin

import numpy as np

from duo.config import ArmConfig, Config
from duo.errors import Bumped, Dropped, DuoError, Missed, NotSeen, NoWay, OutOfReach
from duo.grip import BITE, Grip, Held, Hold, Several, beside, by_its_ends, ease, fingers, grip, opening, roll_inside, side_by_side, tilt_for
from duo.kinematics import AXLE, JOINTS, fk, heading, ik, inside
from duo.motion import Body, Gate, Outcome, Ride, Ticket, Until, wrong_with
from duo.pacing import DT, pace
from duo.pilot import NEAR
from duo.plan.claws import BY_THE_ENDS
from duo.plan.ends import BACK_OFF, BESIDE, ROCKS, comes_down, let_go, set_downs, way_out
from duo.plan.room import CLEAR, Room, desk_for, from_the_edge
from duo.plan.routes import MOST_LEAN, Also, Way, climb, home, out_of_reach, reached, route, timed
from duo.shape import PARTS, frames, lowest_tips, skin
from duo.world import Desk, Kind, Place, Solid, Thing, corners, height, outline, put, rests, solid

# ---- coming down round a block, and closing on it
OPENS = 2.0
"""mm of air on every side that the jaws need before they open on the way"""
CLOSES_IN = 0.04
"""seconds the finger takes for every mm over to the block. Any brisker, and it overshoots and bats the block away"""
RESTS_ON = 3.0
"""mm: what a block is set down on has its top this near to the block's underside"""
RESTS = 0.2
"""seconds the hand may take, at the most, to come to rest before the jaws close: they take hold of a block that lies still, and if the
hand still swings, it holds it somewhere else than it believes"""
LIFT = 20.0
"""mm a block is lifted when it has been taken"""
JAWS_LATE = 7
"""ticks by which the jaws answer late, so much earlier they are told"""
SHUTS = 0.7
"""seconds the jaws are given to close at the most"""
GINGERLY = 0.25
"""a block that can only be squeezed lightly is carried with so much more than that share of the arm's speed: faster, and it slides"""
LOWEST, FEELING = 2.0, 25.0
"""mm over the desk, and mm/s: how far down and how fast a hand goes that feels for something to stand on"""
# ---- pushing it, or drawing it with one finger: the same numbers as in plan.claws, which looks whether there is room
BEHIND, PUSHING = 6.0, 70.0
"""mm from the block where the claw comes down; and mm/s, how fast it pushes"""
PUSH_TIPS, HOOK_OPEN = (4.5, 14.0), 100.0
"""mm over its underside that the fingertips go: low, or over something low; and mm the jaws are open for a hook, the thumb up out of the way"""
MIDDLE = -6.0
"""where the middle of the closed claw is, mm from the tool point along the line the jaws close on"""
UPRIGHT_TO, LEAN_MOST = 262.0, 0.3
"""mm from the pan axle that a claw reaches straight down; and how far it may lean to get farther, rad. High up it has to lean more"""
SLIDES = range(4, 60, 4)
"""mm that a block may be pushed to its place on top of something, when the hand that brings it doesn't get that far: tried in turn"""
TIPPED = radians(7.0)
"""a claw that has to be tipped over farther than this sideways can't take just anything that it reaches"""
OTHERWISE = 9.0
"""mm: jaws that close on something this much narrower than it should be have slipped off it, or hold only a part of it"""
# ---- letting go of it
THUMB_FIRST = 4.0
"""mm the thumb has opened before the finger moves at all, or the finger drags the block along"""
TALL, SOFTLY = 45.0, 6
"""a block this high, mm, is held without any squeeze for so many ticks before the jaws open: the thumb would drag its near side down as
it goes, and the block would rock and slide off"""
ASKEW = 0.15
"""seconds that it is worth to put a block down level: for every mm of height and every rad that it comes down crooked"""
NEVER, PER_MM = 10.0, 0.05
"""as many seconds as a hold is worth with which the block can't be put down where it has to go; and for every mm that it would have to be pushed
from where it can"""
PRESSES = 0.2
"""seconds that it takes to press a block level"""
OVER_IT = 8.0
"""mm the fingertips are over a block when its put-down is finished"""
# ---- how exactly a ride has to end before the next one begins, rad
ROUGHLY = np.radians([0.62, 0.62, 0.70, 0.70, 1.23])
EXACTLY = np.radians([0.22, 0.22, 0.26, 0.26, 0.70])
A_FEW_CM = 40.0
"""mm that a hand backs off from something it has touched"""
COMES_TO_REST = 0.4
"""seconds an arm gets at the most, after it was stopped, to swing back to where it holds: 4 to 7 degrees in the simulator"""
AHEAD = radians(0.5)
"""a joint this far ahead of its plan, and not behind it, wasn't held up by anything"""
NEARLY_DOWN = 16
"""a bump within so many rows of the end of a put-down is the desk coming up to meet it"""
SET_OFF = 12
"""rows into a lift: jaws that squeeze something without getting hold of it push the arm a degree or two aside. That is no bump"""
EVERY_JOB = count(1)
"""numbers for the names of rides: no two jobs may have the same"""


@dataclass(frozen=True)
class Job:
    """Something one hand is about to do: its rides in order, ready to fly."""

    what: str
    """"pick", "place", "hook", "shove", "home" """
    arm: str
    rides: tuple[Ride, ...]
    thing: str = ""
    hold: Hold | None = None
    ends: np.ndarray | None = None
    """(5,) where the arm will be afterwards: the next job can be planned from there while this one still flies"""
    seconds: float = 0.0
    held: Held | None = None
    """for a pick, what will be in the jaws; for a place, what is"""
    to: Place | None = None
    """for a place, a hook or a shove: where the block should end up"""


@dataclass(frozen=True)
class Landing:
    """Where a block was let go of."""

    thing: Thing
    """as believed, before anybody has looked"""
    seconds: float


class Table:
    """The desk as both hands know it: one for the two of them."""

    def __init__(self, desk: Desk) -> None:
        self.desk = desk


class Hand:
    """The left or the right arm, with its jaws."""

    def __init__(self, arm: ArmConfig, body: Body, config: Config, *, table: Table | None = None) -> None:
        """`table` = what the other hand has, so that what one does is known to both."""
        self.arm, self.body, self.config = arm, body, config
        self.name = arm.name
        self._held: Held | None = None
        self.other: Hand | None = None
        """the other hand: kept clear of as it stands when a way is thought out"""
        self._table = table or Table(Desk(fixed=config.desk.fixed, kinds=tuple(config.kinds.values())))
        self._took: tuple[Thing, np.ndarray] | None = None
        """the held block as it lay, and the joints it was taken with: where it goes back to after a bump"""
        self._planned: Job | None = None
        """the last job that was thought out: the next one may begin where it ends"""
        self.flown: Job | None = None
        """the job that was begun and isn't over, as far as anybody has noted: what this hand was at when somebody said stop"""

    @property
    def desk(self) -> Desk:
        """what to keep clear of; the same for both hands"""
        return self._table.desk

    @desk.setter
    def desk(self, desk: Desk) -> None:
        self._table.desk = desk

    @property
    def held(self) -> Held | None:
        """what is in the jaws now"""
        return self._held

    @held.setter
    def held(self, held: Held | None) -> None:
        """Whatever it held before has nothing to do with this one, least of all the place where that one lay: see `took`."""
        self._held, self._took = held, None

    @property
    def q(self) -> np.ndarray:
        """(5,) where the arm is now, rad."""
        return self.body.state().q[self.name]

    @property
    def rest(self) -> np.ndarray:
        """(5,) where the arm means to stand, rad: there its next ride begins. Right after a stop it may still swing some degrees past it."""
        return self.body.state().rest[self.name]

    @property
    def squeezes(self) -> bool:
        """Is there something in the jaws, whatever `held` says? A run that ended badly may have left it there."""
        state = self.body.state()
        width, told = state.jaws[self.name], state.jaws_goal[self.name]
        return width - told > 2.0 and width > self.arm.jaws.empty + 1.0

    # ---- think, then move
    def pick(self, thing: Thing | Sequence[Thing], *, hold: Hold | None = None, to: Place | None = None) -> Held:
        """Go there, come down round it, close, feel that it's there, lift it 20 mm. `to` = where it goes afterwards: then it is taken so that
        it can also be set down there, and comes down level. Several flat blocks of one kind that lie side by side are taken in one grab, squeezed
        together; `to` is then for the middle of them all. Raises Missed (jaws open again, hand just above it), Bumped (backed off the way it
        came), NoWay, OutOfReach."""
        self._do(self._thought_out(lambda: self.plan_pick(thing, hold=hold, to=to)))
        return self.held

    def place(self, where: Place) -> Landing:
        """Carry what it holds to there and let go: down until it stands, ease the joints, thumb first, finger back, up. If it
        bumps into something on the way, it takes the block back to where it got it and raises Bumped. Raises Dropped when the
        jaws came empty."""
        held = self._holding()
        seconds = self._do(self._thought_out(lambda: self.plan_place(where)))
        return Landing(put(Thing(held.kind.name, held.name, 0, 0, 0), where), seconds)

    def slide_in(self, where: Place) -> Landing:
        """`place`; and when the hand doesn't get that far with what it holds, or its finger has no room there: as near as does, and from there the
        closed claw pushes it away from the arm to its place, against whatever lies there. For the top of a high tower, far out. Nobody can
        say exactly where a push ends, so look. Raises as `place` and `shove` do, and OutOfReach or NoWay before anything has moved."""
        try:
            return self.place(where)
        except (NoWay, OutOfReach) as no:
            why, held = no, self._holding()
        if held.parts:
            raise why
        kinds = {**self.config.kinds, **{k.name: k for k in self.desk.kinds}}
        under = [solid(kinds[t.kind], t) for t in self.desk.things]
        for mm, near, way in self._on_the_way(replace(where, kind=held.kind.name)):
            if near.foot > 1.0 and not rests(solid(held.kind, near), [s for s in under if abs(s.foot + s.high - near.foot) < RESTS_ON]):
                continue
            it = put(Thing(held.kind.name, held.name, 0, 0, 0), near)
            try:
                job = self.plan_place(near)
                self._plan_push("shove", it, way, mm, desk=replace(self.desk, things=(*self.desk.things, it)), start=job.ends)
            except (NoWay, OutOfReach):
                continue
            there = self.place(near)
            began = self.body.state().t
            return Landing(self._push("shove", it, way, mm), there.seconds + self.body.state().t - began)
        raise why

    def _on_the_way(self, where: Place) -> Iterator[tuple[int, Place, float]]:
        """(mm, place, yaw): from where a block could be pushed there, away from the arm, along it or across it, the nearest first."""
        x, _, z = self.arm.base.to_desk(np.array([0.0, 0.0, AXLE]))
        way = where.yaw + round((atan2(where.z - z, where.x - x) - where.yaw) / (pi / 2)) * pi / 2
        for mm in SLIDES:
            yield mm, replace(where, x=where.x - mm * cos(way), z=where.z - mm * sin(way)), way

    def hook(self, thing: Thing, mm: float) -> Thing:
        """Draw it `mm` toward the arm, one finger behind its far end, the thumb up out of the way: for one that lies so close among others
        that no finger fits beside it. -> where it should be now. Raises NoWay, OutOfReach, Bumped."""
        x, _, z = self.arm.base.to_desk(np.array([0.0, 0.0, AXLE]))
        toward = cos(thing.yaw) * (x - thing.x) + sin(thing.yaw) * (z - thing.z)
        return self._push("hook", thing, thing.yaw if toward > 0 else thing.yaw + pi, mm)

    def shove(self, thing: Thing, to: Place) -> Thing:
        """Push it to there with the closed claw, in a straight line; it isn't turned. -> where it should be now: nobody can say exactly, so
        look. Raises NoWay, OutOfReach, Bumped."""
        return self._push("shove", thing, atan2(to.z - thing.z, to.x - thing.x), hypot(to.x - thing.x, to.z - thing.z))

    def home(self) -> None:
        """Fold up, by plan.routes.home. Anything still in the jaws is refused (ValueError): put it down first."""
        self._do(self._thought_out(self.plan_home))

    def jaws(self, mm: float, *, squeeze: float = 0.0) -> float:
        """Open or close. -> mm between the pads afterwards"""
        return self.body.wait(self.body.jaws(self.name, mm, squeeze=squeeze))[0].jaws

    def let_down(self) -> None:
        """Put down something nobody knows anything about, such as what was in the jaws when the last run ended: straight down until it is
        felt to stand on something, then let go, and up."""
        down = climb(self.rest, -max(0.0, float(fk(self.q).P[0, 1]) - LOWEST), self.arm)
        slow = pace(down, self.arm.speed / 4, self.arm.push / 4, hand=fk(down).P, hand_speed=np.full(len(down), FEELING))
        self.body.wait(self.body.ride(self.name, Ride(slow, feel=None, until=Until("touch", 0.7), name=f"{self.name} let down")))
        self.held = None
        self.jaws(self.body.state().jaws[self.name] + opening())
        self.follow(climb(self.rest, 60.0, self.arm), None)

    # ---- the same in two halves
    def plan_pick(self, thing: Thing | Sequence[Thing], *, hold: Hold | None = None, to: Place | None = None, desk: Desk | None = None,
                  start: np.ndarray | None = None) -> Job:
        """`to` = where it goes afterwards, as far as that is known: see `pick`. `desk` and `start` = how things will be by then (Moves.after,
        and Job.ends of the job before); None = as they are."""
        if self.held is not None and start is None:
            raise ValueError(f"the {self.name} hand still holds {self.held.name}")
        several = None if isinstance(thing, Thing) else side_by_side(thing, self._kind(thing[0].kind))
        thing, kind = (several.whole, several.kind) if several else (thing, self._kind(thing.kind))
        names = tuple(t.name for t in several.parts) if several else (thing.name,)
        if thing.sure < 0.5:
            raise NotSeen(f"nobody is sure enough about {thing.name} to grab it")
        q0, now = self.rest if start is None else np.asarray(start, float), self._open_at(start)
        others, own = self.room(desk=desk, skip=names, at=thing, kind=kind), self.room(desk=desk, at=thing, kind=kind)
        later = self.room(desk=desk, skip=names, at=to, kind=kind) if to is not None else None
        takes, barred = self._takes(thing, kind, hold, others, q0, later and (replace(to, kind=kind.name), later), several)
        why: DuoError | None = None
        if barred:
            why = NoWay(f"no finger of the {self.name} hand fits beside {thing.name}: {', '.join(sorted(barred))} in the way", barred)
        for it, g, off in takes:
            wide = g.width + 2 * off + 1.5
            try:
                way = route(q0, beside(g, off), self.arm, own, open_mm=wide)
            except (NoWay, OutOfReach) as no:
                why = no
                continue
            job = self.taking(way, Held(g, it, kind, self.arm.base, several), wide)
            return replace(job, rides=(_opening_in_time(job.rides[0], own, now), *job.rides[1:]))
        across = ": jaws that are open so wide take only what lies across the arm's reach, or the thumb comes down on top" if tilt_for(kind, thing.up) > TIPPED else ""
        raise why or OutOfReach(f"the {self.name} hand can't hold {thing.name} where {'they are' if several else 'it is'}{across}")

    def plan_place(self, where: Place, *, held: Held | None = None, desk: Desk | None = None,
                   start: np.ndarray | None = None) -> Job:
        """See `plan_pick`; `held` = what will be in the jaws by then."""
        held = held or self._holding()
        q0 = self.rest if start is None else np.asarray(start, float)
        kind = held.kind
        if from_the_edge(corners(kind, where), self.config.desk.outline).min() < 0.0:
            raise OutOfReach(f"{held.name} would stand over the edge of the desk there")
        where = replace(where, kind=kind.name)
        room = self.room(desk=desk, skip=held.names, at=where, kind=kind)
        found = []
        for aim, way, out, widths in set_downs(q0, held, where, self.arm, room):
            askew = ASKEW * height(kind, where.up) * held.where(aim.P, aim.R).tilt
            found.append((way.seconds + askew, self.leaving(way, held, where, out, widths)))
        return min(found, key=lambda f: f[0])[1]

    def plan_home(self, *, desk: Desk | None = None, start: np.ndarray | None = None, past: Also | None = None) -> Job:
        """See `plan_pick`. `past` = which poses keep clear of the other arm, for whoever knows that better than the boxes round it."""
        if self.held is not None and start is None:
            raise ValueError(f"the {self.name} hand still holds {self.held.name}: put it down first")
        wide = min(self.body.state().jaws[self.name], 60.0) if start is None else 30.0
        way = home(self.rest if start is None else start, self.arm, self.room(desk=desk, alone=past is not None), open_mm=max(wide, 20.0), also=past)
        q = timed(way, self.arm)
        jaws = np.interp(np.linspace(0, 1, len(q)), [0.0, 0.45, 0.85], [wide, wide, 20.0])      # open until it is well up off everything
        return self.job("home", [Ride(q, jaws=jaws, tol=2 * ROUGHLY, name="home")], ends=self.arm.home)

    def fly(self, job: Job, *, gates: Sequence[Gate] = (), group: str = "") -> list[Ticket]:
        """Start it and come back at once. A gate's `row` counts through all rides of the job together. Raises ValueError when the loop would refuse
        any of its rides, and Bumped when somebody has pushed the arm away while its way was thought out; then none of them is flown."""
        if why := self.refused(job):
            raise ValueError(why)
        if np.abs(job.rides[0].q[0] - self.rest).max() > NEAR:
            raise Bumped(f"somebody has pushed the {self.name} arm while it stood: it isn't where its way begins any more", self.name)
        tickets, first, self.flown = [], 0, job
        for ride in job.rides:
            mine = (*ride.gates, *(replace(g, row=g.row - first) for g in gates if first <= g.row < first + len(ride.q)))
            first += len(ride.q)
            group = group or ride.group
            if _only_jaws(ride) and not any(g.row for g in mine):
                tickets.append(self.body.jaws(self.name, float(np.max(ride.jaws)), squeeze=ride.squeeze, seconds=len(ride.q) * DT,
                                              name=ride.name, gates=mine, group=group))
            else:
                tickets.append(self.body.ride(self.name, replace(ride, gates=mine, group=group)))
        return tickets

    def refused(self, job: Job) -> str:
        """Why the loop wouldn't fly all of this, flown from where it begins; "" = it would. For whoever lets two hands set off together."""
        begins = job.rides[0].q[0]
        for ride in job.rides:
            for what in wrong_with(ride, self.arm, begins):
                return what
            begins = ride.q[-1]
        return ""

    def done(self, job: Job, outcomes: Sequence[Outcome]) -> None:
        """What came of it: updates `held`, raises Missed, Bumped or Dropped."""
        self.flown = None
        bump = next((k for k, o in enumerate(outcomes) if o.why in ("bump", "stuck")), None)
        if job.what == "pick":
            self._picked(job, outcomes, bump)
        elif job.what == "place":
            self._placed(job, outcomes, bump)
        elif bump is not None:
            self.back_up(job, outcomes, bump)
            raise self.bumped(outcomes[bump], f"on the way {job.what}", job.rides[bump])

    def shape(self, q: np.ndarray | None = None) -> tuple[Solid, ...]:
        """This arm, and what it holds, as boxes to keep clear of, for the other one's Room. None = as it stands now."""
        q = self.q if q is None else q
        R, T = frames(q, self.body.state().jaws[self.name])
        found = []
        for part, pieces in BOXES.items():
            k = PARTS.index(part)
            P = self.arm.base.to_desk(skin(part) @ R[0, k].T + T[0, k])
            along = skin(part) @ np.linalg.svd(skin(part) - skin(part).mean(0), full_matrices=False)[2][0]
            for some in np.array_split(P[np.argsort(along)], pieces):
                found.append(_box_round(some, float(q[0]) - pi / 2 + self.arm.base.turn, f"the {self.name} arm's {part}"))
        if self.held is not None:
            claw = fk(q)
            found.append(replace(solid(self.held.kind, self.held.where(claw.P[0], claw.R[0])), name=f"what the {self.name} arm holds"))
        return tuple(found)

    def room(self, *, desk: Desk | None = None, other: Hand | None = None, skip: Sequence[str] = (), at: Thing | Place | None = None,
             kind: Kind | None = None, alone: bool = False) -> Room:
        """The desk as this hand has to avoid it, the other arm where it stands now included; `alone` = without that, when gates keep the two
        apart. `at` = what is being taken or set down; kind = what that is like, when no desk has such a thing."""
        desk, other = self.desk if desk is None else desk, other or self.other
        kinds = {**self.config.kinds, **{k.name: k for k in desk.kinds}}
        kinds |= {kind.name: kind} if kind is not None else {}
        in_the_air = [name for h in (self, other) if h is not None and h.held is not None for name in h.held.names]
        return desk_for(self.arm.base, desk, kinds, without=(*skip, *in_the_air), at=at, more=() if alone or other is None else other.shape())

    # ---- how a block is pushed
    def _push(self, what: str, thing: Thing, way: float, mm: float) -> Thing:
        """See `_plan_push`. -> where it should be now"""
        job = self._plan_push(what, thing, way, mm)
        self._do(job)
        there = put(thing, job.to)
        self.desk = replace(self.desk, things=(*self.desk.without(thing.name).things, there))
        return there

    def _plan_push(self, what: str, thing: Thing, way: float, mm: float, *, desk: Desk | None = None, start: np.ndarray | None = None) -> Job:
        """Down behind it, along with it in a straight line, off it, up. `way` = a yaw, where it goes; desk, start: see `plan_pick`. The claw
        stands as plan.claws looks at it when it plans a push: a push ends at a place, never when something is felt, because pushing slowly straight outward isn't."""
        kind, (long, wide) = self._kind(thing.kind), outline(self._kind(thing.kind), thing.up)
        c, s = abs(cos(way - thing.yaw)), abs(sin(way - thing.yaw))
        edge = min(long / 2 / max(c, 1e-6), wide / 2 / max(s, 1e-6))               # from its middle back to where it is pushed
        if what == "hook":
            claws = [(pi, 0.0, tip, HOOK_OPEN) for tip in PUSH_TIPS if tip < height(kind, thing.up) - 8.0]
        else:
            claws = [(pi / 2, -MIDDLE, PUSH_TIPS[0], 0.0), (-pi / 2, MIDDLE, PUSH_TIPS[0], 0.0), (pi, 0.0, PUSH_TIPS[0], 0.0)]
        there, q0 = Place(thing.x + mm * cos(way), thing.z + mm * sin(way), thing.yaw, thing.foot, thing.up, thing.kind), self.rest if start is None else start
        if from_the_edge(corners(kind, there), self.config.desk.outline).min() < 0.0:
            raise OutOfReach(f"{thing.name} would be pushed over the edge of the desk there")
        others, own = self.room(desk=desk, skip=(thing.name,), at=thing), self.room(desk=desk, at=thing)
        why: DuoError | None = None
        for turned, aside, tip, wide_open in claws:
            jaws, back = way + turned, edge
            try:
                for _ in range(2):                # the first time without knowing how far the claw reaches forward at the block's height
                    go = np.linspace(-BEHIND, mm, max(3, round(mm / 4) + 3)) - back
                    x, z = thing.x + go * cos(way) + aside * cos(jaws), thing.z + go * sin(way) + aside * sin(jaws)
                    spots = np.stack([x, np.zeros(len(go)), z], 1)
                    P, q = self._tips_over(spots, thing.foot + tip, jaws - self.arm.base.turn, wide_open)
                    claw = fk(q)
                    back = edge + self._reaches(claw.P[0], claw.R[0], wide_open, way, thing.foot, thing.foot + height(kind, thing.up))
                bars = others.below(claw.P, claw.R, wide_open)
                if (bars != CLEAR).any():
                    who = sorted({others.names[k] if k >= 0 else "the desk" for k in bars[bars != CLEAR]})
                    raise NoWay(f"the {self.name} hand can't get behind {thing.name}: {', '.join(who)} in the way", frozenset(who))
                behind = Grip(claw.P[0], claw.R[0], float(claw.lean[0]), float(claw.yaw[0]), wide_open, Hold(lean=float(claw.lean[0])))
                reach = route(q0, behind, self.arm, own, open_mm=wide_open)
            except (NoWay, OutOfReach) as no:
                why = why if isinstance(why, NoWay) else no
                continue
            ahead = np.array([cos(way - self.arm.base.turn), 0.0, sin(way - self.arm.base.turn)])
            off, _ = ik(P[-1] - BEHIND / 2 * ahead, claw.lean[-1], roll=q[-1, 4])
            up = climb(off[0], max(LIFT, height(kind, thing.up) - tip + OVER_IT), self.arm)
            return self.job(what, [
                _opening_in_time(Ride(timed(reach, self.arm), jaws=wide_open, tol=ROUGHLY, name="down behind it"), own, self._open_at(start)),
                Ride(pace(q, self.arm.speed, self.arm.push, hand=P, hand_speed=np.full(len(P), PUSHING)), feel=2.0, tol=ROUGHLY, name="along"),
                Ride(pace(np.vstack([q[-1], off]), self.arm.speed / 2, self.arm.push / 2), feel=2.0, name="off it"),
                Ride(pace(up, self.arm.speed, self.arm.push), name="up"),
            ], thing=thing.name, ends=up[-1], to=there)
        raise why

    def _reaches(self, P: np.ndarray, R: np.ndarray, open_mm: float, way: float, low: float, high: float) -> float:
        """By how many mm a claw at P, R reaches past its tool point toward `way` (a yaw), as far as it is between these two heights."""
        points, tool = self.arm.base.to_desk(fingers(open_mm) @ R.T + P), self.arm.base.to_desk(P)
        there = points[(points[:, 1] > low) & (points[:, 1] < high)]
        return float(((there - tool) @ np.array([cos(way), 0.0, sin(way)])).max()) if len(there) else 0.0

    def _tips_over(self, spots: np.ndarray, high: float, yaw: float, open_mm: float) -> tuple[np.ndarray, np.ndarray]:
        """Claws over these spots (n, 3) on the desk, the lowest fingertip this high, the jaws closing along this heading (arm's frame), as
        upright as will do for all of them. -> tool points (n, 3) in the arm's frame, and joints (n, 5). Raises OutOfReach."""
        tips, up = lowest_tips(open_mm), self.arm.base.axes[1]
        P = self.arm.base.to_arm(spots)
        far = float(np.hypot(P[:, 0], AXLE - P[:, 2]).max())
        for least in np.arange(min(LEAN_MOST, max(0.0, (far - UPRIGHT_TO) / 190.0)), MOST_LEAN + 0.01, 0.05):
            lean = np.full(len(P), least)
            for _ in range(3):
                q, short = ik(P, lean, yaw=yaw, near=self.arm.home[4])
                lowest = (self.arm.base.to_desk(P)[:, 1] + (fk(q).R @ tips.T).transpose(0, 2, 1).dot(up).min(1))
                P = P + (high - lowest)[:, None] * up
            q, short = ik(P, lean, yaw=yaw, near=self.arm.home[4])
            q[:, 4] = roll_inside(q[:, 4], self.arm)
            if short.max() == 0 and inside(q, self.arm.low, self.arm.high).all():
                return P, q
        raise OutOfReach(f"the {self.name} hand doesn't get there to push, {far:.0f} mm out from its axle and {high:.0f} mm up", float(short.max()))

    # ---- how a block is taken
    def _takes(self, thing: Thing, kind: Kind, hold: Hold | None, others: Room, q0: np.ndarray,
               to: tuple[Place, Room] | None, several: Several | None = None) -> tuple[list[tuple[Thing, Grip, float]], frozenset[str]]:
        """Every way to take this block here that the claw has room for, the easiest first: the block (a square one may have to be called turned
        by a quarter), the grip, and how much air there is beside it. And who bars the others. to = where it goes afterwards, and the desk as it
        has to be avoided there."""
        found, barred = [], set()
        for it, h in [(thing, hold)] if hold else self._holds(thing, kind):
            g = grip(it, kind, h, self.arm.base)
            tips = self.arm.base.to_desk(g.P + fingers(g.width) @ g.R.T)[:, 1] - it.foot
            if hold is None and max(jaw.min() for jaw in np.split(tips, [len(skin("hand"))])) > height(kind, it.up) - BITE:
                continue                          # one of them would pass over it, or nearly
            best, bars = comes_down(g, self.arm, others)
            barred |= bars
            if best is not None:
                air, off, _, there = best
                slanted = abs(self.arm.base.axes[1] @ g.R[:, 0])                         # a thin one would turn flat against the pads
                price = 0.09 * (BESIDE[0] - air) + 0.3 * abs(there[4] - q0[4]) + abs(h.lean) + 3.0 * slanted + 0.02 * abs(h.along) + BY_THE_ENDS * h.ends
                price += self._costs_later(Held(g, it, kind, self.arm.base, several), *to) if to is not None else 0.0
                found.append((price, len(found), it, g, off))
        return [(it, g, off) for _, _, it, g, off in sorted(found, key=lambda f: f[:2])], frozenset(barred)

    def _open_at(self, start: np.ndarray | None) -> float:
        """mm that the jaws are open when the hand sets off from there, the end of the last job that was thought out; None = now."""
        last = self._planned
        if start is not None and last is not None and np.array_equal(last.ends, start) and last.rides[-1].jaws is not None:
            return float(np.atleast_1d(last.rides[-1].jaws)[-1])
        return self.body.state().jaws[self.name]

    def _costs_later(self, held: Held, to: Place, room: Room) -> float:
        """What a hold costs when the block is set down there with it, as seconds: the more crooked it comes down, the more; and most of all
        when the hand doesn't get there like that, or its fingers have no room there."""
        wide = held.grip.width + opening(snug=True)

        def there(at: Place) -> list[Grip]:
            return [g for g in held.claw_for(at, crooked=ROCKS) if reached(g, self.arm) is not None
                    and room.below(beside(g, BACK_OFF).P, g.R, wide)[0] == CLEAR]

        if ways := there(to):
            return min(ASKEW * height(held.kind, to.up) * held.where(g.P, g.R).tilt for g in ways)
        # then rather one with which it gets near: see `slide_in`
        return NEVER + PER_MM * next((mm for mm, near, _ in self._on_the_way(to) if there(near)), 2 * max(SLIDES))

    def _holds(self, thing: Thing, kind: Kind) -> Iterator[tuple[Thing, Hold]]:
        """All the ways this block could be held: at its middle or toward an end, the finger on any side that fits between the jaws; or by both its ends."""
        long, across = outline(kind, thing.up)
        turns = (0.0, pi / 4, pi / 2, -pi / 4) if kind.round and thing.up == "flat" else (0.0, pi / 2) if long == across else (0.0,)
        out = float(heading(*(self.arm.base.to_arm(np.array([thing.x, 0.0, thing.z]))[[0, 2]])))
        for turn in turns:
            it = replace(thing, yaw=thing.yaw + turn)
            for side in (1, -1):
                for ends in (False, True) if by_its_ends(kind, thing) else (False,):
                    far = cos(it.yaw + (side + ends) * pi / 2 - self.arm.base.turn - (out - pi / 2))      # 1 = the finger is on the far side
                    tilt = tilt_for(kind, thing.up, ends=ends)
                    if tilt:
                        leans = (float(np.arcsin(sin(tilt) / far)),) if far > max(0.35, sin(tilt) / sin(MOST_LEAN)) else ()
                    else:
                        leans = (0.0, 0.1, 0.2, 0.3, MOST_LEAN)
                    for lean in leans:
                        for along in (0.0, 16.0, -16.0) if long > 60 and not ends else (0.0,):
                            yield it, Hold(along=along, side=side, lean=lean, ends=ends)

    def taking(self, way: Way, held: Held, wide: float) -> Job:
        """The rides of a pick that comes this way, its jaws `wide` mm open: for whoever has looked the way up already."""
        g, kind = held.grip, held.kind
        at, close, squeeze, gone = g.joints(self.arm)[0], g.width, ease(kind), self.gone(g.width)
        reach = timed(way, self.arm)
        into = eased(reach[-1], at, max(0.16, CLOSES_IN * (wide - close) / 2))
        up = climb(at, LIFT, self.arm)
        rides = [
            Ride(reach, jaws=wide, tol=ROUGHLY, settle=0.25, name="reach"),
            Ride(into, jaws=shutting(len(into), wide, close + 0.6), feel=2.0, tol=EXACTLY, settle=RESTS, name="into"),
            self.close(at, held),
            Ride(pace(up, self.arm.speed, self.arm.push), jaws=close, squeeze=squeeze, until=Until("lost", gone), name="lift"),
        ]
        return self.job("pick", rides, thing=held.name, hold=g.hold, ends=up[-1], held=held, off=SHUTS - 0.25)

    def close(self, at: np.ndarray, held: Held) -> Ride:
        """The jaws close on this while the arm stands at `at`: over as soon as they have it."""
        return Ride(np.repeat(at[None], int(SHUTS / DT), 0), jaws=held.grip.width, squeeze=ease(held.kind), feel=None,
                    until=Until("held", self.gone(held.grip.width)), name="close")

    # ---- how a block is let go of
    def way_out(self, held: Held, aim: Grip, room: Room) -> tuple[Way, np.ndarray]:
        """See plan.ends.way_out."""
        return way_out(held, aim, self.arm, room)

    def leaving(self, way: Way, held: Held, where: Place, back: Way, widths: np.ndarray) -> Job:
        """The rides of a put-down that goes this way and ends like `way_out` says: for whoever has looked them up already."""
        kind = held.kind
        still = int((widths < held.grip.width + THUMB_FIRST).sum())
        up = climb(back.q[-1], self._over_it(held, where), self.arm)
        pressed = np.abs(back.q[0] - way.q[-1]).max() > 1e-9
        rides = [
            self.carry(way, held),
            *([Ride(eased(way.q[-1], back.q[0], PRESSES), jaws=held.grip.width, feel=None, name="press")] if pressed else []),
            *([Ride(back.q[:SOFTLY], jaws=held.grip.width, feel=None, name="ease")] if height(kind, where.up) >= TALL and not pressed else []),
            Ride(back.q[:still], jaws=held.grip.width + THUMB_FIRST, feel=None, name="open"),
            Ride(back.q[still:], jaws=widths[still:], feel=2.0, name="back off"),
            Ride(pace(up, self.arm.speed, self.arm.push), jaws=float(widths[-1]), name="up"),
        ]
        return self.job("place", rides, thing=held.name, hold=held.grip.hold, ends=up[-1], held=held, to=where, off=0.1)

    def carry(self, way: Way, held: Held) -> Ride:
        """The ride along this way with a block in the jaws, over at once when they come empty."""
        q = timed(way, self.arm, share=min(1.0, GINGERLY + ease(held.kind)))
        return Ride(q, jaws=held.grip.width, squeeze=ease(held.kind), tol=EXACTLY, settle=0.45,
                    until=Until("lost", self.gone(held.grip.width)), name="carry")

    def _over_it(self, held: Held, where: Place) -> float:
        """How far the hand has to rise, mm, until its tips are well over the block it has left there."""
        reach = fingers(held.grip.width + opening())
        lowest = min(held.grip.hold.low or 4.0, float(reach[:, 2].max()))
        return max(LIFT, height(held.kind, where.up) - lowest + OVER_IT)

    # ---- what came of it
    def _thought_out(self, plan: Callable[[], Job]) -> Job:
        """What this thinks out. When two programs run side by side (Duo.both) and the other arm is in the way, or also in the way, it is
        thought out again as soon as that one has moved on."""
        while True:
            try:
                return plan()
            except NoWay as no:
                the_other = any(name.startswith(("the left arm's", "the right arm's", "what the")) for name in no.blockers)
                if not the_other or not getattr(self.body, "moves_on", lambda: False)():
                    raise

    def _do(self, job: Job) -> float:
        tickets = self.fly(job)
        began = self.body.state().t
        self.done(job, self.body.wait(*tickets))
        return self.body.state().t - began

    def _picked(self, job: Job, outcomes: Sequence[Outcome], bump: int | None) -> None:
        *_, close, lift = outcomes
        if bump is not None and bump < 2:
            self.back_up(job, outcomes, bump)
            raise self.bumped(outcomes[bump], f"on the way to {job.thing}", job.rides[bump])
        if close.why != "until" or lift.why == "until":
            wide = float(np.max(job.rides[0].jaws))
            self.jaws(wide)
            self.follow(climb(self.rest, LIFT, self.arm), wide)
            if bump == 2 or bump == 3 and lift.row > SET_OFF:
                raise self.bumped(outcomes[bump], f"while its jaws closed on {job.thing}", job.rides[bump])
            raise Missed(f"the {self.name} jaws closed to {close.jaws:.0f} mm where {job.thing} should have been")
        self.took(job.held)
        if bump is not None:
            raise self.bumped(lift, f"while lifting {job.thing}, and holds it", job.rides[bump])

    def took(self, held: Held) -> None:
        """Note that the jaws have closed on this: it is in them now, and no longer on the desk."""
        self.held = held
        lay = next((t for t in self.desk.things if t.name == held.name), None)
        self._took = (lay, held.grip.joints(self.arm)[0]) if lay is not None else None
        self.desk = self.desk.without(*held.names)

    def laid(self, *things: Thing) -> None:
        """Note that the jaws have let go of this: as far as anybody knows, it is on the desk again, here."""
        self.held = None
        self.desk = replace(self.desk, things=(*self.desk.without(*(t.name for t in things)).things, *things))

    def _placed(self, job: Job, outcomes: Sequence[Outcome], bump: int | None) -> None:
        carry = outcomes[0]
        if carry.why == "until":
            self.held = None
            raise Dropped(f"{job.thing} slipped out of the {self.name} hand on the way")
        if bump == 0 and carry.row < carry.rows - NEARLY_DOWN:
            if self.take_back(job, carry):
                raise self.bumped(carry, f"on the way with {job.thing}, and " + ("holds it" if self.held else "took it back to where it was"),
                                  job.rides[0])
            raise Dropped(f"the {self.name} arm met something with its {carry.joint} and lost {job.thing}")
        there = job.held.laid(job.to, fk(job.rides[0].q[-1]).R[0])
        opens = next(k for k, ride in enumerate(job.rides) if ride.name.endswith(": open"))
        if bump == 0:                             # the desk, or what it stands on, came up to meet it: down is down
            self.leave_here(job, *there)
        elif (ended := next((o for o in outcomes[:opens + 1] if o.why not in ("done", "until")), None)) and self.squeezes:
            raise self.bumped(ended, f"before it had let go of {job.thing}, and holds it")
        else:
            self.laid(*there)
        if self.body.record is not None:          # calibrate.hand.learn reads these, with the look that comes after
            self.body.record.note("put down", arm=self.name, thing=job.thing, to=job.to, q=job.rides[0].q[-1], landing=self.arm.landing,
                                  zero=self.arm.zero, base=self.arm.base)
        if bump is not None and bump > 0:
            raise self.bumped(outcomes[bump], f"after it had left {job.thing}", job.rides[bump])

    def leave_here(self, job: Job, *things: Thing) -> None:
        """Let go right where the hand is, and up. `things` = what is there then; none = `desk` has it there already."""
        g = standing(job.held.grip, self.rest)
        way, widths = let_go(job.held, g, self.arm)
        self.jaws(max(g.width + THUMB_FIRST, self.body.state().jaws[self.name]))
        if things:
            self.laid(*things)
        self.follow(way.q, float(widths[-1]))
        self.follow(climb(self.rest, self._over_it(job.held, job.to), self.arm), float(widths[-1]))

    def take_back(self, job: Job, carry: Outcome) -> bool:
        """Back the way it came with the block (`carry` = how the first ride of this job went), down to where this hand took it from, and let
        go of it there. If the way didn't begin right over that place, or another hand gave it to this one, it goes on holding it. False = it
        is no longer in the jaws. Raises Bumped when it meets something again: then it stays there and lets go of nothing."""
        width, squeeze, began = job.held.grip.width, ease(job.held.kind), job.rides[0].q[0]
        way = job.rides[0].q[:carry.row + 1][::-4]
        self.follow(np.vstack([self.q, way[1:], began]), width, squeeze=squeeze)
        if self.body.state().jaws[self.name] < self.gone(width):
            self.held = None
            return False
        if self._took is not None and np.linalg.norm(np.diff(fk(np.array([began, self._took[1]])).P, axis=0)) < LIFT + 5.0:
            thing, at = self._took                # (from anywhere else nobody has looked up a way down to it)
            self.follow(np.array([began, at]), width, squeeze=squeeze)
            self.leave_here(replace(job, to=Place(thing.x, thing.z, thing.yaw, thing.foot, thing.up, thing.kind)), thing)
        return True

    def back_up(self, job: Job, outcomes: Sequence[Outcome], last: int, *, mm: float = A_FEW_CM) -> None:
        """Off whatever was touched, the way the hand came, until it is this far off; `last` = the ride it got to. mm = inf: back to where
        the job began."""
        came = np.vstack([ride.q for ride in job.rides[:last]] + [job.rides[last].q[:outcomes[last].row + 1]])
        back = came[::-1][4::4]
        if not len(back):
            return
        far = np.linalg.norm(fk(back).P - fk(self.q).P, axis=1) > mm
        back = back[:int(far.argmax()) + 1] if far.any() else back
        self.follow(np.vstack([self.q, back]), None)

    def follow(self, q: np.ndarray, jaws: float | None = None, *, squeeze: float = 0.0) -> None:
        """A short careful ride to put things right: at half speed, with a thick skin. It begins where the arm stands once it has come to rest, whatever
        the first row says. Raises Bumped when it meets something, and then the hand stays right there and keeps what it holds: whoever is putting
        things right must not go on."""
        self.comes_to_rest()
        q = np.vstack([self.rest, np.clip(q[1:], self.arm.low, self.arm.high)])
        ride = Ride(pace(q, self.arm.speed / 2, self.arm.push / 2), jaws=jaws, squeeze=squeeze, feel=2.5, tol=2 * ROUGHLY)
        outcome, = self.body.wait(self.body.ride(self.name, ride))
        if outcome.why != "done":
            with_it = f" with {self.held.name}" if self.held else ""
            if self.held and outcome.jaws < self.gone(self.held.grip.width):
                with_it, self.held = f" without {self.held.name}", None
            raise self.bumped(outcome, f"while it put things right, and stays there{with_it}", ride)

    def comes_to_rest(self) -> None:
        """Wait until it stands where it holds: right after a stop or a touch an arm still swings, and one that was pushed holds somewhere else since."""
        self.body.wait(self.body.ride(self.name, Ride(np.repeat(self.rest[None], 2, 0), feel=None, tol=2 * ROUGHLY, settle=COMES_TO_REST)))

    def bumped(self, outcome: Outcome, where: str, ride: Ride | None = None) -> Bumped:
        """What to say about it: which joint felt it and where the hand was then, because the thing that was met needn't be near the block that
        the job was about. And, with the ride it happened on: was that joint held back? One that ran ahead of its plan has met nothing, or somebody
        has pushed it along."""
        x, y, z = self.arm.base.to_desk(fk(outcome.q).P[0])
        at = f"The hand was at x {x:.0f}, z {z:.0f}, {y:.0f} mm up"
        if outcome.why == "stopped":
            return Bumped(f"the {self.name} arm was stopped {where}. {at}", self.name)
        ahead = 0.0
        if ride is not None and outcome.joint in JOINTS:
            j, row = JOINTS.index(outcome.joint), min(outcome.row, len(ride.q) - 1)
            ahead = float((outcome.q - ride.q[row])[j] * np.sign(ride.q[row] - ride.q[max(0, row - 5)])[j])
        if ahead > AHEAD:
            return Bumped(f"the {self.name} arm stopped {where}: its {outcome.joint} was {degrees(ahead):.1f} degrees ahead of its plan. Nothing "
                          f"held it back: if nobody has pushed it along, it has met nothing, and `duo calibrate lag` is due. {at}", self.name, outcome.joint)
        return Bumped(f"the {self.name} arm met something with its {outcome.joint} {where}. {at}", self.name, outcome.joint)

    # ---- small things
    def gone(self, width: float) -> float:
        """mm: jaws that held something this wide and read less than this don't hold it any more. Half way to what they read when they
        have closed hard on nothing: that is measured for each arm (calibrate.jaws), and not 0. Of something wide they can lose a part."""
        return max((self.arm.jaws.empty + width) / 2, width - OTHERWISE)

    def _holding(self) -> Held:
        if self.held is None:
            raise ValueError(f"the {self.name} hand holds nothing")
        return self.held

    def _kind(self, name: str) -> Kind:
        found = {**self.config.kinds, **{k.name: k for k in self.desk.kinds}}
        if name not in found:
            raise ValueError(f'nobody knows what a "{name}" is like: it has to be among the kinds in duo.toml')
        return found[name]

    def job(self, what: str, rides: list[Ride], *, off: float = 0.0, **facts: object) -> Job:
        """Rides of this hand, each with a name that no other ride has. `off` = seconds that they usually end before their last row."""
        n = next(EVERY_JOB)
        named = tuple(replace(ride, name=f"{self.name} {what} {n}: {ride.name}") for ride in rides)
        self._planned = Job(what, self.name, named, seconds=sum(len(r.q) for r in rides) * DT - off, **facts)
        return self._planned


BOXES = {"shoulder": 1, "upper arm": 3, "forearm": 4, "wrist": 2, "hand": 3, "thumb": 2}
"""into how many boxes each part of an arm is cut for the other one to keep clear of"""


def _box_round(P: np.ndarray, yaw: float, name: str) -> Solid:
    """The upright box round some points, turned by `yaw`."""
    c, s = cos(yaw), sin(yaw)
    along, across = P[:, 0] * c + P[:, 2] * s, P[:, 2] * c - P[:, 0] * s
    a, b = (along.min() + along.max()) / 2, (across.min() + across.max()) / 2
    return Solid(name, float(a * c - b * s), float(a * s + b * c), yaw, float(np.ptp(along)) + 6, float(np.ptp(across)) + 6,
                 float(P[:, 1].min()) - 3, float(np.ptp(P[:, 1])) + 6)


def standing(g: Grip, q: np.ndarray) -> Grip:
    """The same hold, with the claw where these joints (5,) put it."""
    claw = fk(q)
    return replace(g, P=claw.P[0], R=claw.R[0], lean=float(claw.lean[0]), yaw=float(claw.yaw[0]))


def shutting(rows: int, wide: float, close: float) -> np.ndarray:
    """(rows,) mm that the jaws are told, on a ride at the end of which they should have come in from `wide` to `close`."""
    return np.interp(np.arange(rows) + JAWS_LATE, [0, rows - 1], [wide, close])


def eased(a: np.ndarray, b: np.ndarray, seconds: float) -> np.ndarray:
    """(n, 5) from one pose to another one close by, speed and push coming and going gently."""
    u = np.linspace(0, 1, max(2, round(seconds / DT) + 1))[:, None]
    return a + (b - a) * u ** 3 * (10 - 15 * u + 6 * u * u)


def _opening_in_time(ride: Ride, room: Room, now: float) -> Ride:
    """The same ride, but the jaws stay `now` mm open for as long as they would open into something beside the place the hand sets off from."""
    wide, half = float(np.max(ride.jaws)), len(ride.q) // 2
    tight = np.flatnonzero((room.gaps(ride.q[:half], wide) < OPENS).any(1))
    if now >= wide or not len(tight):
        return ride
    return replace(ride, jaws=np.where(np.arange(len(ride.q)) <= tight[-1], now, wide))


def _only_jaws(ride: Ride) -> bool:
    """Does nothing but the jaws move, and may it be over as soon as they have got there?"""
    return ride.jaws is not None and ride.until is None and np.ptp(ride.q, axis=0).max() < 1e-9
