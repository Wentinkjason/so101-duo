"""Both hands.

    with Duo.open() as duo:
        desk = duo.look()
        duo.pass_across(desk.find("log 3"), Place(x=-60, z=-190, yaw=0, up="edge"))

One of these lives as long as the arms are on: `duo serve` keeps it, and every command and every show uses that one. So nothing
is loaded twice, the next move is thought out while this one still flies, and two hands can never be told different things.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import suppress
from dataclasses import dataclass, replace
from itertools import product
from math import cos, hypot, pi, sin
from types import TracebackType
from typing import TYPE_CHECKING

import numpy as np

from duo import guard
from duo.config import Config, load
from duo.errors import Bumped, Dropped, DuoError, Missed, NotSafe, NoWay, OutOfReach, Stopped
from duo.grip import Held, ease
from duo.hand import A_FEW_CM, EXACTLY, LIFT, THUMB_FIRST, Hand, Job, Landing, Table, eased, shutting, standing
from duo.kinematics import AXLE, fk, ik
from duo.motion import Body, Gate, LocalBody, Loop, Outcome, Ride, Until
from duo.pacing import pace
from duo.plan import handover, shot, together
from duo.plan.handover import Handover
from duo.plan.room import Arms, Room
from duo.plan.routes import climb, line, timed
from duo.turns import Turns
from duo.world import Desk, Place, Thing, overlap, put, solid

if TYPE_CHECKING:
    from duo.eyes.camera import Camera, Frame
    from duo.eyes.look import Eyes
    from duo.sim.eyes import SimEyes
    from duo.sim.world import World

STEP = 6
"""rows from one pose to the next when two arms are held against each other"""
AIR, CLOSER = 10.0, 5.0
"""mm between the arms while both are on their way; and when one leaves the other, or comes to it where it holds still"""
ARRIVES = 3.0
"""mm from where the giver holds still: from there on it counts as holding still"""
SETS_OFF = 25
"""rows that closing and opening jaws take, more or less: they are over as soon as they have got there"""
OVER = 0.24
"""seconds the taker's finger takes for the last mm over to the block"""
PUSHING = 110.0
"""mm/s that a block is pushed out of a row with another one"""
AIR_ROUND_IT, TRIES = 25.0, 60
"""mm round a block that one hand lays down for the other one; and at how many places that is tried"""
THERE, STANDS, ABOVE = 10.0, 2.5, 60.0
"""mm: a block in the claw is where it was to go when it is so near to that place from the side; so much higher at the most while the jaws
still hold it; and so much when they have let go, and the hand may be on its way up"""
SPOTS = 300
"""at how many places at the most it is tried to put down what a hand still holds: about ten seconds of thinking"""
OFF_IT = 2.0
"""mm of air that something in a hand has to have when it has been lifted"""
INTO = 2.0
"""mm: two things can't be this deep inside each other"""
PAST = 8.0, 5.0, 3.0
"""mm that a hand on its way home keeps from the other arm's exact shape: tried in turn"""
ON_ITS_WAY = 0.2
"""rad: a hand this near to a way is on it"""
ROUND_ABOUT = 30.0
"""mm: where a block in the air seems to lie on the desk, give or take"""


@dataclass(frozen=True)
class Caught:
    """How a push-and-catch went."""

    ok: bool
    thing: str
    moved: tuple[str, ...]
    """what else isn't where it was: nothing, if it was done well"""
    seconds: float


class Duo:
    """Two hands, one pair of eyes, one desk."""

    left: Hand
    right: Hand
    eyes: Eyes | SimEyes
    body: guard.Lookout
    """both arms; it looks for hands over the desk before every start"""
    config: Config

    def __init__(self, config: Config, body: Body, eyes: Eyes | SimEyes, *, camera: Camera | None = None, world: World | None = None) -> None:
        """`open` is the usual way. camera = what guard watches the desk through, None in the simulator; world = the simulated desk."""
        self.config, self.eyes, self.camera, self.world = config, eyes, camera, world
        self.body = guard.Lookout(body, config, lambda: self.camera)
        self._table = Table(Desk(fixed=config.desk.fixed, kinds=tuple(config.kinds.values())))
        self.left, self.right = (Hand(config.arm(name), self.body, config, table=self._table) for name in ("left", "right"))
        self.left.other, self.right.other = self.right, self.left
        self._arms = Arms(config)
        self.doubts: tuple[str, ...] = ()
        """what the last look was less good for than others, in words"""
        self._recorded, self._pictures = None, 0
        """the record that the last picture went into, and how many it has"""
        self._stopped: Handover | shot.Shot | None = None
        """what both hands were at together when somebody said stop"""
        self.unseen: tuple[str, ...] = ()
        """what an arm was in front of in the last look: these are in `desk` as they were believed to be, and nobody has seen them"""

    @classmethod
    def open(cls, config: Config | None = None, *, sim: Desk | bool = False) -> Duo:
        """The real arms, or the simulator: sim=True with an empty desk, or a Desk to start from. Moves nothing. Raises
        PortTaken, ServoError, ConfigError."""
        config = config or load()
        if sim is False:
            from duo.driver import Driver
            from duo.eyes.camera import Camera
            from duo.eyes.look import Eyes
            camera = Camera(config.camera)
            eyes = Eyes(camera, config)           # the process that has the port comes last: nobody would end it if one of these failed
            return cls(config, Driver(config), eyes, camera=camera)
        from duo.sim.bus import SimBus
        from duo.sim.eyes import SimEyes
        from duo.sim.world import World
        world = World(config, Desk(fixed=config.desk.fixed, kinds=tuple(config.kinds.values())) if sim is True else sim)
        return cls(config, LocalBody(Loop(SimBus(world, config), config)), SimEyes(world, config), world=world)

    @property
    def desk(self) -> Desk:
        """the desk as it was last seen, with everything done since then worked in"""
        return self._table.desk

    @desk.setter
    def desk(self, desk: Desk) -> None:
        self._table.desk = desk

    @property
    def hands(self) -> tuple[Hand, Hand]:
        return self.left, self.right

    def hand(self, name: str) -> Hand:
        """"left" or "right"."""
        return {"left": self.left, "right": self.right}[self.config.arm(name).name]

    # ---- before, and after
    def ready(self, *, measured: bool = True) -> None:
        """Before the first move of a job: guard.preflight, both arms awake, and nothing in the jaws that nobody knows of: the first pick
        would open them wherever they are. Raises NotSafe with the reason. measured = False: this job is a calibration, and finds the numbers that
        are missing."""
        against = guard.preflight(self.config, self.body.state(), self.camera, measured=measured) if self.camera is not None else []
        if against:
            raise NotSafe(" ".join(against))
        self.body.looked()
        for hand in self.hands:
            self.body.wake(hand.name)
        full = [hand.name for hand in self.hands if hand.held is None and hand.squeezes and self.config.knows(f"arms.{hand.name}.jaws.counts")]
        if full:
            raise NotSafe(f"The {' and the '.join(full)} jaws still hold something from before, and nobody knows what: `duo home` puts it down.")

    def look(self) -> Desk:
        """Look, and remember it in `desk`. Works while an arm is out there: what it hides is kept from before. What this look is less good for than
        the one before it is told."""
        state = self.body.state()
        out = any(np.degrees(np.abs(state.q[hand.name] - hand.arm.home)[:4].max()) > guard.FOLDED for hand in self.hands)
        flying = any(state.flying.values())
        known = {t.name for t in self.desk.things}
        look = self.eyes.look(self.desk, arms=state if out else None, frames=1 if flying else 3)
        seen, self.unseen = look.desk, look.hidden
        self.desk = replace(seen, things=tuple(t for t in seen.things if t.name in known or not self._is_in_the_air(t)))
        for doubt in (d for d in look.doubts if d not in self.doubts):
            self.body.tell(doubt)
        self.doubts = look.doubts
        if look.frames and self.body.record is not None:
            self._keep(look.frames[-1])
        if self.body.record is not None:
            self.body.record.note("look", things={t.name: (t.x, t.z, t.yaw, t.foot, t.up) for t in self.desk.things})
        return self.desk

    def _keep(self, frame: Frame) -> None:
        """The picture goes into the record of the job."""
        self._pictures = self._pictures + 1 if self.body.record is self._recorded else 1
        self._recorded = self.body.record
        self._recorded.picture(f"look-{self._pictures:02}", frame.image)

    def _is_in_the_air(self, t: Thing) -> bool:
        """Is this new one what one of the hands holds? The camera takes a block up there for one that lies on the desk a little farther out."""
        for hand in self.hands:
            if hand.held is None:
                continue
            claw = fk(hand.q)
            there = hand.held.where(claw.P[0], claw.R[0])
            x, z = there.x, there.z
            if where := getattr(self.eyes, "where", None):
                x, z = where.to_desk(where.to_pixel(np.array([[x, z]]), there.foot))[0]
            kinds = {hand.held.kind.name, *(part.kind for part in hand.held.parts)}
            if t.name in hand.held.names or t.kind in kinds and hypot(t.x - x, t.z - z) < ROUND_ABOUT * max(1, len(hand.held.parts)):
                return True
        return False

    def home(self, *, fresh: bool = False, blind: bool = False) -> None:
        """Both arms folded up, motors off. Works from any pose, also after a stop: one after the other if they might meet, and
        whatever is still held is set down first.

        fresh = look first: since the last look a person may have put things elsewhere. blind = a person has seen for himself that nobody
        reaches in, because the camera can't: nobody looks for hands then, nor at the desk. Raises NotClear when nobody has said so and there is
        a hand over the desk, or none could be seen."""
        self.body.blind = blind
        try:
            self._come_home(fresh and not blind)
        finally:
            self.body.blind = False

    def _come_home(self, fresh: bool) -> None:
        self.body.look_first()                    # whoever has just touched an arm may still be there
        self.body.clear()
        done = [(hand, job) for hand in self.hands if (job := self._what_it_holds(hand)) is not None]
        if fresh:
            try:
                self.look()
            except DuoError as why:
                self.body.tell(f"{why} So the way home goes by the desk as it was last seen.")
        for hand in self.hands:
            self.body.wake(hand.name)
        for hand in self._out():
            hand.comes_to_rest()
        self._part()
        self._stopped = None
        for hand, job in done:
            with suppress(OutOfReach):            # (then it is let down below, as something nobody knows)
                hand.leave_here(job)
        full = [hand for hand in self.hands if hand.held is not None or hand.squeezes]
        for last in (False, True):
            if len(full) == 1 or last and full:   # one that holds nothing only stands in the way of the one that does
                with suppress(NoWay):
                    self._fold([hand for hand in self._out() if hand not in full])
            full = [hand for hand in full if not (hand.held is not None and self._set_down_somewhere(hand))]
        for hand in full:                         # nobody knows what it is, or where there would be room: down right here, then
            hand.let_down()
        self._fold(self._out())
        for hand in self.hands:
            self.body.limp(hand.name)

    def _out(self) -> list[Hand]:
        """The hands that aren't folded up."""
        return [hand for hand in self.hands if np.abs(hand.q - hand.arm.home)[:4].max() > EXACTLY.max()]

    def _what_it_holds(self, hand: Hand) -> Job | None:
        """What a hand holds is noted when its job is over, and after a stop nobody has done that: so it is made up for here. It holds what its
        jaws squeeze. But what has come to the place where it was to go stands there, and what was still to be lifted lies where it lay: the hand
        only has to let go of it, or has already. Then this is the job that it was at, if it has still to let go."""
        job = hand.flown
        if job is None or job.held is None:
            return None
        claw, lay, hand.flown = fk(hand.q), next((t for t in self.desk.things if t.name == job.thing), None), None
        it, closed = job.held.where(claw.P[0], claw.R[0]), self.body.state().jaws[hand.name] < job.held.grip.width + THUMB_FIRST

        def over(at: Thing | Place | None) -> float:
            return it.foot - at.foot if at is not None and hypot(it.x - at.x, it.z - at.z) < THERE else np.inf

        if over(job.to) < (STANDS if hand.squeezes else ABOVE):
            hand.laid(*job.held.laid(job.to, claw.R[0]))
            return job if over(job.to) < STANDS else None
        if over(lay) < STANDS:                    # it was only just about to take it: as it lay, so it lies
            return replace(job, to=Place(lay.x, lay.z, lay.yaw, lay.foot, lay.up, lay.kind)) if closed else None
        if not hand.squeezes:
            hand.held = None
        elif hand.held is None:
            hand.took(job.held)
        return None

    def _part(self) -> None:
        """Two hands at one block, and somebody has said stop: each goes on or back along the way that was looked up for it, until both have room
        to move. In the air the one that the block isn't in, or not for sure, opens and leaves. At a row the one with the cue draws it out again,
        and the other one draws out what it has caught, or opens and leaves."""
        h = self._stopped
        if isinstance(h, shot.Shot):
            pusher, catcher = self.hand(h.pusher), self.hand(h.catcher)
            if catcher.squeezes:
                _go_along(catcher, h.draw)
            elif _go_along(catcher, h.down[::-1], h.star.grip.width + 2 * shot.ROOM):
                catcher.held = None
            _go_along(pusher, h.push[::-1])
            return
        if h is None:
            return
        gv, tk = self.hand(h.giver), self.hand(h.taker)
        if gv.squeezes:
            tk.held = None
            _go_along(tk, h.meet.q[::-1], h.wide[1])
        elif tk.squeezes:
            _go_along(gv, h.back.q, h.wide[2])

    def close(self) -> None:
        """Hold still and let go of everything else."""
        self.body.close()
        if self.camera is not None:
            self.camera.close()

    def __enter__(self) -> Duo:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        """Home when all is well; after an error both arms hold where they are and `duo home` is for a person to say."""
        try:
            if kind is None:
                self.home()
        finally:
            self.close()

    def _fold(self, hands: list[Hand]) -> None:
        """Fold up these hands: both at once where their ways keep apart, and else the one first that is then out of the other one's way."""
        why: DuoError | None = None
        while hands:
            jobs = {}
            for hand in hands:
                try:
                    jobs[hand.name] = self._way_home(hand)
                except NoWay as no:               # the other arm stands in its way: then that one goes first
                    why = no
            if not jobs:
                raise why
            if len(jobs) == 2:
                first, second = self._in_order(*jobs.values())
                gates = self._gates(first, second, AIR)
                if gates is not None:
                    tickets = [*self.hand(first.arm).fly(first), *self.hand(second.arm).fly(second, gates=gates)]
                    outcomes = self.body.wait(*tickets)
                    self.hand(first.arm).done(first, outcomes[:len(first.rides)])
                    self.hand(second.arm).done(second, outcomes[len(first.rides):])
                    return
            name, job = next(iter(jobs.items()))
            hand = self.hand(name)
            hand.done(job, self.body.wait(*hand.fly(job)))
            hands = [other for other in hands if other is not hand]

    def _way_home(self, hand: Hand) -> Job:
        """Where the boxes round the other arm leave no room, its exact shape may: two hands at one block are nearer to each other than boxes
        can tell. Never nearer than they stand now."""
        try:
            return hand.plan_home()
        except NoWay as no:
            its, wide = hand.other.q[None], tuple(self.body.state().jaws[h.name] for h in (hand, hand.other))
            held = hand.held, hand.other.held
            for least in PAST:
                if not self._near(hand.name, hand.q[None], its, least, wide, held).any():
                    with suppress(NoWay):
                        return hand.plan_home(past=lambda q, least=least: ~self._near(hand.name, q, its, least, wide, held)[:, 0])
            raise no

    def _in_order(self, a: Job, b: Job) -> tuple[Job, Job]:
        """The same two, the one first with which both are done soonest."""
        return (a, b) if together.who_first(self._too_near(a, b, AIR), STEP, (a.seconds, b.seconds)) == 0 else (b, a)

    def _gates(self, first: Job, second: Job, least: float) -> tuple[Gate, ...] | None:
        """What keeps the second job clear of the first one. None = it has to wait until that one is over and done with."""
        return together.gates(self._too_near(first, second, least), STEP, [(r.name, len(r.q)) for r in first.rides])

    def _too_near(self, a: Job, b: Job, least: float) -> np.ndarray:
        """(n, m) yes or no: with the one on row n * STEP of its job and the other on row m * STEP of its own."""
        q, its = (np.concatenate([ride.q for ride in job.rides])[::STEP] for job in (a, b))
        return self._near(a.arm, q, its, least, (30.0, 30.0))

    def _near(self, arm: str, q: np.ndarray, its: np.ndarray, least: float, wide: tuple[float, float], held: tuple = (None, None)) -> np.ndarray:
        """(n, m) yes or no: this arm in poses q (n, 5) and the other one in poses `its` (m, 5), nearer than that? wide and held: how far
        the jaws are open, and what they hold, this arm's first."""
        if arm == "left":
            return self._arms.too_near(q, its, least=least, open_left=wide[0], open_right=wide[1], held_left=held[0], held_right=held[1])
        return self._arms.too_near(its, q, least=least, open_left=wide[1], open_right=wide[0], held_left=held[1], held_right=held[0]).T

    def _set_down_somewhere(self, hand: Hand) -> bool:
        """Put down what this hand holds on the nearest free spot, on the side it has below when the claw points straight down, turned as it is
        or else any way the hand can turn it. What the eyes have where the hand itself is, or what it holds, isn't there: the arm hides it, and
        it has been moved. False = there is no such spot, by what the eyes say."""
        room = hand.room(skip=hand.held.names)
        inside = room.gaps(hand.rest, hand.held.grip.width, hand.held)[0] < -INTO
        desk = self.desk.without(*(name for name, hit in zip(room.names, inside) if hit))
        aside = _from_under(hand, hand.room(desk=desk, skip=hand.held.names))
        plumb = fk(ik(fk(hand.rest).P, 0.0, roll=hand.rest[4])[0])
        there = hand.held.where(plumb.P[0], plumb.R[0])
        left = SPOTS
        for turn, far in product((0.0, *np.radians([30, -30, 60, -60, 90, -75, 75, 15, -15, 45, -45])), range(0, 200, 25)):
            for way in np.linspace(0, 2 * pi, 1 + far // 8, endpoint=False)[:left]:
                left -= 1
                place = Place(there.x + far * cos(way), there.z + far * sin(way), there.yaw + turn, 0.0, there.up, there.kind)
                try:
                    job = hand.plan_place(place, desk=desk, start=aside[-1])
                except (NoWay, OutOfReach):
                    continue
                if len(aside) > 1:
                    hand.follow(aside)
                try:
                    hand.done(job, self.body.wait(*hand.fly(job)))
                except Dropped as lost:           # then it lies somewhere, and the jaws are empty: no reason to stay out
                    self.body.tell(str(lost))
                return True
        return False

    # ---- from hand to hand
    def pass_across(self, thing: Thing, to: Place, *, giver: str | None = None) -> Landing:
        """One hand takes it, the other takes it over in the air and sets it down, on whichever side `to` wants. The giver flies
        home while the taker carries on; nobody waits who doesn't have to.

        When there is no place in the air where both can have hold of it at once, because both would want it by the same sides, one lays it
        down between the two arms and the other fetches it there."""
        for hand in self.hands:
            if hand.held is not None:
                raise ValueError(f"the {hand.name} hand still holds {hand.held.name}")
        desk = self.desk if any(t.name == thing.name for t in self.desk.things) else replace(self.desk, things=(*self.desk.things, thing))
        desk = replace(desk, things=tuple(thing if t.name == thing.name else t for t in desk.things))
        try:
            h = handover.find(desk, thing.name, to, self.config, {hand.name: hand.rest for hand in self.hands}, giver=giver)
            give, take = self._both_jobs(h, to)
            if why := self.hand(h.giver).refused(give) or self.hand(h.taker).refused(take):
                raise NoWay(why)                  # both set off, or neither
            gates = self._kept_apart(h, give, take)
        except (NoWay, OutOfReach) as no:
            return self._over_the_desk(desk, thing, to, giver, no)
        gv, tk, began = self.hand(h.giver), self.hand(h.taker), self.body.state().t
        gives = gv.fly(give, gates=gates[0], group=give.rides[0].name)
        takes = tk.fly(take, gates=gates[1], group=give.rides[0].name)
        try:
            self._passed(h, give, self.body.wait(*gives), take, self.body.wait(*takes), to)
        except Stopped:
            self._stopped = h
            raise
        return Landing(self.desk.find(thing.name), self.body.state().t - began)

    def _over_the_desk(self, desk: Desk, thing: Thing, to: Place, giver: str | None, no: DuoError) -> Landing:
        """One hand lays it down where the other one reaches it too, and that one carries on. Raises `no` when there is no such place either."""
        self.desk, began, tries = desk, self.body.state().t, 0
        for gv, tk in (self.hands, self.hands[::-1]):
            if giver not in (None, gv.name):
                continue
            for between in self._between(thing, desk):
                if (tries := tries + 1) > TRIES:
                    raise no
                there = put(thing, between)
                moved = replace(desk, things=(*desk.without(thing.name).things, there))
                try:                              # all of it is worked out before anything moves
                    take = gv.plan_pick(thing, to=between, desk=desk)
                    gv.plan_place(between, held=take.held, desk=desk, start=take.ends)
                    fetch = tk.plan_pick(there, to=to, desk=moved)
                    tk.plan_place(to, held=fetch.held, desk=moved, start=fetch.ends)
                except (NoWay, OutOfReach):
                    continue
                gv.pick(thing, to=between)
                gv.place(between)

                def carry_on(hand: Hand) -> None:
                    hand.pick(self.desk.find(thing.name), to=to)
                    hand.place(to)

                jobs = {gv.name: Hand.home, tk.name: carry_on}
                self.both(jobs["left"], jobs["right"])
                return Landing(self.desk.find(thing.name), self.body.state().t - began)
        raise no

    def _between(self, thing: Thing, desk: Desk) -> Iterator[Place]:
        """Free places that both hands reach with ease, lying as it lies now, each in four directions: the nearest to both arms first."""
        kind = {**self.config.kinds, **{k.name: k for k in desk.kinds}}[thing.kind]
        axles = [arm.base.to_desk(np.array([0.0, 0.0, AXLE])) for arm in self.config.arms.values()]
        solids = desk.without(thing.name).solids(tuple({**self.config.kinds, **{k.name: k for k in desk.kinds}}.values()))
        near, far = self.config.desk.reach
        found = []
        for x, z in product(np.arange(min(a[0] for a in axles), max(a[0] for a in axles), 20.0), np.arange(-far, 0.0, 20.0)):
            away = [hypot(x - a[0], z - a[2]) for a in axles]
            if near + 15 < min(away) and max(away) < far - 20:
                found.append((max(away), float(x), float(z)))
        for (_, x, z), turn in product(sorted(found), np.radians([90, 45, 0, -45])):
            place = Place(x, z, float(turn), 0.0, thing.up, thing.kind)
            if not any(overlap(solid(kind, place), s, AIR_ROUND_IT) for s in solids):
                yield place

    def _both_jobs(self, h: Handover, to: Place) -> tuple[Job, Job]:
        """The rides of both hands, without what keeps them apart.

        giver   reach, into, close, offer, then  open, back
        taker   meet, over, close, then  carry, (ease,) open, back off, up"""
        gv, tk = self.hand(h.giver), self.hand(h.taker)
        pick, (fetch, come, leave) = gv.taking(h.fetch, h.gives, h.wide[0]), h.wide
        q, width = h.back.q[0], h.give.width
        back = timed(h.back, gv.arm)
        widths = np.interp(np.linspace(0, 1, len(back)), [0.0, 0.45, 0.85], [leave, leave, 20.0])
        give = gv.job("pass", [
            *(replace(ride, name=name) for ride, name in zip(pick.rides, ("reach", "into", "close"))),
            replace(gv.carry(h.offer, h.gives), name="offer"),
            Ride(np.repeat(q[None], 50, 0), jaws=width + THUMB_FIRST, feel=None, name="open"),
            Ride(back, jaws=widths, feel=2.0, name="back"),
        ], thing=h.gives.name, hold=h.take, ends=gv.arm.home, held=h.gives)
        at, width = h.lay.q[0], h.receive.width
        over = eased(h.meet.q[-1], at, OVER)
        there = replace(to, kind=h.takes.kind.name)
        room = tk.room(skip=(h.takes.name,), at=there, alone=True)
        lay = tk.leaving(h.lay, h.takes, to, *tk.way_out(h.takes, standing(h.takes.grip, h.lay.q[-1]), room))
        take = tk.job("take over", [
            Ride(timed(h.meet, tk.arm), jaws=come, name="meet"),
            Ride(over, jaws=shutting(len(over), come, width + 0.6), feel=2.0, name="over"),
            tk.close(at, h.takes),
            *(replace(ride, name=ride.name.split(": ")[1]) for ride in lay.rides),
        ], thing=h.takes.name, hold=h.takes.grip.hold, ends=lay.ends, held=h.takes, to=to)
        return give, take

    def _kept_apart(self, h: Handover, give: Job, take: Job) -> tuple[tuple[Gate, ...], tuple[Gate, ...]]:
        """The gates of the giver and of the taker.

        The taker comes in when the giver has the block and holds it out. The giver opens its jaws when the taker's hold something. The
        taker leaves with the block as soon as the giver's claw is off it."""
        reach, into, close, offer, open_, back = give.rides
        meet, over, its_close, carry, *_ = take.rides
        fetch, come, leave = h.wide
        # until the giver holds still: it comes, with the block in its jaws from the third ride on
        empty = np.vstack([reach.q, into.q, close.q[:SETS_OFF]])
        moving = offer.q[:int((np.linalg.norm(h.offer.hand - h.offer.hand[-1], axis=1) > ARRIVES).mean() * len(offer.q))]
        q2 = np.vstack([meet.q[::STEP], over.q[-1:]])
        bad = np.vstack([self._near(h.giver, empty[::STEP], q2, AIR, (fetch, come)),
                         self._near(h.giver, moving[::STEP], q2, AIR, (h.give.width, come), (h.gives, None)),
                         np.zeros((1, len(q2)), bool)])
        bad[:, 0] = False                         # where the taker stands now: the giver's ways have been looked up to keep clear of it
        others = [(reach.name, len(reach.q)), (into.name, len(into.q)), (close.name, SETS_OFF), (offer.name, len(offer.q))]
        # and when it lets go: the taker stands there with the block, until the giver's claw is off it
        first = np.vstack([open_.q[:SETS_OFF], back.q])[::STEP]
        late = self._near(h.giver, first, carry.q[::STEP], CLOSER, (leave, h.receive.width), (None, h.takes))
        late[:, 0] = False
        comes, leaves = together.gates(bad, STEP, others), together.gates(late, STEP, [(open_.name, SETS_OFF), (back.name, len(back.q))])
        if comes is None or leaves is None:
            raise NoWay(f"the two arms would be in each other's way with {h.gives.name}")
        there = len(meet.q) + len(over.q) + len(its_close.q)
        in_line = len(meet.q) - h.meet.keep[1]
        return ((Gate(sum(len(r.q) for r in give.rides[:4]), its_close.name, held=True),),
                (*comes, Gate(max(0, in_line), close.name, held=True), Gate(there, open_.name),
                 *(replace(g, row=g.row + there) for g in leaves)))

    def _passed(self, h: Handover, give: Job, gave: list[Outcome], take: Job, took: list[Outcome], to: Place) -> None:
        """What came of it: who holds what now, and where the block is. When something has gone wrong, everything that can be put right is,
        and then Missed, Dropped or Bumped says what it was."""
        gv, tk = self.hand(h.giver), self.hand(h.taker)
        gv.flown = tk.flown = None
        _, _, close, _, open_, back = gave
        _, _, its_close, carry, *_ = took
        if close.why == "until":
            gv.took(h.gives)
        if not (close.why == its_close.why == "until" and open_.why == "done"):
            raise self._called_off(h, give, gave, take, took)
        gv.held, tk.held = None, h.takes
        lay = replace(take, what="place", rides=take.rides[3:])
        if back.why in ("bump", "stuck"):         # the giver has met something after it let go, and that stopped the taker as well
            try:
                tk.done(lay, took[3:])
            except DuoError:
                pass                              # that somebody was touched has to be said before anything else
            gv.follow(np.vstack([give.rides[-1].q[back.row::4], gv.arm.home]))
            raise gv.bumped(back, f"on its way home; the {tk.name} hand {'holds' if tk.held else 'has let go of'} {take.thing}", give.rides[-1])
        try:
            tk.done(lay, took[3:])
        finally:
            if back.why != "done":
                self._fold([gv])

    def _called_off(self, h: Handover, give: Job, gave: list[Outcome], take: Job, took: list[Outcome]) -> DuoError:
        """It hasn't changed hands. The taker leaves the way it came, the giver puts the block back where it was, if it has it, and whoever
        holds nothing folds up. -> what went wrong. Raises Bumped when one of them meets something again: then nobody goes on."""
        gv, tk = self.hand(h.giver), self.hand(h.taker)
        _, _, close, offer, *_ = gave
        tk.jaws(h.wide[1])
        tk.back_up(take, took, max(k for k in range(3) if k == 0 or took[k].row > 0), mm=np.inf)
        if gv.held is None:
            gv.jaws(h.wide[0])
            gv.back_up(give, gave, max(k for k in range(3) if k == 0 or gave[k].row > 0))
            lost = False
        else:
            lost = offer.why == "until" or not gv.take_back(replace(give, rides=give.rides[3:4]), offer)
            if lost:
                gv.held = None
        self._fold([hand for hand in self._out() if hand.held is None])
        where = f"it is no longer in the {gv.name} jaws" if lost else f"the {gv.name} hand holds it" if gv.held else f"{give.thing} is where it was"
        for hand, outcomes in ((gv, gave), (tk, took)):
            if bump := next((o for o in outcomes if o.why in ("bump", "stuck")), None):
                return hand.bumped(bump, f"while it was to change hands; {where}")
        if close.why != "until":
            return Missed(f"the {gv.name} jaws closed to {close.jaws:.0f} mm where {give.thing} should have been")
        return Dropped(f"{give.thing} slipped out of the {gv.name} hand in the air") if lost else Missed(
            f"the {tk.name} jaws closed on nothing in the air; {where}", in_the_air=True)

    # ---- out of the row, and caught
    def push_and_catch(self, cue: Thing, star: Thing, *, by: float | None = None) -> Caught:
        """One hand pushes `star` out of a row with `cue`, the other one catches it on the other side and holds it. by None =
        until it balances over what it lies on. Looks before and after: "caught" means it is in the jaws and nothing else has
        moved. Afterwards each hand holds its block, clear of everything. Raises Missed or Dropped for the cue; and Bumped when either arm
        was touched on any of its rides: then both go off the row, carefully, and stay there with what they hold."""
        before, began = self.look(), self.body.state().t
        s = shot.find(before, before.find(cue.name), before.find(star.name), self.config, {hand.name: hand.rest for hand in self.hands}, by=by)
        pusher, catcher = self.hand(s.pusher), self.hand(s.catcher)
        push, catch = self._shot_jobs(s)
        if why := pusher.refused(push) or catcher.refused(catch):
            raise NoWay(why)                      # both set off, or neither
        rides, group = sum(len(r.q) for r in push.rides[:4]), push.rides[0].name
        ready, has_it = Gate(rides, catch.rides[1].name), Gate(rides + len(push.rides[4].q), catch.rides[3].name, held=True)
        pushed = pusher.fly(push, group=group, gates=[ready, has_it])
        caught = catcher.fly(catch, group=group, gates=[*shot.gates(s, push.rides[:4], catch.rides[:2], self._arms),
                                                        Gate(sum(len(r.q) for r in catch.rides[:2]), push.rides[4].name)])
        try:
            pushed, caught = self.body.wait(*pushed), self.body.wait(*caught)
        except Stopped:
            self._stopped = s
            raise
        pusher.flown = catcher.flown = None
        _, _, has_cue, bring, out, back = pushed
        *_, close, draw = caught
        has_lost_it = "until" in (bring.why, out.why, back.why)
        if has_cue.why == "until" and not has_lost_it:
            pusher.took(s.cue)
        if close.why == "until" and draw.why != "until":
            self._has_it(catcher, s.star)
        both = [(pusher, push, pushed), (catcher, catch, caught)]
        touched = [(hand, ride, o) for hand, job, outcomes in both for ride, o in zip(job.rides, outcomes) if o.why in ("bump", "stuck")]
        if touched or has_cue.why != "until" or has_lost_it and back.why != "until":
            for hand, job, outcomes in sorted(both, key=lambda b: bool(touched) and b[0] is not touched[0][0]):
                self._off_the_row(hand, job, outcomes, s.by)
            if touched:                           # that before anything else; and nobody flies on until somebody says so
                hand, ride, bump = touched[0]
                raise hand.bumped(bump, f"while {star.name} was to be pushed out", ride)
            self._fold([hand for hand in self.hands if hand.held is None])
            raise Dropped(f"{cue.name} slipped out of the {pusher.name} hand") if has_lost_it else Missed(
                f"the {pusher.name} jaws closed on nothing where {cue.name} should have been")
        if catcher.held is None:
            self._once_more(s)
        if back.why == "stopped":                 # it waited there, with the cue in the row, for a catch that didn't come
            pusher.follow(s.push[::-1])
        self.desk = self.desk.without(cue.name, star.name)
        rest = before.without(cue.name, star.name)
        moved = tuple(change.name for change in rest.changes(self.look().without(cue.name, star.name)))
        return Caught(catcher.held is not None and not moved, star.name, moved, self.body.state().t - began)

    def _shot_jobs(self, s: shot.Shot) -> tuple[Job, Job]:
        """The rides of the hand with the cue: reach, into, close, bring, push, back; and of the other one: come, down, over, close, draw."""
        pusher, catcher = self.hand(s.pusher), self.hand(s.catcher)
        with_cue = {"jaws": s.cue.grip.width, "squeeze": ease(s.cue.kind), "until": Until("lost", pusher.gone(s.cue.grip.width))}
        take = pusher.taking(s.fetch, s.cue, s.cue.grip.width + 2 * s.off + 1.5).rides[:3]
        push = pusher.job("push", [*(replace(ride, name=ride.name.split(": ")[1]) for ride in take),
                                   Ride(_steady(pusher, s.bring, 250.0), tol=EXACTLY, name="bring", **with_cue),
                                   Ride(_steady(pusher, s.push, PUSHING), feel=2.0, tol=EXACTLY, name="push", **with_cue),
                                   Ride(_steady(pusher, s.push[::-1], PUSHING), feel=2.0, name="back", **with_cue)],
                          thing=s.cue.name, held=s.cue)
        width, at = s.star.grip.width, s.draw[0]
        wide, over = width + 2 * shot.ROOM, eased(s.down[-1], at, OVER)
        catch = catcher.job("catch", [
            Ride(timed(s.come, catcher.arm), jaws=wide, name="come"),
            Ride(_steady(catcher, s.down, 150.0), jaws=wide, tol=EXACTLY, name="down"),
            Ride(over, jaws=shutting(len(over), wide, width + 0.6), feel=2.0, name="over"),
            catcher.close(at, s.star),
            Ride(_steady(catcher, s.draw, 120.0), jaws=width, squeeze=ease(s.star.kind), feel=2.0,
                 until=Until("lost", catcher.gone(width)), name="draw"),
        ], thing=s.star.name, held=s.star)
        return push, catch

    def _once_more(self, s: shot.Shot) -> None:
        """The jaws have closed on nothing: open, a little farther in, close again, twice. Every miss so far was too far out. Meanwhile the other
        hand keeps everything where it is."""
        hand, width = self.hand(s.catcher), s.star.grip.width
        for farther in (6.0, 10.0):
            hand.jaws(width + 2 * shot.ROOM)
            g = replace(s.star.grip, P=s.star.grip.P - farther * hand.arm.base.axes.T @ s.way)
            try:
                draw = shot.straight(g, s.away, hand.arm)
            except OutOfReach:
                continue
            hand.follow(np.array([hand.q, draw[0]]))
            close, = self.body.wait(self.body.ride(hand.name, hand.close(draw[0], s.star)))
            if close.why == "until":
                self._has_it(hand, s.star)
                hand.follow(draw, jaws=width, squeeze=ease(s.star.kind))
                if self.body.state().jaws[hand.name] < hand.gone(width):
                    hand.held = None
                return
        hand.jaws(width + 2 * shot.ROOM)
        hand.follow(climb(hand.rest, shot.UP, hand.arm))

    def _has_it(self, hand: Hand, held: Held) -> None:
        """Note that this hand has caught it. It lay in the row, and nobody takes it back there."""
        hand.held, self.desk = held, self.desk.without(held.name)

    def _off_the_row(self, hand: Hand, job: Job, outcomes: list[Outcome], by: float) -> None:
        """Something has gone wrong: this hand gets off the row, carefully. A block in its jaws it keeps. On its last ride it was on its way
        out already, so it goes on; from anywhere else it goes back the way it came."""
        last = max(k for k, o in enumerate(outcomes) if k == 0 or o.row > 0)
        q = job.rides[last].q
        if hand.held is None:
            hand.jaws(float(np.max(job.rides[0].jaws)))
        elif last + 1 == len(outcomes):
            if outcomes[last].why != "done":
                hand.follow(np.vstack([q[outcomes[last].row::4], q[-1:]]))
            return
        hand.back_up(job, outcomes, last, mm=by + shot.SHORT_OF_IT + A_FEW_CM)

    # ---- two things at once
    def both(self, left: Callable[[Hand], None], right: Callable[[Hand], None]) -> None:
        """Two jobs at once, kept apart by gates (plan.together). Each is a little program for its hand:

            duo.both(lambda hand: hand.pick(a) and hand.place(there), lambda hand: hand.pick(b))

        Raises what went wrong in the left one, or else in the right one, when both are over."""
        Turns(self.left, self.right, self.body, self._arms).run(left, right)


def _go_along(hand: Hand, way: np.ndarray, open_mm: float = 0.0) -> bool:
    """From where this hand stands to the end of the way (n, 5) that it is on, its jaws as they are or opened so wide first. False = it isn't
    on this way."""
    far = np.abs(way - hand.q).max(1)
    if far.min() > ON_ITS_WAY:
        return False
    if open_mm:
        hand.jaws(max(open_mm, hand.body.state().jaws[hand.name]))
    hand.follow(np.vstack([hand.q, way[int(far.argmin()):]]))
    return True


def _from_under(hand: Hand, room: Room) -> np.ndarray:
    """(n, 5) out from under what lies over the thing in this hand, straight to one side, the shortest way to where it can be lifted. One row = it
    can be right where it is, or nowhere near."""
    claw, arm = fk(hand.rest), hand.arm

    def air(q: np.ndarray) -> np.ndarray:
        return room.gaps(q, hand.held.grip.width, hand.held)

    near = np.minimum(OFF_IT, air(hand.rest)[0] - 1.0)

    for far, way in product((0.0, 15.0, 30.0, 45.0, 60.0), np.linspace(0, 2 * pi, 12, endpoint=False)):
        P = claw.P[0] + np.linspace(0, far, 2 + int(far / 2.5))[:, None] * np.array([cos(way), 0.0, sin(way)])
        try:
            q = np.vstack([hand.rest, line(P[1:], np.full(len(P) - 1, claw.lean[0]), np.full(len(P) - 1, hand.rest[4]), arm)])
        except OutOfReach:
            continue
        up = air(climb(q[-1], LIFT, arm))
        if (air(q) >= near).all() and (up >= near).all() and (up[-1] >= OFF_IT).all():
            return q if far else hand.rest[None]
    return hand.rest[None]


def _steady(hand: Hand, q: np.ndarray, most: float) -> np.ndarray:
    """(n, 5) this path on the clock, the tool point nowhere faster than so many mm/s."""
    P = fk(q).P
    return pace(q, hand.arm.speed, hand.arm.push, hand=P, hand_speed=np.full(len(P), most))
