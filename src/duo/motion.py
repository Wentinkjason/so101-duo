"""A path in, one smooth timed ride out, and the loop that flies it.

Two halves. `pace` puts a path on the clock: every joint inside its speed and its push, at rest at both ends, no jerk. `Loop`
flies rides for both arms at 100 Hz on one bus:

    read all twelve servos -> for each arm: where should it be now, what will it trail by, is it held up, has it touched
    something -> write all twelve goals -> wait for the next tick

What the loop does for every ride, whoever asked for it:

    looks ahead      the servos trail their goals by 30 to 60 ms in a way that can be predicted; the goal is set ahead by that
    waits            a joint that falls behind slows time down for its arm, so the hand stays on its path instead of cutting it
    stops on touch   a joint further off its plan than honest motion explains, three ticks running = hold right there
    keeps the range  no goal outside the joints' ranges, no jaw goal outside the jaws'
    stops when told  the stop flag is looked at every fifth tick; a stop is the same hold

And when something is wrong with a servo (it goes on complaining, or a joint leaves its place while its arm stands still),
both arms hold, the stop flag goes up with that servo's name on it, and nothing starts again before a person has taken it
down.

The loop is a plain object with a `tick` and no thread. In the simulator the caller ticks it, so a test gives the same result
every time. For real it runs in a process of its own (driver.py), because anything else that keeps Python busy for 50 ms in the
same process would leave an arm flying blind (docs/DESIGN.md, 4.1 has the measurement).
"""
from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from duo import kinematics
from duo.bus import serious
from duo.config import COUNTS_PER_RAD
from duo.errors import NotSafe, ServoError, Stopped
from duo.pacing import DT, pace
from duo.pilot import GIVE_UP_AFTER, LONGEST, NEAR, SQUEEZING, WARY_FOR, WRIST, Flight, Pilot

if TYPE_CHECKING:
    from duo.bus import Health, ServoBus
    from duo.config import ArmConfig, Config
    from duo.guard import StopFlag
    from duo.record import Record

__all__ = ["DT", "Body", "Gate", "Lag", "LocalBody", "Loop", "Outcome", "Ride", "State", "Ticket", "Until", "columns", "pace",
           "shaking"]

Ticket = int
"""what `ride` hands back; `wait` takes it"""
FOLDED = 8.0
"""degrees: how near its folded pose an arm must be before its motors may go off"""
REMEMBERED = 500
"""how many rides that are over can still be asked about"""
SHAKES = 3.5
"""mm: a hand that swings further than this to and fro has something loose"""
RINGS = 75, 200
"""ticks before and after a moment in which an arm was halted or pushed that say nothing about its screws"""
COMPLAINS = 5
"""ticks running that a servo has to complain before it is believed"""
MISSES = 3
"""ticks running in which the servos may stay silent before the loop gives up. Each time they have been asked three times
over, so this is 0.2 s without a word. A USB port that hiccups is back by then, and nothing is lost by waiting: nobody is told
anything new, and the servos have reached their last goal after 0.05 s. What lasts longer is a plug or a cable"""
WIDEST, LONGEST_WAIT, FASTER = 200.0, 60.0, 1.5
"""mm between the pads, seconds, and times a joint's speed: more than this nobody can mean"""


# ------------------------------------------------------------------ what goes in and what comes out
@dataclass(frozen=True)
class Until:
    """A reason to end a ride early. Plain data, because it is looked at every tick in another process.

    "touch"  a joint trails by `value` times its measured room, 4 ticks running: a soft feeler, for levelling. Nobody knows
             where such a ride ends, so what was queued behind it isn't flown
    "held"   the jaws have stopped closing with more than `value` mm between them
    "lost"   the jaws have closed to less than `value` mm: what they carried is gone"""

    kind: Literal["touch", "held", "lost"]
    value: float


@dataclass(frozen=True)
class Gate:
    """Don't go past `row` of this ride before the other arm's ride called `other` has gone past its `other_row`.

    This is how two arms share the air: a hand that is held up holds up the other one, instead of being run into. And it is how
    a block changes hands: the giver's "open" waits for the taker's "close" to end with something in the jaws.

    A ride that comes to a shut gate slows down in time and stands on `row`; with a shut gate on row 0 it doesn't begin at
    all, its jaws included. What counts is the newest ride of that name, whether it waits, flies or is over; so give the rides
    of every job names of their own."""

    row: int
    other: str
    other_row: int = -1
    """-1 = until that ride is over"""
    held: bool = False
    """and only if it ended by its own `until`. If it ended any other way, this ride is not flown: its outcome is "stopped" """


@dataclass(frozen=True)
class Ride:
    """One motion of one arm, its clock already in it. One that only moves the jaws has the same row all the way."""

    q: np.ndarray
    """(n, 5) rad, one row every DT"""
    jaws: np.ndarray | float | None = None
    """mm between the pads, for every row or for the whole ride. None = leave them as they are"""
    squeeze: float = 0.0
    """0..1: how hard the jaws pull past that width"""
    feel: float | None = 1.0
    """how much room the reflex gives: 1 = what was measured, 2 = twice that. None = no reflex: only while pushing on purpose"""
    tol: np.ndarray | None = None
    """(5,) rad. The ride is over when every joint is this near its end, or after `settle` seconds of waiting for it"""
    settle: float = 0.3
    until: Until | None = None
    gates: tuple[Gate, ...] = ()
    group: str = ""
    """rides of one group stop together when one of them bumps"""
    name: str = ""
    faster: float = 1.0
    """how many times the speed that its arm is known for a joint may be asked for here. More than 1 only to find out what it
    can do: calibrate.lag"""


@dataclass(frozen=True)
class Outcome:
    """How a ride went."""

    why: Literal["done", "bump", "until", "stuck", "stopped"]
    row: int
    rows: int
    joint: str
    """which joint bumped or got stuck, "" otherwise"""
    q: np.ndarray
    """(5,) rad, where the arm is now"""
    jaws: float
    """mm between the pads now"""
    worst: np.ndarray
    """(5,) rad, the furthest each joint was from its plan"""
    seconds: float
    waited: float
    """seconds by which the ride took longer because a joint was held up"""
    late: int
    """ticks that came more than 3 ms late"""


@dataclass(frozen=True)
class State:
    """Both arms at one moment, by arm name."""

    t: float
    q: Mapping[str, np.ndarray]
    jaws: Mapping[str, float]
    jaws_goal: Mapping[str, float]
    flying: Mapping[str, str]
    """name of the ride each arm is on, "" = standing still"""
    awake: Mapping[str, bool]
    health: Mapping[int, Health] = field(default_factory=dict)
    """what each servo last said about itself, by its number: one servo every sixth tick"""
    rest: Mapping[str, np.ndarray] = field(default_factory=dict)
    """(5,) rad: where each arm will stand when it has flown all it was given. Its next ride has to begin there, and not at `q`: an arm
    that is stopped while it is fast swings 4 to 7 degrees past the place where it holds"""


class Body(Protocol):
    """Both arms, as everything above this file sees them: LocalBody in the simulator, driver.Driver for real."""

    record: Record | None
    """where the ticks go: set it when a job begins, None when it is over"""

    def ride(self, arm: str, ride: Ride) -> Ticket:
        """Start it and come back at once. A ride that is given while the arm still flies another follows it."""
        ...

    def jaws(self, arm: str, mm: float, *, squeeze: float = 0.0, until: Until | None = None, seconds: float = 0.7,
             name: str = "", gates: tuple[Gate, ...] = (), group: str = "") -> Ticket:
        """Move only the jaws, wherever the arm is then. Over as soon as they have arrived or stopped, `seconds` at the
        latest: a ride that stands still takes all its rows, this doesn't. The last three as for a Ride; a gate here is on row
        0."""
        ...

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        """Until all of these are over. Raises Stopped or DriverGone; a bump is in the outcome, not an exception."""
        ...

    def state(self) -> State:
        """The newest reading, at most one tick old. Costs nothing."""
        ...

    def wake(self, arm: str) -> None:
        """Motors on, holding right here. Jaws that were squeezing something when the last run ended go on squeezing."""
        ...

    def limp(self, arm: str) -> None:
        """Motors off. Refused (NotSafe) unless the arm is folded up at home."""
        ...

    def hold(self) -> None:
        """Both arms stop where they are, now."""
        ...

    def close(self) -> None:
        """Brake, hold, let go of the port. Motors stay on."""
        ...


# ------------------------------------------------------------------ what a joint trails by
class Lag:
    """By how much a joint trails its goal, from how it moves and what it carries."""

    STICK = 0.092
    """rad/s: from about this speed on, friction is all there"""

    def __init__(self, weights: np.ndarray) -> None:
        """(5, 8), one row a joint: constant, speed, tanh(speed), sin and cos of the three links' slopes, push,
        speed*|speed|."""
        self.weights = np.asarray(weights, float)

    def lead(self, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        """(5,) rad to add to a goal so that the joints are where they should be one tick from now."""
        return (self.features(q, v, a)[0] * self.weights).sum(1)

    @staticmethod
    def features(q: np.ndarray, v: np.ndarray, a: np.ndarray) -> np.ndarray:
        """(n, 5, 8), what the weights multiply. Used by `lead` and by calibrate.lag."""
        q, v, a = (np.atleast_2d(np.asarray(x, float)) for x in (q, v, a))
        upper = q[:, 1]
        fore = upper + q[:, 2]
        claw = fore + q[:, 3]
        f = np.empty((*q.shape, 8))
        f[:, :, 0], f[:, :, 1], f[:, :, 2] = 1.0, v, np.tanh(v / Lag.STICK)
        f[:, :, 3], f[:, :, 4], f[:, :, 5] = np.sin(upper)[:, None], np.cos(fore)[:, None], np.cos(claw)[:, None]
        f[:, :, 6], f[:, :, 7] = a, v * np.abs(v)
        return f


# ------------------------------------------------------------------ the loop
class Loop:
    """100 times a second, both arms."""

    def __init__(self, bus: ServoBus, config: Config, *, stop: StopFlag | None = None, record: Record | None = None) -> None:
        """Reads once and moves nothing. An arm whose motors are on already, because a run before this one ended badly, goes on
        holding where it stands."""
        if list(bus.ids) != [i for arm in config.arms.values() for i in arm.ids]:
            raise ValueError("the bus has to have the servos of both arms, in the order of the config")
        self.bus, self.stop_flag, self.record = bus, stop, record
        self.pilots = {name: Pilot(arm, Lag(arm.lag), 6 * k) for k, (name, arm) in enumerate(config.arms.items())}
        self.outcomes: OrderedDict[Ticket, Outcome] = OrderedDict()
        self.called_off: dict[Ticket, str] = {}
        """rides that ended because somebody asked for a stop, and who"""
        self.ended: deque[Ticket] = deque(maxlen=REMEMBERED)
        """rides that are over, newest last; the driver takes them from here"""
        self.health: dict[int, Health] = {}
        self.stopped = ""
        """who asked for the stop that is in force, or what is wrong with a servo; "" = nobody and nothing"""
        self._flights: OrderedDict[Ticket, tuple[Pilot, Flight]] = OrderedDict()
        self._complaining: dict[int, int] = {}
        """ticks running that a servo has complained, by its number"""
        self._tickets = self._ticks = self._misses = 0
        self._start = self._last = self.t = bus.clock()
        self._read()
        on = bus.powered()
        for name, p in self.pilots.items():
            if on[p.first:p.first + 6].all():
                self.wake(name)

    # ---- asking for something
    def submit(self, arm: str, ride: Ride) -> Ticket:
        """Queue a ride. Refuses (ValueError) one that doesn't begin where the arm will be, or that no arm should fly."""
        p = self._ready(arm)
        for what in wrong_with(ride, p.arm, p.ends()):
            raise ValueError(what)
        return self._queue(p, ride)

    def submit_jaws(self, arm: str, mm: float, squeeze: float, until: Until | None, seconds: float, name: str = "",
                    gates: tuple[Gate, ...] = (), group: str = "") -> Ticket:
        """Queue a move of the jaws alone. Refuses nonsense, as `submit` does."""
        p = self._ready(arm)
        if any(gate.row for gate in gates):
            raise ValueError("a move of the jaws alone can only have gates on row 0")
        if not 0 < seconds <= LONGEST_WAIT:
            raise ValueError(f"the jaws can't take {seconds} seconds")
        where = np.repeat(p.ends()[None], max(2, round(seconds / DT)), 0)
        ride = Ride(where, jaws=mm, squeeze=squeeze, feel=None, until=until, gates=gates, group=group, name=name or "jaws")
        for what in wrong_with(ride, p.arm, p.ends()):
            raise ValueError(what)
        return self._queue(p, ride, only_jaws=True)

    def outcome(self, ticket: Ticket) -> Outcome | None:
        """How it went, or None while it still flies or waits its turn."""
        if ticket not in self.outcomes and ticket not in self._flights:
            raise ValueError(f"nobody was given ticket {ticket}, or it was too long ago")
        return self.outcomes.get(ticket)

    def state(self) -> State:
        """Both arms as they were at the last tick."""
        arms = self.pilots.items()
        return State(t=self.t, q={n: p.at.copy() for n, p in arms}, jaws={n: p.arm.jaws.to_mm(p.grip) for n, p in arms},
                     jaws_goal={n: p.arm.jaws.to_mm(p.grip_goal) for n, p in arms},
                     flying={n: p.flight.name if p.flight else "" for n, p in arms}, awake={n: p.awake for n, p in arms},
                     health=dict(self.health), rest={n: p.ends().copy() for n, p in arms})

    # ---- motors on, off, and holding
    def wake(self, arm: str) -> None:
        """Motors on, holding right here: the first goal is where each joint is, so nothing jumps. Only jaws that are powered
        and squeeze something keep the goal they have."""
        p = self._pilot(arm)
        if p.awake:
            return
        before = self._last
        self._read()
        self._last = before                       # an arm that flies meanwhile has to hear how long all this took
        told, on = (values[p.first + 5] for values in (self.bus.goals(), self.bus.powered()))
        p.grip_goal, p.held_at = float(told), p.grip if on and p.grip - told > SQUEEZING else None
        p.stand()
        p.stop_jaws()
        p.stay()
        p.awake = True
        try:
            self._write()                         # the goals first, and the motors only when they have them
            self.bus.gains(p.arm.ids[:5], p.arm.gains.p_move, p.arm.gains.d_move)
            self.bus.torque(True, p.arm.ids)
            self._write()
        except ServoError:
            p.awake = False
            raise
        p.wary = self.bus.clock() + WARY_FOR      # the joints may twitch now

    def limp(self, arm: str) -> None:
        """Motors off. Refused unless the arm is folded up, flies nothing and holds nothing."""
        p = self._pilot(arm)
        if not p.awake:
            return
        self._read()
        off = np.degrees(np.abs(p.at - p.arm.home)[:4])
        if p.flight or p.queue or off.max() > FOLDED:
            joint = kinematics.JOINTS[int(off.argmax())]
            raise NotSafe(f"the {arm} arm isn't folded up ({joint} {off.max():.0f} degrees off), so its motors stay on: it would "
                          "fall")
        if p.holds:
            raise NotSafe(f"the {arm} jaws hold something, so their motor stays on: it would fall")
        self.bus.gains(p.arm.ids[:5], p.arm.gains.p_rest, p.arm.gains.d_rest)
        self.bus.torque(False, p.arm.ids)
        p.awake = False

    def hold(self, why: str = "") -> None:
        """Both arms: goal = where each joint is, plus what it hangs by. Jaws that hold something go on squeezing it, all
        others stop at the width they have. Rides under way end as "stopped"."""
        for p in self.pilots.values():
            for f in [p.flight, *p.queue] if p.flight else p.queue:
                self.called_off[f.ticket] = why or "a hold"
            self._halt(p)
        self._write()

    # ---- one round
    def tick(self) -> None:
        """One round: read, decide, write, nap. Reads before it decides and decides before it writes, so a touch is answered
        in the tick it is felt."""
        left = self.round()
        if left > 0:
            self.bus.nap(left)

    def round(self) -> float:
        """A tick without the nap at its end. -> how long that has to be, seconds"""
        try:
            took = self._read()
        except ServoError:
            self._misses += 1
            if self._misses > MISSES:
                raise
            return self._until_next()
        self._misses = 0
        self._listen_to_servos()
        if self._ticks % 5 == 0:
            self._look_at_flag()
        for p in self.pilots.values():
            if p.awake:
                self._steer(p, took)
        self._write()
        self._ask_how_they_are()
        if self.record is not None:
            self.record.tick(self._row())
        return self._until_next()

    def _until_next(self) -> float:
        """Seconds until the next tick is due."""
        self._ticks += 1
        left = self._start + self._ticks * DT - self.bus.clock()
        if left < -LONGEST:                       # a stall is dropped, not chased
            self._start -= left
        return left

    def _read(self) -> float:
        """Take the newest positions. -> how long it has been since the last ones, seconds"""
        raw = self.bus.read()
        self.t = self.bus.clock()
        for p in self.pilots.values():
            p.see(raw)
        took, self._last = self.t - self._last, self.t
        return max(0.002, took)

    def _write(self) -> None:
        """Send the goals of every arm that is awake. nan = leave that servo alone."""
        goal = np.full(len(self.bus.ids), np.nan)
        for p in self.pilots.values():
            if p.awake:
                goal[p.first:p.first + 6] = p.goal
        self.bus.write(goal)

    def _look_at_flag(self) -> None:
        if self.stop_flag is None:
            return                                # nobody can take it down: a stop of our own stays in force
        if not self.stop_flag.is_up():
            self.stopped = ""
        elif not self.stopped:
            self.stopped = self.stop_flag.why()
            self.hold(self.stopped)

    def _listen_to_servos(self) -> None:
        """Every answer of a servo carries its complaints. One that goes on complaining may have switched its motor off: then
        both arms hold."""
        faults = self.bus.faults
        self._complaining = {id: self._complaining.get(id, 0) + 1 for id in faults}
        for id, words in faults.items():
            if id in self.health:
                self.health[id] = replace(self.health[id], fault=words)
            if self._complaining[id] < COMPLAINS:
                continue
            arm, p, k = next((n, p, p.arm.ids.index(id)) for n, p in self.pilots.items() if id in p.arm.ids)
            if p.awake and (wrong := serious(words, jaws=k == 5)):
                if k < 5:
                    p.loose[k] = True
                self._trouble(f"servo {id} (the {arm} arm's {(*kinematics.JOINTS, 'jaws')[k]}) reports: {wrong}")

    def _ask_how_they_are(self) -> None:
        """Every sixth tick one servo says how hard it pushes, how hot it is and what voltage it gets. A wrist that may be
        asleep is asked at once."""
        turn = [self.bus.ids[self._ticks // 6 % len(self.bus.ids)]] if self._ticks % 6 == 5 else []
        for p in self.pilots.values():
            p.wrist_load = None
            if p.doubt and p.flight:
                turn.insert(0, p.arm.ids[WRIST])
        for id in turn:
            try:
                self.health[id] = self.bus.health(id)
            except ServoError:
                continue                          # it answers all the same when it is asked where it is: that is what counts
            for p in self.pilots.values():
                if p.doubt and id == p.arm.ids[WRIST]:
                    p.wrist_load = self.health[id].load

    def _trouble(self, why: str) -> None:
        """Something is wrong with an arm. Both hold, and nothing starts again by itself: the stop flag goes up, and a person
        has to see to it."""
        if self.stopped:
            return
        self.stopped = why
        self.hold(why)
        try:
            if self.stop_flag is not None:
                self.stop_flag.up(why)
        except OSError:                           # a flag that can't be put up can't be taken down either
            self.stop_flag = None

    def _steer(self, p: Pilot, took: float) -> None:
        """One arm's tick, `took` seconds after the last one: the ride it is on, or the next one, or stay."""
        h = min(took, LONGEST)
        if p.flight is None:
            self._next(p, h)
        f = p.flight
        if f is None:
            if (joint := p.idle(self.t, h)) is not None:
                self._trouble(f"servo {p.arm.ids[joint]} (the {p.arm.name} arm's {kinematics.JOINTS[joint]}) has left its place: "
                              "it has let go, or somebody pushes the arm")
            return
        gates = self._gates(p, f, h)
        over = ("stopped", "") if gates is None else p.fly(self.t, took, gates)
        if over is None:
            return
        why, joint = over
        if why == "done":
            p.rest, p.fading = f.q[-1].copy(), True
            self._end(p, f, why)
            if p.flowing is not None:
                self._next(p, h)
        elif why == "until" and f.ride.until.kind != "touch":
            p.rest, p.beside = p.plan.copy(), np.zeros(5)
            self._end(p, f, why)
            p.stay()
        else:                                     # it has met something, or can't go on: hold right here
            self._end(p, f, why, joint)
            p.stand()
            self._halt(p)
            if why == "bump" and f.ride.group:
                self._stop_group(self._other(p), f.ride.group)

    # ---- rides come and go
    def _pilot(self, arm: str) -> Pilot:
        if arm not in self.pilots:
            raise ValueError(f'there is no arm called "{arm}"')
        return self.pilots[arm]

    def _ready(self, arm: str) -> Pilot:
        """The arm, when it can be given something to do."""
        p = self._pilot(arm)
        if self.stopped:
            self._look_at_flag()                  # it may have come down since the last tick
        if self.stopped:
            raise Stopped(f"stopped ({self.stopped}): both arms hold still")
        if not p.awake:
            raise NotSafe(f"the {arm} arm is limp: wake it first")
        return p

    def _queue(self, p: Pilot, ride: Ride, *, only_jaws: bool = False) -> Ticket:
        self._tickets += 1
        f = Flight(self._tickets, ride, p.arm, only_jaws=only_jaws)
        self._flights[f.ticket] = (p, f)
        p.queue.append(f)
        while len(self.outcomes) > REMEMBERED:
            old, _ = self.outcomes.popitem(last=False)
            self._flights.pop(old)
            self.called_off.pop(old, None)
        return f.ticket

    def _next(self, p: Pilot, h: float) -> None:
        """Begin the ride that waits first in line, unless it has a gate on its first row that is shut."""
        flowing, p.flowing = p.flowing, None
        if not p.queue:
            return
        f = p.queue[0]
        doors = [self._open(p, gate) for gate in f.ride.gates if gate.row == 0]
        if None not in doors and not all(doors) and self._patient(p, f, h):
            return
        p.queue.popleft()
        if not all(doors) or not p.begin(f, self.t, flowing):
            self._end(p, f, "stopped")
            self._halt(p)

    def _end(self, p: Pilot, f: Flight, why: str, joint: str = "") -> None:
        """Note how a ride went."""
        width = p.arm.jaws.to_mm(p.grip)
        self.outcomes[f.ticket] = Outcome(why=why, row=int(f.row), rows=f.rows, joint=joint, q=p.at.copy(), jaws=width,
                                          worst=f.worst, seconds=f.seconds, waited=f.waited, late=f.late)
        self.ended.append(f.ticket)
        f.close(why)
        if p.flight is f:
            p.flight = None

    def _halt(self, p: Pilot) -> None:
        """Everything this arm was given ends here, as "stopped". If it was under way, it holds where it is."""
        if p.flight is not None:
            self._end(p, p.flight, "stopped")
            p.stand()
        p.stop_jaws()
        while p.queue:
            self._end(p, p.queue.popleft(), "stopped")
        if p.awake:
            p.stay()

    def _stop_group(self, p: Pilot, group: str) -> None:
        """The other one of two hands that work together has bumped: this one stops as well."""
        if p.flight is not None and p.flight.ride.group == group:
            self._halt(p)
        waiting = list(p.queue)
        first = next((k for k, f in enumerate(waiting) if f.ride.group == group), len(waiting))
        for f in waiting[first:]:
            p.queue.remove(f)
            self._end(p, f, "stopped")

    # ---- gates
    def _other(self, p: Pilot) -> Pilot:
        return next(other for other in self.pilots.values() if other is not p)

    def _gates(self, p: Pilot, f: Flight, h: float) -> float | None:
        """How fast this ride's time may run so that it can still stop before every gate that is shut. None = it stands at one
        that will never open."""
        slowest, lost = 1.0, False
        for k, gate in enumerate(f.ride.gates):
            if f.row > gate.row or (opened := self._open(p, gate)):
                continue
            slowest, lost = min(slowest, f.stop_by(k, h)), lost or opened is None
        if slowest > 1e-3:
            return slowest
        return 0.0 if not lost and self._patient(p, f, h) else None

    def _patient(self, p: Pilot, f: Flight, h: float) -> bool:
        """May this ride go on standing at its gate? Not for ever, when nobody moves who could open it."""
        other = self._other(p).flight
        f.at_gate = f.at_gate + h if other is None or other.rate < 1e-3 else 0.0
        return f.at_gate < GIVE_UP_AFTER

    def _open(self, p: Pilot, gate: Gate) -> bool | None:
        """May a ride go past this gate? None = never any more, because what it waits for has ended in another way."""
        f = next((f for who, f in reversed(self._flights.values()) if who is not p and f.name == gate.other), None)
        if f is None:
            return False
        if not f.over:
            return not gate.held and 0 <= gate.other_row < f.row and f.begun
        good = f.over == "until" if gate.held else f.over in ("done", "until") or 0 <= gate.other_row < f.row
        return True if good else None

    def _row(self) -> np.ndarray:
        """One line of the record: see `columns`."""
        row = [[self.t]]
        for p in self.pilots.values():
            plan, goal, jaws = p.at, p.at, p.grip      # a limp arm is meant to be where it is
            if p.awake:
                plan, goal, jaws = p.plan, (p.goal[:5] - p.arm.zero) / COUNTS_PER_RAD, p.goal[5]
            row += [plan, goal, [jaws], p.at, [p.grip, p.flight.rate if p.flight else 1.0]]
        return np.concatenate(row)


def wrong_with(ride: Ride, arm: ArmConfig, begins: np.ndarray) -> Iterator[str]:
    """What speaks against flying this ride from where the arm will be by then (`begins`), each as one sentence. This is the
    last look before the motors: whoever made the ride may have made a mistake."""
    q = np.atleast_2d(np.asarray(ride.q, float))
    if q.shape[1:] != (5,) or not len(q) or not np.isfinite(q).all():
        yield "a ride needs rows of five joint angles"
        return
    away = np.abs(q[0] - begins)
    if away.max() > NEAR:
        yield (f"this ride begins {np.degrees(away.max()):.0f} degrees from where the {arm.name} arm will be "
               f"({kinematics.JOINTS[int(away.argmax())]})")
    # A joint that hangs outside its range may come in from there, and not go back out.
    out, hangs = (np.maximum(np.maximum(arm.low - way, way - arm.high), 0.0) for way in (q, begins))
    worse = (out - np.minimum.accumulate(out, axis=0)).max(0)
    worse = np.maximum(worse, out[0] - hangs - 0.01)
    if worse.max() > 1e-3:
        yield f"this ride takes the {arm.name} arm's {kinematics.JOINTS[int(worse.argmax())]} out of its range"
    if not 1 <= ride.faster <= FASTER:
        yield f"no joint is asked for {ride.faster} times its speed"
        return
    fast = np.abs(np.diff(q, axis=0)).max(0) / DT if len(q) > 1 else np.zeros(5)
    if (fast > 1.05 * ride.faster * arm.speed).any():
        k = int((fast / arm.speed).argmax())
        yield (f"this ride turns the {arm.name} arm's {kinematics.JOINTS[k]} at {np.degrees(fast[k]):.0f} degrees a second, and it "
               f"can do {np.degrees(arm.speed[k]):.0f}: `pace` has to be asked first")
    if any(not 0 <= gate.row < len(q) for gate in ride.gates):
        yield "this ride has a gate on a row that it doesn't have"
    mm = np.asarray(0.0 if ride.jaws is None else ride.jaws, float)
    if mm.shape not in ((), (len(q),)) or not ((mm >= 0) & (mm <= WIDEST)).all():
        yield f"the jaws can't be {ride.jaws} mm wide"
    if not 0 <= ride.squeeze <= 1:
        yield f"a squeeze goes from 0 to 1, not {ride.squeeze}"
    if ride.feel is not None and not 0 < ride.feel < np.inf:
        yield f"the reflex can't give {ride.feel} times its room"
    if not 0 <= ride.settle <= LONGEST_WAIT or ride.tol is not None and not (np.asarray(ride.tol, float) >= 0).all():
        yield "a ride can't wait for its joints like that"
    if ride.until is not None and (ride.until.kind not in ("touch", "held", "lost") or not np.isfinite(ride.until.value)):
        yield f"no ride can end on {ride.until}"


def columns(arm: str) -> dict[str, slice | int]:
    """Where one arm's numbers stand in a row of the record (record.Record.tick). Joints in rad, the jaws in raw counts, because
    what they are told lies past what they hold:

        t, then for left and right: plan (5), goal (5), jaws_goal, at (5), jaws, rate (how fast its time ran, 0 to 1)"""
    first = 1 + 18 * ("left", "right").index(arm)
    return {"t": 0, "plan": slice(first, first + 5), "goal": slice(first + 5, first + 10), "jaws_goal": first + 10,
            "at": slice(first + 11, first + 16), "jaws": first + 16, "rate": first + 17}


class LocalBody:
    """A Body whose loop runs right here, one tick at a time, while somebody waits. For the simulator and the tests."""

    def __init__(self, loop: Loop) -> None:
        self.loop = loop

    @property
    def record(self) -> Record | None:
        """Where the ticks go: set it when a job begins, None when it is over."""
        return self.loop.record

    @record.setter
    def record(self, record: Record | None) -> None:
        self.loop.record = record

    def ride(self, arm: str, ride: Ride) -> Ticket:
        return self.loop.submit(arm, ride)

    def jaws(self, arm: str, mm: float, *, squeeze: float = 0.0, until: Until | None = None, seconds: float = 0.7,
             name: str = "", gates: tuple[Gate, ...] = (), group: str = "") -> Ticket:
        return self.loop.submit_jaws(arm, mm, squeeze, until, seconds, name, gates, group)

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        while any(self.loop.outcome(ticket) is None for ticket in tickets):
            self.loop.tick()
        raise_if_stopped(tickets, self.loop.called_off)
        return [self.loop.outcomes[ticket] for ticket in tickets]

    def state(self) -> State:
        return self.loop.state()

    def wake(self, arm: str) -> None:
        self.loop.wake(arm)

    def limp(self, arm: str) -> None:
        self.loop.limp(arm)

    def hold(self) -> None:
        self.loop.hold()

    def close(self) -> None:
        """Brake, hold, let go of the bus. Motors stay on."""
        self.loop.hold("closing")
        self.loop.bus.close()


def raise_if_stopped(tickets: Sequence[Ticket], called_off: Mapping[Ticket, str]) -> None:
    """Raises Stopped when one of these rides ended because somebody asked for it."""
    for ticket in tickets:
        if ticket in called_off:
            raise Stopped(f"stopped ({called_off[ticket]}): both arms hold still, motors on")


def shaking(log: np.ndarray, arm: ArmConfig) -> float:
    """How far the hand swung to and fro while it should have stood or flown evenly, mm. Above SHAKES something is loose: look
    at the screws before anything else. `log` = the ticks of one job, for both arms (see `columns`).

    What counts is swinging that goes on for half a second, 4.5 to 16 times a second: an arm like this one rings at 5 to 8. A
    single jump, such as waking up, isn't shaking. Nor is what comes after a touch or a stop: the best of arms rings then."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d      # here and not above: the loop's process needs none of it
    from scipy.signal import butter, sosfiltfilt

    if len(log) < 150:
        return 0.0
    where = columns(arm.name)
    off = kinematics.fk(log[:, where["at"]]).P - kinematics.fk(log[:, where["plan"]]).P
    swing = np.linalg.norm(sosfiltfilt(butter(4, [4.5, 16], "band", fs=1 / DT, output="sos"), off, axis=0), axis=1)
    lasting = minimum_filter1d(maximum_filter1d(swing, 15), 50)
    lasting[:60] = 0.0
    halted = np.flatnonzero((np.abs(np.diff(log[:, where["plan"]], axis=0)) > 2 * FASTER * arm.speed * DT).any(1))      # its plan leapt to where it was
    for k in halted:
        lasting[max(0, k - RINGS[0]):k + RINGS[1]] = 0.0
    return float(lasting.max())
