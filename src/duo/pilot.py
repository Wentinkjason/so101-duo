"""One arm in the loop: the ride it is on, tick by tick. motion.Loop has two of these and does everything that concerns both.

A tick goes: where should the joints be now (`Flight.now`), how far off are they, has the ride got what it was waiting for,
has a joint touched something, and then the goals for the servos, set ahead by what they will trail. Last comes how fast time
runs until the next tick: slower when a joint can't keep up or when a gate ahead is still shut. """
from __future__ import annotations

from collections import deque
from dataclasses import replace
from math import sqrt
from typing import TYPE_CHECKING

import numpy as np

from duo.config import COUNTS_PER_RAD
from duo.kinematics import JOINTS
from duo.pacing import DT

if TYPE_CHECKING:
    from duo.config import ArmConfig
    from duo.motion import Lag, Ride

# A tick that comes late: from when on it counts as late, what it is treated as at most, and for how long after it a joint may be
# further off (seconds).
LATE, LONGEST, SPARE_FOR = 0.003, 0.05, 0.2
# A joint that falls behind: up to the first angle time runs at full speed, at the second it stands still.
SLOW_AT, STOP_AT = np.radians(4.0), np.radians(11.4)
# The slow correction: how fast a standing error is pulled in (a second), how far at most, and the speed at which it lets go.
PULL, PULL_MOST, PULL_SPEED = 9.0, np.radians(5.3), np.radians(9.7)
GOOD_ENOUGH = 0.003
"""rad, two counts: an arm that stands still isn't corrected any further, or it would creep to and fro"""
# An arm that stands still: it may take this long to come to rest (s). After that a joint this far from its place, for this many
# ticks running, has left it. In four hours of recorded flights no healthy joint ever stood more than 3 degrees off.
SETTLES, MOVED, MOVED_TICKS = 0.3, np.radians(5.0), 5
FOLLOW = np.radians(2.0)
"""and from then on its goal is never further from it than this. It has to be more than a joint sags under the arm's weight,
or the goal would follow it down"""
ALL = np.ones(5, bool)
# A joint that stands still though it should move: wake it after, give up after (seconds); how it is nudged, tick by tick.
WAKE_AFTER, GIVE_UP_AFTER = 1.2, 25.0
NUDGES = np.radians(np.repeat([-5.3, 5.3, -2.6, 2.6, 0.0], 10))
# The reflex: how many ticks running; and for how long an arm that sets off, or has just woken up, gets twice the room (seconds).
TOUCH_TICKS, FEELER_TICKS = 3, 4
WARY_FOR = 0.5
RUNS_ON, REMEMBERS = 0.012, 12
"""a joint may be as far ahead of its plan as it goes in so many seconds at the speed it had; and for how many ticks that is remembered"""
ROOM_MOST = np.radians(10.0)
"""whatever widens the reflex's room, it never gets past this: a touch has to be felt before time stands still"""
GONE = np.radians(17.0)
"""further off than a joint can get by pushing, since time stands still at 11.4 degrees: it has gone the other way, so it
falls or is pushed itself. That ends a ride without a reflex, too"""
WRIST, PUSHES = 3, 0.05
"""which joint that is; and from what share of its strongest push on a servo is awake"""
# Jaws: what counts as standing still (counts a tick), for how many ticks, and how long they may take to set off (seconds).
STILL, STILL_TICKS, SET_OFF = 1.5, 5, 0.25
SQUEEZING = 25.0
"""counts between what the jaws are told and where they are, from which on they hold something"""
SLIPPED = 40.0
"""counts that jaws which held something have closed since: then it is gone"""
OPENING = 4000.0
"""counts a second that the goal of opening jaws runs at: faster than they can follow"""
NEAR = 0.06
"""rad: a ride may begin this far from where the arm is meant to be just then"""
FADE = 0.3
"""seconds over which that difference goes away"""
CREEP = 0.15
"""rad/s: how fast a joint that hangs outside its range is drawn in"""


class Flight:
    """One ride that waits or flies: how far it has come, and what has happened to it so far."""

    def __init__(self, ticket: int, ride: Ride, arm: ArmConfig, *, only_jaws: bool = False) -> None:
        self.ticket, self.ride, self.only_jaws = ticket, ride, only_jaws
        self.name = ride.name or f"ride {ticket}"
        asked = np.atleast_2d(np.asarray(ride.q, float))
        self.q = np.clip(asked, arm.low, arm.high)
        self.starts = asked[0].copy()
        """(5,) where it is meant to begin: outside the range, for a joint that hangs there"""
        self.rows = rows = len(self.q)
        self.v = np.gradient(self.q, DT, axis=0) if rows > 1 else np.zeros((1, 5))
        # Rows that set off or turn at once ask for a push that no joint has, and the lag model would kick the goal for it.
        most = arm.push * ride.faster
        self.a = np.clip(np.gradient(self.v, DT, axis=0), -most, most) if rows > 2 else np.zeros((rows, 5))
        self.jaws: np.ndarray | None = None
        """(rows,) raw counts"""
        if ride.jaws is not None:
            widths, which = np.unique(np.broadcast_to(np.asarray(ride.jaws, float), (rows,)), return_inverse=True)
            self.jaws = np.array([arm.jaws.to_counts(mm, ride.squeeze) for mm in widths])[which]
        self.ease = np.minimum(0.7 * DT * (arm.push / np.maximum(np.abs(self.v), 1e-6)).min(1), 1.0)
        """(rows,) by how much the speed of time may change in a tick on each row without asking a joint for too much push"""
        self.brakes = [np.r_[2 * np.cumsum(self.ease[:gate.row][::-1])[::-1], 0.0] for gate in ride.gates]
        """for every gate (its row + 1,): the speed of time, squared, that can be taken off between a row and the gate's"""
        self.row, self.rate, self.change = 0.0, 1.0, 0.0
        """where it is, how fast its time runs (1 = as planned), and by how much that changes, a second"""
        self.begun = False
        self.over = ""
        """how it ended, as in motion.Outcome.why"""
        self.came: float | None = None
        self.worst = np.zeros(5)
        self.seconds = self.waited = self.frozen = self.at_gate = 0.0
        self.late = 0
        self.nudges: deque[tuple[int, float]] = deque()

    def now(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where the joints should be at this tick, how fast they go, and how hard they are pushed."""
        i = int(self.row)
        part = self.row - i
        q = self.q[i] if part == 0 else self.q[i] * (1 - part) + self.q[i + 1] * part
        return q, self.v[i] * self.rate, self.a[i] * self.rate ** 2 + self.v[i] * self.change

    def stop_by(self, gate: int, h: float) -> float:
        """How fast time may run now, so that it comes to a stand on the row of this (shut) gate: as if braking evenly from
        here on, down to the last tick."""
        row, left = self.ride.gates[gate].row, self.brakes[gate]
        if self.row >= row:
            return 0.0
        i = int(self.row)
        room, e = left[i] + (self.row - i) * (left[i + 1] - left[i]), self.ease[i]
        return min(1.0, 0.5 * (sqrt(e * e + 4 * room) - e), (row - self.row) * DT / h)

    def close(self, why: str) -> None:
        """It is over. Its rows are let go of: only its name, and how far it came, is still asked for."""
        self.over = why
        self.q, self.v, self.a, self.jaws, self.brakes = self.q[-1:].copy(), np.zeros((1, 5)), np.zeros((1, 5)), None, []
        self.ride = replace(self.ride, q=self.q, jaws=None)


class Pilot:
    """One arm: what it flies, what waits behind that, and what its joints did last."""

    def __init__(self, arm: ArmConfig, lag: Lag, first: int) -> None:
        """`first` = where this arm's six servos begin on the bus."""
        self.arm, self.lag, self.first = arm, lag, first
        self.flight: Flight | None = None
        self.queue: deque[Flight] = deque()
        self.awake = False
        self.at, self.was = np.zeros(5), np.zeros(5)
        """rad: where the joints are, and where they were a tick ago"""
        self.grip = self.grip_was = self.grip_goal = 0.0
        """raw counts: the same for the jaws, and what they are told"""
        self.held_at: float | None = None
        """raw counts: where the jaws came to a stand on something that they squeeze. None = on nothing"""
        self.plan, self.rest = np.zeros(5), np.zeros(5)
        """rad: where the joints should be now; where the arm means to stay while it flies nothing"""
        self.beside, self.fading, self.faded = np.zeros(5), True, FADE
        """rad: how far beside its ride the arm was when that began; whether that is going away, and for how many seconds it
        has"""
        self.pull, self.pull_there = np.zeros(5), np.zeros(5)
        """rad: the slow correction, and what it was when the last ride arrived. What has come since is the arm leaning on
        something"""
        self.low, self.high = arm.low, arm.high
        self.goal = np.zeros(6)
        """raw counts: what the servos are told"""
        self.hot, self.soft = np.zeros(5, int), 0
        """ticks running that each joint was too far off; that a feeler felt something, or the jaws were too far closed"""
        self.rested, self.away = 0.0, np.zeros(5, int)
        """seconds that the arm has flown nothing; ticks running that each joint has been away from its place since"""
        self.loose = np.zeros(5, bool)
        """joints that have left their place, or whose servo says that something is wrong with it. Until the next ride"""
        self.flowing: float | None = None
        """rows that the next ride is already into, when the last one ended without a stop"""
        self.closing: float | None = None
        self.closed_from, self.still = 0.0, 0
        """since when and from where the jaws close, and for how many ticks they have stood still since they set off"""
        self.wary = 0.0
        """until then the reflex gives twice the room"""
        self.speeds: deque[np.ndarray] = deque(maxlen=REMEMBERS)
        """(5,) rad/s each: how fast the plan was in the last few ticks"""
        self.spare, self.spare_until = np.zeros(5), 0.0
        """rad: how much further off each joint may be because a tick came late, and until when"""
        self.doubt, self.wrist_load, self.slept = False, None, False
        """does the wrist stand still though it should turn? Then the loop asks its servo how hard it pushes (-1..1), and that
        tells whether it sleeps"""

    # ---- what it reads, and what it sends
    def see(self, raw: np.ndarray) -> None:
        """Take this arm's part of a reading."""
        mine = raw[self.first:self.first + 6]
        self.was, self.grip_was = self.at, self.grip
        self.at, self.grip = (mine[:5] - self.arm.zero) / COUNTS_PER_RAD, float(mine[5])

    def tell(self, q: np.ndarray, v: np.ndarray, a: np.ndarray) -> None:
        """Set the goals that bring the joints to q, v, a. A goal is answered one tick later, so it is the next tick's that is
        sent, plus what the joints will trail by then."""
        soon = q + v * DT + a * (DT * DT / 2)
        self._send(soon + self.lag.lead(soon, v + a * DT, a) + self.pull)

    def stay(self) -> None:
        """Set the goals that keep the arm where it means to be."""
        self.rest = np.minimum(np.maximum(self.rest, self.low), self.high)
        self.plan = self.rest + self.off_by()
        self.tell(self.plan, np.zeros(5), np.zeros(5))

    def off_by(self, h: float = 0.0) -> np.ndarray:
        """How far beside its ride the arm is still meant to be, h seconds on. A ride begins where the arm is, and not where
        it says."""
        self.faded += h if self.fading else 0.0
        left = 1.0 - min(1.0, self.faded / FADE)
        return self.beside * (left * left * (3 - 2 * left))

    def _send(self, q: np.ndarray) -> None:
        self.goal[:5] = self.arm.zero + COUNTS_PER_RAD * np.minimum(np.maximum(q, self.low), self.high)
        self.goal[5] = min(max(self.grip_goal, self.arm.jaws.low), self.arm.jaws.high)

    def stand(self, joints: np.ndarray = ALL) -> None:
        """From now on these joints hold right here: where each of them is, plus what it hangs by."""
        self.rest, self.beside = np.where(joints, self.at, self.rest), np.where(joints, 0.0, self.beside)
        self.pull, self.pull_there = np.where(joints, 0.0, self.pull), np.where(joints, 0.0, self.pull_there)
        self.low = np.where(joints, np.minimum(self.arm.low, self.at), self.low)
        self.high = np.where(joints, np.maximum(self.arm.high, self.at), self.high)
        self.away = np.where(joints, 0, self.away)

    def stop_jaws(self) -> None:
        """Jaws that hold something go on squeezing it, or a stop would drop it. All others stop at the width they have: what
        they are about to close on may be a finger."""
        if not self.holds:
            self.grip_goal = self.grip

    @property
    def holds(self) -> bool:
        """Is there something in the jaws? Jaws that are shut hold nothing, however hard they press on each other."""
        return self.held_at is not None and self.arm.jaws.to_mm(self.held_at) > self.arm.jaws.empty + 1.0

    def idle(self, t: float, h: float) -> int | None:
        """A tick in which it flies nothing: stay, and pull in what error is left. -> a joint that has just left its place, if
        one has: its servo has let go, or somebody pushes it. From then on its goal goes along with it, so that it isn't
        thrown back over whatever is there by now, when the servo comes back or the hand lets go."""
        self._watch_jaws(t)
        self.rested += h
        off = self.rest + self.off_by(h) - self.at
        far = np.abs(off)
        self.away = np.where((far > MOVED) & (self.rested > SETTLES), self.away + 1, 0)
        left = (self.away >= MOVED_TICKS) & ~self.loose
        self.loose = self.loose | left
        self.stand(left | self.loose & (far > FOLLOW))
        self._pull_in(np.where((far < GOOD_ENOUGH) | (far > MOVED) | self.loose, 0.0, off), np.zeros(5), h)
        self.stay()
        return int(left.argmax()) if left.any() else None

    def _draw_in(self, h: float) -> None:
        """A joint that hung outside its range when its arm woke up comes in gently, once the arm has a ride to fly."""
        if self.low is not self.arm.low:
            self.low = np.minimum(self.arm.low, self.low + CREEP * h)
            self.high = np.maximum(self.arm.high, self.high - CREEP * h)
            if (self.low == self.arm.low).all() and (self.high == self.arm.high).all():
                self.low, self.high = self.arm.low, self.arm.high

    def ends(self) -> np.ndarray:
        """Where the arm will be when it has flown everything it was given; a limp one is where it is."""
        if not self.awake:
            return self.at
        last = self.queue[-1] if self.queue else self.flight
        return self.rest if last is None else last.q[-1]

    # ---- a ride begins
    def begin(self, f: Flight, t: float, flowing: float | None) -> bool:
        """Start a ride: from standing still (None), or this many rows into it when it follows another one without a stop.
        False = it begins too far from where the arm is, because the one before it has ended somewhere else than planned. An arm that is still on its
        way to where it is to stand, because it was pushed from there, may set off from either."""
        here = self.rest + self.off_by()
        if f.only_jaws:
            f.q = np.repeat(self.rest[None], f.rows, 0)
        elif np.minimum(np.abs(here - f.starts), np.abs(self.rest - f.starts)).max() > NEAR:
            return False
        opens = f.jaws is not None and f.jaws[-1] > self.grip
        leans = opens and self.grip - self.grip_goal > SQUEEZING and np.abs(self.at - here).max() < NEAR
        if leans:
            # What the jaws hold stands on something, and the arm has leaned on it ever since it arrived. That has to go before
            # they open, or the whole hand drops when they do; and it doesn't come back until they have let go.
            here, self.pull = np.minimum(np.maximum(self.at, self.low), self.high), self.pull_there.copy()
        if f.only_jaws and opens:
            f.jaws = self._opening(f.jaws[-1], f.rows)
        self.rested, self.loose = 0.0, np.zeros(5, bool)
        if flowing is None:                       # a joint that has stood still sets off with a little jump
            self.wary = max(self.wary, t + WARY_FOR)
            self.speeds.clear()
        self.beside, self.fading, self.faded = here - f.q[0], not leans, 0.0
        f.row, f.begun = min(flowing or 0.0, f.rows - 1.0), True
        self.flight, self.hot, self.soft, self.still, self.closing = f, np.zeros(5, int), 0, 0, None
        return True

    def _opening(self, to: float, rows: int) -> np.ndarray:
        """Jaw goals for letting go: in three ticks from what they were told to where they are (that gap is the squeeze), then
        open."""
        ease = self.grip_goal + (self.grip - self.grip_goal) * np.array([1 / 3, 2 / 3, 1.0])
        return np.minimum(np.r_[ease, self.grip + OPENING * DT * np.arange(1, rows + 1)], to)[:rows]

    # ---- a ride goes on
    def fly(self, t: float, took: float, gates: float) -> tuple[str, str] | None:
        """One tick of the ride under way, `took` seconds after the last one. `gates` = how fast time may run because of them.
        -> why it is over and which joint did it, or None when it goes on."""
        f, h = self.flight, min(took, LONGEST)
        f.seconds += took
        if took > DT + LATE:                      # the joints have gone on all the same, and so does the ride
            f.late += 1
            self._ran_on(f, t, h - DT)
            f.row = min(f.row + min(f.rate, gates) * (h - DT) / DT, f.rows - 1.0)
            if took > LONGEST:                    # by now they stand at their last goal: it sets off again from there
                f.rate = f.change = 0.0
            h = DT
        if not f.only_jaws:
            self._draw_in(h)
        q, v, a = f.now()
        q = q + self.off_by(h)
        self.plan, off = q, q - self.at
        far = np.abs(off)
        f.worst = np.maximum(f.worst, far)
        if f.jaws is not None:
            self.grip_goal = float(f.jaws[int(f.row)])
        self._watch_jaws(t)
        if f.nudges:
            return self._nudge(f, q)
        if f.frozen == 0 and (f.ride.until is None or f.ride.until.kind != "touch"):
            self._pull_in(off, v, h)
        if why := self._enough(f, far, v, t):
            return why, ""
        if (joint := self._touched(f, off, v, t, self._runs_on(off, v))) is not None:
            return "bump", JOINTS[joint]
        self.tell(q, v, a)
        keeps_up = min(1.0, max(0.0, float(STOP_AT - far.max()) / (STOP_AT - SLOW_AT)))
        if self._stuck(f, far, keeps_up, h):
            return "stuck", JOINTS[int(far.argmax())]
        if f.row >= f.rows - 1:
            return self._landed(f, far, t)
        rate = min(keeps_up, gates, f.rate + f.ease[int(f.row)] * h / DT)
        f.rate, f.change = rate, (rate - f.rate) / h
        ahead = f.row + rate * h / DT - (f.rows - 1)
        f.row = f.rows - 1.0 + min(ahead, 0.0)
        if ahead >= 0 and f.ride.tol is None and self.queue and all(gate.row for gate in self.queue[0].ride.gates):
            self.flowing, self.pull_there = ahead, self.pull.copy()
            return "done", ""                     # by the next tick it is past its end, and the next ride goes on from there
        return None

    def _pull_in(self, off: np.ndarray, v: np.ndarray, h: float) -> None:
        """What the prediction missed: a pull that works while a joint is slow or stands. At speed it would only wind up and
        throw the arm past its end, so there it fades away."""
        slow = 1.0 / (1.0 + (v / PULL_SPEED) ** 2)
        pull = self.pull + (PULL * slow * off - 1.2 * (1 - slow) * self.pull) * h
        self.pull = np.minimum(np.maximum(pull, -PULL_MOST), PULL_MOST)

    def _ran_on(self, f: Flight, t: float, missing: float) -> None:
        """A tick came late by this much (s), and the joints went on to their last goal without us. That isn't a touch: for a
        moment each may be further off, by as far as it could have travelled in that time and never more. This doesn't add up,
        and it goes by the speed of the plan: an arm that is held up, so that its plan slows down, gets less and less of it."""
        before = self.spare if t < self.spare_until else 0.0
        self.spare, self.spare_until = np.maximum(before, np.abs(f.v[int(f.row)]) * f.rate * missing), t + SPARE_FOR

    def _room(self, v: np.ndarray, t: float, times: float) -> np.ndarray:
        """(5,) rad: how far off a joint at this speed can be without touching anything. That was measured on this arm; the
        reflex gives `times` as much."""
        room = (self.arm.feel.room + self.arm.feel.per_speed * np.abs(v)) * times
        return room + self.spare if t < self.spare_until else room

    def _runs_on(self, off: np.ndarray, v: np.ndarray) -> np.ndarray:
        """(5,) rad: how much further each joint may be off its plan if it is AHEAD of it. Joints do that when they are fast and the numbers
        for what they trail aren't quite right, most of all when the plan brakes.

        It is no touch. What stands in an arm's way takes speed out of it, so it holds at least one joint back, and for that one nothing is
        different. Somebody who pulls the arm along does get it ahead of its plan: he is felt a little later, or as soon as it is slow."""
        self.speeds.append(v)
        lately = np.array(self.speeds)
        ran = lately[np.abs(lately).argmax(0), np.arange(5)]
        return np.where(off * ran < 0, RUNS_ON * np.abs(ran), 0.0)

    def _touched(self, f: Flight, off: np.ndarray, v: np.ndarray, t: float, runs_on: np.ndarray) -> int | None:
        """The joint that has met something: further off its plan than honest motion explains, three ticks running. None =
        none has."""
        room: np.ndarray | float = GONE
        if f.ride.feel is not None:
            room = self._room(v, t, f.ride.feel * (2.0 if t < self.wary else 1.0))
            # A joint thrown past its plan by our own slow pull, wound up while it leaned on something, touches nothing.
            room = np.minimum(room + np.where(off * self.pull < 0, np.abs(self.pull), 0.0) + runs_on, ROOM_MOST)
        before, self.hot = self.hot[WRIST], np.where(np.abs(off) > room, self.hot + 1, 0)
        sleeps = self._wrist_sleeps(f, off[WRIST])
        if sleeps or sleeps is None:
            self.hot[WRIST] = 0 if sleeps else before
        return int(self.hot.argmax()) if self.hot.max() >= TOUCH_TICKS else None

    def _wrist_sleeps(self, f: Flight, off: float) -> bool | None:
        """Is the wrist too far off because its servo sleeps? They do that: then it doesn't turn at all though it should, and
        unlike one that is held fast it doesn't push either. When it wakes up it comes after its plan. None of this is a touch.
        None = it has to be asked first; such a tick says nothing."""
        turned, too_far = self.at[WRIST] - self.was[WRIST], self.hot[WRIST] > 0
        self.doubt = too_far and abs(turned) < 0.0023 and abs(f.v[int(f.row), WRIST]) > 0.092
        if self.doubt and self.wrist_load is None:
            return None
        if self.doubt:
            self.slept = abs(self.wrist_load) < PUSHES
        elif not too_far or turned * off <= 0:    # it has caught up, or goes the other way
            self.slept = False
        return self.slept

    def _stuck(self, f: Flight, far: np.ndarray, keeps_up: float, h: float) -> bool:
        """Count how long a joint has been held up, and wake one that stands still. True = it has been too long."""
        f.waited += (1.0 - keeps_up) * h
        f.frozen = f.frozen + h if keeps_up < 0.5 else 0.0
        if f.frozen > WAKE_AFTER:
            f.nudges.extend((int(far.argmax()), by) for by in NUDGES)
            f.frozen = WAKE_AFTER / 3
        return f.waited > GIVE_UP_AFTER

    def _nudge(self, f: Flight, q: np.ndarray) -> None:
        """A servo that has dropped out comes back when it is asked both ways. The others go on holding, and time stands
        still."""
        joint, by = f.nudges.popleft()
        goal = q + self.lag.lead(q, np.zeros(5), np.zeros(5)) + self.pull
        goal[joint] = q[joint] + by
        self._send(goal)
        f.waited, f.rate, f.change = f.waited + DT, 0.0, 0.0
        self.hot[:] = 0

    def _landed(self, f: Flight, far: np.ndarray, t: float) -> tuple[str, str] | None:
        """It stands on its last row: is it over, or does it wait for the joints to come?"""
        if f.came is None:
            f.came, self.pull_there = t, self.pull.copy()
        f.rate = f.change = 0.0
        settled = f.ride.tol is None or bool((far < f.ride.tol).all()) or t - f.came >= f.ride.settle
        return ("done", "") if settled else None

    # ---- the jaws
    def _watch_jaws(self, t: float) -> None:
        """Keep count of how long closing jaws have stood still, and with that of whether they hold something. Once they do, a
        reading that jumps by a count or two doesn't change that."""
        past = self.grip - self.grip_goal
        if past < 10:
            self.closing, self.still = None, 0
        elif self.closing is None:
            self.closing, self.closed_from, self.still = t, self.grip, 0
        else:
            set_off = self.closed_from - self.grip > 12 or t - self.closing > SET_OFF
            self.still = self.still + 1 if set_off and self.grip_was - self.grip < STILL else 0
        if past > SQUEEZING and self.still >= STILL_TICKS:
            self.held_at = self.grip
        elif past <= SQUEEZING or self.held_at is not None and self.held_at - self.grip > SLIPPED:
            self.held_at = None

    def _enough(self, f: Flight, far: np.ndarray, v: np.ndarray, t: float) -> str:
        """Has what this ride was waiting for happened ("until")? Or have jaws that move alone got as far as they can
        ("done")?"""
        until, width, stopped = f.ride.until, self.arm.jaws.to_mm(self.grip), self.still >= STILL_TICKS
        if until is not None:
            if until.kind == "held":
                happened = stopped and width > until.value
            else:
                felt = (far > self._room(v, t, until.value)).any() if until.kind == "touch" else width < until.value
                self.soft = self.soft + 1 if felt else 0
                happened = self.soft >= FEELER_TICKS
            if happened:
                return "until"
        if f.only_jaws and f.row > 2:
            stands = abs(self.grip - self.grip_was) < STILL
            if stopped or stands and self.grip_goal == f.jaws[-1] and abs(self.grip - self.grip_goal) < 6:
                return "done"
        return ""
