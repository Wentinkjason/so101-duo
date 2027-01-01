"""Where each joint's stops are, and about where its zero is. The arm is limp and a person moves it; the servos only report.

It comes first with a new arm, so it asks for nothing that only another calibration can find: no camera, no number of this arm."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import numpy as np

from duo.bus import ServoBus
from duo.calibrate import Measured
from duo.config import COUNTS_PER_RAD, MARGIN, MEASURED, zero_from_stops
from duo.errors import DuoError, NotSafe
from duo.kinematics import ALONG, HIGH, HOME, JOINTS, LOW

if TYPE_CHECKING:
    from duo.config import ArmConfig, Config

TURN = 4096
"""counts in a turn: after 4095 a servo says 0"""
REVERSES = 150
"""counts a joint must come back from where it was before that counts as an end it has been to"""
SAME = 30
"""counts two visits to the same end may differ by"""
MOVES = 500
"""counts (44 degrees) that every joint can do at least; less than that is somebody brushing past it"""
SHORT = 8.0
"""degrees that pan, lift, elbow or wrist may turn less than the URDF says: two real arms turn by 1 to 18 more. Else it wasn't at one of its stops, and
half of what is missing would be wrong with its zero: 8 degrees of the lift are 26 mm of height"""
APART = 20.0
"""degrees that a joint's stops may lie elsewhere against its zero than they did. More, and somebody has had the arm in pieces"""
ROUGHLY, HELD, STILL = 25.0, 2.0, 20
"""degrees round the folded pose that count as folded up by hand; seconds that it is held there; and counts that it may move meanwhile"""
ON_THE_RIGHT = ALONG - np.pi / 2
"""rad: the roll of a folded arm whose finger is on the right. A hand can be turned like that whichever way round it was screwed on"""
NAMES = (*JOINTS, "jaws")


class Servos(ServoBus, Protocol):
    """A bus whose servos' own settings can be read and written: bus.Bus."""

    def settings(self, names: Sequence[str]) -> dict[int, dict[str, int]]: ...
    def setup(self, settings: Mapping[int, Mapping[str, int]]) -> dict[int, dict[str, tuple[int, int]]]: ...


@dataclass(frozen=True)
class Limits:
    """Raw counts, jaws last."""

    low: np.ndarray
    """(6,)"""
    high: np.ndarray
    """(6,)"""


def sweep(bus: ServoBus, ids: tuple[int, ...], *, say: Callable[[str], None] = print, seconds: float = 180.0) -> Limits:
    """Watch until every joint has been to both of its ends and back twice. A reading that jumps from 4095 to 0 is the servo
    going round, not the joint: the turns are counted, so a limit may lie below 0 or past 4095.

    Refuses (NotSafe) while a motor is on, and gives up (DuoError) after `seconds`, naming the joints that are missing."""
    where = [bus.ids.index(id) for id in ids]
    if bus.powered()[where].any():
        raise NotSafe("this arm's motors are on: nobody can move it by hand. `duo home` folds it up and lets it go limp. One that was never measured: "
                      "hold it, and take its power away for a moment")
    joints = [_Joint(count) for count in bus.read()[where]]
    say("Move every joint of this arm by hand, from one end to the other and back, twice. Any order, no force.")
    began, done = bus.clock(), set()
    while len(done) < len(joints):
        if bus.clock() - began > seconds:
            missing = ", ".join(name for name, joint in zip(NAMES, joints) if not joint.done)
            raise DuoError(f"{seconds:.0f} seconds are over, and these haven't been to both ends twice: {missing}")
        bus.nap(0.01)
        for name, joint, count in zip(NAMES, joints, bus.read()[where]):
            joint.see(count)
            if joint.done and name not in done:
                done.add(name)
                span = (joint.high - joint.low) / TURN * 360
                say(f"{name}: {span:.0f} degrees from end to end. {len(joints) - len(done)} to go.")
    return Limits(low=np.array([j.low for j in joints], float), high=np.array([j.high for j in joints], float))


class _Joint:
    """One joint that is moved by hand: where it is, with the turns counted, and every end it has come back from."""

    def __init__(self, count: float) -> None:
        self.last = self.at = self.low = self.high = count
        self._turned_at, self._rising = count, True
        self._ends: dict[bool, list[float]] = {True: [], False: []}

    def see(self, count: float) -> None:
        self.at += (count - self.last + TURN / 2) % TURN - TURN / 2
        self.last = count
        self.low, self.high = min(self.low, self.at), max(self.high, self.at)
        ahead = self.at - self._turned_at if self._rising else self._turned_at - self.at
        if ahead > 0:
            self._turned_at = self.at             # still going the same way
        elif ahead < -REVERSES:
            self._ends[self._rising].append(self._turned_at)
            self._turned_at, self._rising = self.at, not self._rising

    @property
    def done(self) -> bool:
        """Has it been twice to the highest place it has been to, and twice to the lowest?"""
        return (self.high - self.low > MOVES and sum(end > self.high - SAME for end in self._ends[True]) >= 2
                and sum(end < self.low + SAME for end in self._ends[False]) >= 2)


def centre(bus: Servos, ids: tuple[int, ...], limits: Limits, *, say: Callable[[str], None] = print) -> Limits:
    """Move each servo's own zero so that its range lies in the middle of 0..4095 and never wraps. Writes the servo's memory.
    The servo board has to lose its power for five seconds afterwards: the message says so. -> the limits in the new counts

    A servo whose range lies well inside already is left alone: everything that was measured with its zero stays true."""
    inside = (limits.low > MARGIN) & (limits.high < TURN - 1 - MARGIN)
    shift = np.where(inside, 0.0, np.rint((limits.low + limits.high) / 2 - TURN / 2))
    low, high = limits.low - shift, limits.high - shift
    if (low < 0).any() or (high > TURN - 1).any():
        wide = NAMES[int(np.argmax(high - low))]
        raise DuoError(f"the {wide} turns by more than one whole turn: that can't be a stop. Sweep again")
    if inside.all():
        return limits
    was = bus.settings(["Homing_Offset"])
    half = TURN // 2
    wanted = {id: {"Homing_Offset": int((was[id]["Homing_Offset"] + move + half - 1) % TURN) - half + 1}
              for id, move, fine in zip(ids, shift, inside) if not fine}
    bus.setup(wanted)
    say(f"Servo {', '.join(str(id) for id in wanted)} counts from a new zero now. Take the power off the servo board for five "
        "seconds, then put it back on.")
    return Limits(low, high)


def fold(bus: ServoBus, ids: tuple[int, ...], swept: Limits, *, say: Callable[[str], None] = print, seconds: float = 120.0) -> float:
    """-> the count at which the roll's model angle is 0, to within a few degrees.

    The stops don't tell which way round a hand was screwed on, and with the roll half a turn off it grips nothing. So a person folds the arm
    up, turns the hand one way that is named, and holds it there. Raises DuoError after `seconds`."""
    where, zero = [bus.ids.index(id) for id in ids], zero_from_stops(np.stack([swept.low, swept.high], 1))
    say("Now fold the arm up: the upper arm back, the forearm down on it, the hand pointing up. And turn the hand until its finger, the jaw that "
        "doesn't move, is on the right, seen from behind the arm. Hold it there for a moment.")
    began = since = bus.clock()
    held = np.full(6, np.inf)
    while bus.clock() - began < seconds:
        count = bus.read()[where]
        count += TURN * np.ceil((swept.low - SAME - count) / TURN)      # the turn that it is in
        off = np.degrees((count[:5] - zero) / COUNTS_PER_RAD - HOME)[:4]
        if np.abs(off).max() > ROUGHLY or np.abs(count - held).max() > STILL:
            held, since = count, bus.clock()
        elif bus.clock() - since > HELD:
            say("That's it. Let go of it: it stays folded up.")
            return float(held[4] - COUNTS_PER_RAD * ON_THE_RIGHT)
        bus.nap(0.01)
    raise DuoError(f"{seconds:.0f} seconds are over, and nobody has held the arm folded up: its {JOINTS[int(np.abs(off).argmax())]} is "
                   f"{np.abs(off).max():.0f} degrees from there")


def measure(config: Config, arm: str, *, say: Callable[[str], None] = print) -> Measured:
    """Sweep one arm by hand, and put its servos' own zeros right where a range runs over 4095. What was measured in the old counts is written down
    again in the new ones, whoever has changed them. An arm whose zeros nobody has measured is folded up by hand as well.

    Has the servo port to itself. Raises PortTaken, ServoError, NotSafe while a motor is on, DuoError when somebody gives up."""
    from duo.driver import open_servos      # here, and not above: who only asks what is old needs neither
    from duo.guard import PortLock

    a, lock, fresh = config.arm(arm), PortLock(config.runs), not config.knows(f"arms.{arm}.zero")
    lock.take()
    try:
        bus = open_servos(config, calibrated=False)
        try:
            say(f"The {arm} arm:")
            swept, was = sweep(bus, a.ids, say=say), _offsets(bus, a.ids)
            zero, jaws = (zero_from_stops(np.stack([swept.low, swept.high], 1)), 0.0) if fresh else _as_it_was(a, swept, was)
            wrong = _moved_all_the_way(swept) or ("" if fresh else _still_the_same(a, zero, swept))
            if wrong:
                return Measured("limits", {}, float("nan"), "degrees", False, wrong)
            if fresh:
                zero[4] = fold(bus, a.ids, swept, say=say)
            limits = centre(bus, a.ids, swept, say=say)
            offsets = _offsets(bus, a.ids)
        finally:
            bus.close()
    finally:
        lock.release()
    moved = swept.low - limits.low
    values: dict[str, object] = {"stops": np.stack([limits.low, limits.high], 1).tolist(), "offsets": offsets.tolist()}
    if fresh:
        values["zero_about"] = (zero - moved[:5]).round(1).tolist()
    elif (zero - moved[:5] != a.zero).any():
        values["zero"] = (zero - moved[:5]).round(1).tolist()
    if config.knows(f"arms.{arm}.jaws.counts") and jaws != moved[5]:
        t = a.jaws
        values["jaws"] = {"counts": [c + jaws - moved[5] for c in t.counts], "mm": list(t.mm), "empty": round(t.to_counts(t.empty) + jaws - moved[5])}
    words = ", ".join(f"{name} {span:.0f}" for name, span in zip(JOINTS, _spans(swept)))
    return Measured("limits", values, SAME / TURN * 360, "degrees", True, f"every joint was twice at both ends; degrees between them: {words}")


def _offsets(bus: Servos, ids: tuple[int, ...]) -> np.ndarray:
    """(6,) what each servo adds to what it reads."""
    found = bus.settings(["Homing_Offset"])
    return np.array([found[id]["Homing_Offset"] for id in ids])


def _spans(swept: Limits) -> np.ndarray:
    """(5,) degrees from one stop to the other."""
    return np.degrees((swept.high - swept.low)[:5] / COUNTS_PER_RAD)


def _as_it_was(a: ArmConfig, swept: Limits, offsets: np.ndarray) -> tuple[np.ndarray, float]:
    """The zeros that were measured, (5,), and by how much the jaws' table has moved, in the counts that the servos have now. Somebody may have
    changed what they add to their readings, and a reading doesn't say how many turns it has behind it: the stops do."""
    by = np.zeros(6) if a.offsets is None else np.array(a.offsets, float) - offsets
    middle = np.r_[a.zero + COUNTS_PER_RAD * (a.low + a.high) / 2, (a.jaws.counts[0] + a.jaws.high) / 2]
    by += TURN * np.rint(((swept.low + swept.high) / 2 - middle - by) / TURN)
    return a.zero + by[:5], float(by[5])


def _moved_all_the_way(swept: Limits) -> str:
    """"" = every joint was. Else which one wasn't, as a sentence. The roll of an SO-101 may be stopped by its cable, so it isn't asked."""
    should = np.degrees(HIGH - LOW)
    missing = (should - _spans(swept))[:4]
    j = int(missing.argmax())
    return "" if missing[j] < SHORT else (f"the {JOINTS[j]} turned by {_spans(swept)[j]:.0f} degrees, and an SO-101's turns by {should[j]:.0f}: it wasn't at "
                                          "one of its stops. Do it again")


def _still_the_same(a: ArmConfig, zero: np.ndarray, swept: Limits) -> str:
    """Do the zeros that were measured still lie where they did between the stops? "" = they do. The pan isn't asked: duo.toml may keep it in."""
    was, now = (a.low + a.high) / 2, ((swept.low + swept.high)[:5] / 2 - zero) / COUNTS_PER_RAD
    off = np.degrees(np.abs(now - was))[1:]
    j = int(off.argmax())
    return "" if off[j] < APART else (f"the {JOINTS[j + 1]} has its stops {off[j]:.0f} degrees from where they were. Somebody has had this arm in pieces since it "
                                      f"was measured, or a servo is another one: take [arms.{a.name}] out of {MEASURED} and begin again")
