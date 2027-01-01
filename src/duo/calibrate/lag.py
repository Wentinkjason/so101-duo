"""By how much each joint trails its goal, how fast it can really go, and how much trailing is normal.

A servo only pushes in proportion to how far it is from its goal. So it hangs a little under its load, trails a little at
speed and sticks a little before it sets off. All three can be told beforehand from the pose and the speed (motion.Lag has the
formula), and the numbers in that formula are what is measured here, from nothing but the record of a flight: what every joint
was told, tick by tick, and where it was. """
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from duo import kinematics
from duo.calibrate import Measured
from duo.calibrate.touch import nobody_reaches_in
from duo.config import ArmConfig
from duo.duo import Duo
from duo.errors import NoWay
from duo.motion import DT, Lag, Outcome, Ride, columns, pace
from duo.record import Record, read

SPEEDS = (0.5, 1.0, 1.4)
"""shares of today's speeds that the tour is flown at; the last one is more than the joints are believed to follow"""
SPOTS = ((0, 95, -120), (0, 90, -225), (70, 90, -205), (130, 100, -160), (150, 110, -95), (110, 90, -185), (0, 90, -240),
         (-75, 90, -215), (-130, 105, -140), (-150, 110, -95), (-90, 95, -170), (0, 85, -140), (30, 115, -170), (0, 95, -130))
"""mm from the arm's own origin: x, height over the desk, z. High enough to fly over every block, and all over the reach"""
TURNS = np.radians((0, 0, 25, 40, 10, -35, -45, 0, 45, 0, -40, 0, 20, 0))
"""how far the roll is turned at each of them from where it is when the arm is folded, which is jaws along the arm"""
LEAN = 0.3
UP = (0.0, -0.5, -0.05, 0.3, 0.0)
"""rad, the roll from where it is when folded: standing up, hand in the air, where every joint has room to swing"""
SWINGS = ((0, -0.8, 0.8), (1, -1.2, 0.1), (2, -0.6, 0.7), (3, -0.4, 0.9), (4, -1.0, 1.0))
"""joint, from, to (rad): every joint once by itself, far enough to get to its top speed"""
LOADED = (1, 2, 3)
"""the joints that carry weight: lift, elbow, wrist. Pan and roll don't, so for them those terms are left at 0"""
HONEST = np.radians(4.0)
"""rad: a tick in which a joint was further off its plan than this says nothing about how it follows"""
LEAST_ROOM, LEAST_PER_SPEED = np.radians(0.9), 0.002
"""what the reflex gives at least, however well a joint behaves in the air"""
ENOUGH_TICKS, LEAST_TICKS = 3000, 1500
"""half a minute of flying: with that much in the newest records there is no need for a tour; and what a tour that breaks off has to have
brought, or it says nothing"""
SWUNG = 0.3
"""the share of its known speed that every joint must have reached in those records: how one trails that stood still isn't to be seen in them"""
LESS_PUSH, TRIES, SAME_PLACE = 0.75, 3, 60
"""a joint that can't keep up gets this share of its push from there on; so often at the same place, give or take so many rows of the way, and
then something must be standing there after all"""
RESTS = 0.3
"""seconds: an arm that is stopped while it is fast swings on by 4 to 7 degrees, and that isn't a touch"""
BEFORE, AFTER = 0.3, 0.8
"""seconds round a stop that say nothing about how a joint follows"""


@dataclass(frozen=True)
class Toured:
    """What a tour has brought."""

    ticks: np.ndarray
    """(n, 19): time and the numbers of this arm, as motion.columns("left") has them, without those round a stop"""
    push: np.ndarray
    """(5,) rad/s²: what every joint has kept up with"""
    broke_off: str = ""
    """why it ended before its time, in words. "" = it didn't"""


def tour(duo: Duo, arm: str) -> Toured:
    """Look, and fly a fixed round over the whole desk, high up, at 0.5, 1.0 and 1.4 of today's speeds. Spots that something on the desk or the other
    arm stands in the way of are left out. The arm begins and ends where it is.

    A joint that falls behind up there has most likely met nothing: the way has been looked at. It can't do what is asked of it. So its push
    goes down, and the arm flies on from where it is. The third stop at the same place is taken for something in the way: then it flies back
    the way it came, and what it has flown until then still counts."""
    a = duo.config.arm(arm)
    start = np.clip(duo.body.state().q[arm], a.low, a.high)
    duo.look()
    way, push, stops, broke_off = _way(duo, arm, a, start), a.push.copy(), [], ""
    with Record(duo.config.runs, f"calibrate lag {arm}") as record:
        duo.body.record = record
        try:
            for share in SPEEDS:
                row, there = 0, []
                while not broke_off:
                    nobody_reaches_in(duo)
                    rest = _from_here(duo, a, way[row:], 3.0) if row else way
                    paced = pace(rest, a.speed * share, push * min(1.2, 0.5 + 0.6 * share))
                    flown = duo.body.wait(duo.body.ride(arm, Ride(paced, feel=2.0, faster=max(1.0, share), name=f"tour at {share}")))[0]
                    record.note("tour", share=share, seconds=flown.seconds, waited=flown.waited, worst=np.degrees(flown.worst), how=flown.why,
                                joint=flown.joint, push=np.degrees(push))
                    if flown.why == "done":
                        break
                    stops.append(duo.body.state().t)
                    _come_to_rest(duo, a)
                    row += _rows_done(rest, paced, flown)
                    there = [(k, was) for k, was in there if abs(k - row) < SAME_PLACE] + [(row, push.copy())]
                    if len(there) == TRIES:
                        first, push = there[0]                                      # it wasn't the joints' fault then
                        broke_off = _back(duo, arm, a, way[:first], flown)
                    elif share > 1.0:
                        share = 1.0                                                 # that much it can't do: good to know, and enough of it
                    else:
                        push[kinematics.JOINTS.index(flown.joint)] *= LESS_PUSH
        finally:
            duo.body.record = None
    ticks = of_arm(read(record.folder)[1], arm)
    for t in stops:
        ticks = ticks[(ticks[:, 0] < t - BEFORE) | (ticks[:, 0] > t + AFTER)]
    return Toured(ticks, push, broke_off)


def _rows_done(way: np.ndarray, paced: np.ndarray, flown: Outcome) -> int:
    """How many rows of this way the arm had behind it when a ride along it, `paced`, ended."""
    along, done = (np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1)) for q in (way, paced[:max(2, flown.row + 1)]))
    return min(len(way) - 2, int(np.searchsorted(along, done[-1])))


def _come_to_rest(duo: Duo, a: ArmConfig) -> None:
    here = np.clip(duo.body.state().q[a.name], a.low, a.high)
    duo.body.wait(duo.body.ride(a.name, Ride(np.repeat(here[None], round(RESTS / DT), 0), feel=None, name="come to rest")))


def _from_here(duo: Duo, a: ArmConfig, way: np.ndarray, far_on: float) -> np.ndarray:
    """This way, begun where the arm stands now: straight to the first of its rows that is so many degrees from there."""
    here = np.clip(duo.body.state().q[a.name], a.low, a.high)
    far = np.abs(way - here).max(1) > np.radians(far_on)
    return np.vstack([here, way[far.argmax():] if far.any() else way[-1:]])


def _back(duo: Duo, arm: str, a: ArmConfig, came: np.ndarray, flown: Outcome) -> str:
    """Slowly back the way it came: `came`, up to where it was first stopped. -> what has happened, in words"""
    what = f"the {a.name} arm met something with its {flown.joint}"
    back = pace(_from_here(duo, a, came[::-1], 15.0), a.speed / 2, a.push / 2)
    outcome = duo.body.wait(duo.body.ride(arm, Ride(back, feel=2.5, name="back from the tour")))[0]
    return what + ("" if outcome.why == "done" else ", and on the way back again. It holds still there")


def _way(duo: Duo, arm: str, a: ArmConfig, start: np.ndarray) -> np.ndarray:
    """A smooth way from `start` round over the desk, then up, where every joint swings by itself, and back. Stops that
    something stands in the way of are left out."""
    from scipy.interpolate import PchipInterpolator

    P = a.base.to_arm(np.array([(a.base.x + x, y, a.base.z + z) for x, y, z in SPOTS]))
    q, short = kinematics.ik(P, LEAN, roll=a.home[4] + TURNS)
    up = np.array(UP) + [0, 0, 0, 0, a.home[4]]
    swings = np.repeat(up[None], 2 * len(SWINGS), 0)
    for n, (joint, one, other) in enumerate(SWINGS):
        swings[2 * n:2 * n + 2, joint] = np.array([one, other]) + (a.home[4] if joint == 4 else 0.0)
    stops = [*q[short == 0], up, *swings, up]
    stops = [stop for stop in stops if kinematics.inside(stop, a.low, a.high, 0.05)[0]]
    room = duo.hand(arm).room()
    while len(stops) >= 8:
        through = np.vstack([start, *stops, start])
        at = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(through, axis=0), axis=1) + 1e-6)]
        rows = np.linspace(0, at[-1], 2400)
        way = PchipInterpolator(at, through)(rows)
        bad = np.flatnonzero(~room.clear(way, 20.0))
        if not len(bad):
            return way
        nearest = int(np.abs(at[1:-1] - rows[bad[0]]).argmin())
        stops.pop(nearest)
    raise NoWay(f"there isn't enough air over the desk for the {arm} arm's tour: clear some of it")


def of_arm(ticks: np.ndarray, arm: str) -> np.ndarray:
    """(n, 19): time and the numbers of one arm, in the places where motion.columns("left") has them."""
    first = columns(arm)["plan"].start
    return ticks[:, [0, *range(first, first + 18)]]


def fit(ticks: np.ndarray) -> dict[str, np.ndarray]:
    """`lag` (5, 8) weights, `speed` (5,) rad/s each joint really kept up with, `room` (5,) rad and `per_speed` (5,) s: what the
    reflex has to forgive, so that nineteen in twenty honest ticks lie within half of it, and every three in a row within four
    fifths. The last three mean something only when the arm has touched nothing: after a tour."""
    told, at, v, a, honest = _parts(ticks)
    f = Lag.features(at, v, a)
    weights, left = np.zeros((5, 8)), np.zeros_like(at)
    for j in range(5):
        use = np.ones(8, bool)
        use[3:6] = j in LOADED
        weights[j, use] = _straight(f[honest, j][:, use], (told - at)[honest, j])
        left[:, j] = told[:, j] - at[:, j] - f[:, j] @ weights[j]
    off, fast = (np.where(honest[:, None], np.abs(values), 0.0) for values in (left, v))
    room, per_speed = _forgive(off, fast)
    return {"lag": weights, "speed": _lasting(fast, 15).max(0), "room": room, "per_speed": per_speed}


def _parts(ticks: np.ndarray) -> tuple[np.ndarray, ...]:
    """What the joints were told, where they were, how fast they really went and were pushed, and which ticks can be believed. A
    goal is answered at the next reading, so each reading stands beside the goal of the tick before."""
    from scipy.signal import savgol_filter

    c = columns("left")
    at, told = ticks[:, c["at"]], ticks[:, c["goal"]]
    v = savgol_filter(at, 9, 2, deriv=1, delta=DT, axis=0)
    a = savgol_filter(at, 13, 3, deriv=2, delta=DT, axis=0)
    told = np.vstack([told[:1], told[:-1]])
    on_time = np.r_[True, np.diff(ticks[:, c["t"]]) < DT + 0.003]
    smooth = np.convolve(on_time, np.ones(13), "same") > 12.5      # the speed was taken from 13 readings: all of them on time
    honest = smooth & (ticks[:, c["rate"]] > 0.95) & (np.abs(ticks[:, c["plan"]] - at).max(1) < HONEST)
    return told, at, v, a, honest


def _straight(F: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The weights that explain y best by F. Ticks far off the rest have a say only once: they are left out and it is done
    again. A little is taken off every weight, so that two that say the same share the work instead of fighting."""
    size = np.sqrt((F**2).mean(0)) + 1e-12
    F, keep = F / size, np.ones(len(y), bool)
    for _ in range(4):
        A = F[keep]
        w = np.linalg.solve(A.T @ A / len(A) + 1e-5 * np.eye(len(size)), A.T @ y[keep] / len(A))
        off = np.abs(y - F @ w)
        keep = off < 3 * max(0.003, 1.48 * np.median(off[keep]))
    return w / size


def _forgive(off: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Room that grows with the speed, from how far off each joint was (n, 5) and how fast (n, 5)."""
    room, per_speed = np.full(5, LEAST_ROOM), np.full(5, LEAST_PER_SPEED)
    three = _lasting(off, 3)
    for j in range(5):
        slow, fast = v[:, j] < np.radians(20), v[:, j] > np.radians(60)
        if slow.any():
            room[j] = max(room[j], 2 * np.percentile(off[slow, j], 95), 1.25 * three[slow, j].max())
        if fast.sum() > 50:
            needs = max(2 * np.percentile(off[fast, j], 95), 1.25 * three[fast, j].max())
            per_speed[j] = max(per_speed[j], (needs - room[j]) / v[fast, j].mean())
    return room, per_speed


def _lasting(values: np.ndarray, ticks: int) -> np.ndarray:
    """What each column has kept up for this many ticks running: the least of them."""
    from scipy.ndimage import minimum_filter1d      # here and not above: calibrating is rare

    return minimum_filter1d(values, ticks, axis=0)


def measure(duo: Duo, arm: str) -> Measured:
    """Tour and fit; or only the fit, for an arm that has been on a tour before and of which there are enough recent runs in the runs folder. Only
    a tour says how fast it can go."""
    a = duo.config.arm(arm)
    ticks, flown = _recent(duo.config.runs, arm), None
    if toured := not duo.config.knows(f"arms.{arm}.speed") or len(ticks) < ENOUGH_TICKS or (fit(ticks)["speed"] < SWUNG * a.speed).any():
        flown = tour(duo, arm)
        ticks = flown.ticks
        if flown.broke_off and len(ticks) < LEAST_TICKS:
            return Measured("lag", {}, float("nan"), "degrees", False, f"the {a.name} arm has only flown {len(ticks) * DT:.0f} s: {flown.broke_off}")
    found = fit(ticks)
    told, at, v, acc, honest = _parts(ticks)
    off = np.degrees(np.sqrt(((told - at - (Lag.features(at, v, acc) * found["lag"]).sum(2))[honest] ** 2).mean(0)))
    values: dict[str, object] = {"lag": found["lag"].round(6)}
    if toured:                                    # only a tour asks the joints for all they have, and is sure to touch nothing
        values["feel"] = {"room": np.degrees(found["room"]).round(2), "per_speed": found["per_speed"].round(4)}
        values["speed"] = np.degrees(_can_do(ticks, found["speed"], a.speed)).round(1)
        if (flown.push < a.push).any():
            values["push"] = np.degrees(flown.push).round()
    good = bool(off.max() < 0.6 and honest.mean() > 0.5)
    worst, where = kinematics.JOINTS[int(off.argmax())], "on a tour over the desk" if toured else "of the newest jobs"
    words = f"{len(ticks) * DT:.0f} s {where}; the {worst} is the hardest to tell, {off.max():.2f} degrees off"
    if flown is not None:
        words += "".join(f". The {joint} can't keep up with more than {np.degrees(now):.0f} degrees/s² ({np.degrees(was):.0f} until now)"
                         for joint, now, was in zip(kinematics.JOINTS, flown.push, a.push) if now < was)
        words += f". It broke off: {flown.broke_off}" if flown.broke_off else ""
    if not good:
        words += f". That is too much to fly by: the {a.name} arm keeps its old numbers"
    return Measured(what="lag", values=values, left_over=float(off.max()), unit="degrees", good=good, words=words)


def _can_do(ticks: np.ndarray, kept: np.ndarray, believed: np.ndarray) -> np.ndarray:
    """(5,) rad/s: the speed to ask for from now on. Less than before only for a joint that was asked for more than it did:
    one that followed whatever it was asked may well do more, but certainly not less than before."""
    asked = _lasting(np.abs(np.gradient(ticks[:, columns("left")["plan"]], DT, axis=0)), 15).max(0)
    return np.where(kept > 0.95 * asked, np.maximum(kept, believed), 0.97 * kept)


def _recent(runs: Path, arm: str, most: int = 20) -> np.ndarray:
    """The ticks of this arm from the newest jobs in the runs folder, only those in which it flew. Other calibrations don't count: in those
    it presses on the desk."""
    found: list[np.ndarray] = []
    for folder in sorted((p.parent for p in Path(runs).glob("*/ticks.npz")), reverse=True)[:most]:
        job, ticks = read(folder)
        ticks = of_arm(ticks, arm)
        if job["job"] != "calibrate" and len(ticks) > 100 and np.ptp(ticks[:, columns("left")["at"]], axis=0).max() > 0.5:
            found.append(ticks)
    return np.vstack(found[::-1]) if found else np.empty((0, 19))


__all__: Sequence[str] = ["fit", "measure", "of_arm", "tour"]
