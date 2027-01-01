"""What the jaw servo reads for a width. Each arm has its own table."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import hypot

import numpy as np

from duo.calibrate import Measured
from duo.calibrate.touch import afresh, gently, home_again, nobody_reaches_in, ticks_of
from duo.config import JAWS_OPEN
from duo.duo import Duo
from duo.errors import DuoError
from duo.grip import ease
from duo.hand import Hand
from duo.kinematics import AXLE
from duo.motion import Ride, columns
from duo.pacing import pace
from duo.plan.routes import climb
from duo.world import LEANS, Thing, outline

TIMES, LOOSE = 3, 6.0
"""how often the jaws close on each thing, and on nothing; and how many mm they open in between"""
WATCHED = 15
"""ticks that the jaws are watched when they have closed"""
LEAST_KINDS = 3
"""so many widths, at the least, make a table"""
LEAST = 1 / 3
"""of the counts that an SO-101's jaws have between two widths: with fewer, they have closed on one of the two things when it lay on another side"""
APART = 12.0
"""counts between the narrowest thing and nothing, at the least: or nobody could tell whether it was caught"""
ALIKE = 1.0
"""mm by which the readings of one width may differ"""


def measure(duo: Duo, arm: str, widths: Sequence[float] = ()) -> Measured:
    """Close on blocks of known width, as found on the desk (at least three different ones), three times each, and on nothing at
    full squeeze. The reading on nothing is what "caught" is decided by, so it is measured and not assumed.

    `widths` = only these, mm; () = one block of every width there is."""
    hand, read = duo.hand(arm), {}
    duo.look()
    with gently(duo, arm):
        for thing, width in _candidates(duo, arm, widths):
            if width in read:
                continue
            try:
                nobody_reaches_in(duo)
                read[width] = _closed_on(hand, thing, width)
            except DuoError as why:               # this one doesn't work out: another one of its width may
                if not afresh(duo, why):
                    break
        nobody_reaches_in(duo)
        nothing = _readings(hand, 0.0, 1.0)
        return home_again(duo, arm, _table(duo.config.arm(arm).name, {width: read[width] for width in sorted(read)}, nothing))


def _table(arm: str, read: dict[float, np.ndarray], nothing: np.ndarray) -> Measured:
    """The readings as one table, if they make one."""
    counts = [float(np.median(nothing)), *(float(np.median(r)) for r in read.values())]
    mm, rises = [0.0, *read], np.diff(counts)
    if len(read) < LEAST_KINDS:
        return Measured("jaws", {}, float("nan"), "mm", False,
                        f"the {arm} jaws closed on {len(read)} different widths: it takes {LEAST_KINDS}. Lay down a log flat, another on "
                        "edge, and a cube")
    if (rises <= 0).any():
        pairs = ", ".join(f"{w:.0f} mm {c:.0f}" for w, c in zip(mm, counts))
        return Measured("jaws", {}, float("nan"), "mm", False, f"wider things don't read higher: {pairs}")
    usual = np.diff(np.interp(mm, *zip(*((width, count) for count, width in JAWS_OPEN))))
    if (rises[1:] < LEAST * usual[1:]).any():
        k = 1 + int((rises[1:] / usual[1:]).argmin())
        return Measured("jaws", {}, float("nan"), "mm", False, f"{mm[k]:.0f} mm and {mm[k + 1]:.0f} mm read nearly the same, {counts[k]:.0f} and {counts[k + 1]:.0f}: "
                        "most likely the jaws have tipped one of the two over. `duo calibrate hand` comes before this")
    slope = float(np.diff(mm).sum() / rises.sum())
    differ = max(float(np.ptp(r)) for r in (nothing, *read.values())) * slope
    good = bool(differ < ALIKE and rises[0] > APART)
    words = (f"widths {', '.join(f'{w:.0f}' for w in read)} mm, each {TIMES} times; on nothing the jaws read {counts[0]:.0f}, "
             f"{rises[0]:.0f} counts less than on the narrowest")
    if rises[0] <= APART:
        words += ": too little to tell whether something was caught"
    values = {"counts": [round(c) for c in counts], "mm": mm, "empty": round(counts[0])}
    return Measured("jaws", {"jaws": values}, differ, "mm", good, words)


def _closed_on(hand: Hand, thing: Thing, width: float) -> np.ndarray:
    """What the jaws read when they have closed on this, each time. They leave it where it is. Raises DuoError. Whether they really have it
    isn't asked here: that is told by this very table, and a wrong one would say no."""
    job = hand.plan_pick(thing)
    outcomes = hand.body.wait(*hand.fly(replace(job, rides=job.rides[:2])))
    if bump := next((o for o in outcomes if o.why in ("bump", "stuck")), None):
        raise hand.bumped(bump, f"on the way to {thing.name}")
    read = _readings(hand, width, ease(job.held.kind))
    hand.jaws(width + 2 * LOOSE)
    up = climb(hand.q, 60.0, hand.arm)
    hand.body.wait(hand.body.ride(hand.name, Ride(pace(up, hand.arm.speed / 2, hand.arm.push / 2), feel=2.0, name="up")))
    return read


def _readings(hand: Hand, width: float, squeeze: float) -> np.ndarray:
    """(TIMES,) raw counts: the jaws open a little and close again, at this squeeze, and what they read then."""
    found, here = [], np.clip(hand.q, hand.arm.low, hand.arm.high)      # an arm at rest may hang a little past the end of its range
    for _ in range(TIMES):
        hand.jaws(width + LOOSE)
        hand.jaws(width, squeeze=squeeze)
        with ticks_of(hand.body, hand.name) as ticks:
            hand.body.wait(hand.body.ride(hand.name, Ride(np.repeat(here[None], WATCHED, 0), feel=None, name="watch the jaws")))
        found.append(float(np.median([row[columns(hand.name)["jaws"]] for row in ticks])))
    return np.array(found)


def _candidates(duo: Duo, arm: str, widths: Sequence[float]) -> list[tuple[Thing, float]]:
    """Every block that this arm can close on, with how wide it is between the jaws, the easiest to reach first."""
    base, found = duo.config.arm(arm).base, []
    for thing in duo.desk.things:
        kind = duo.config.kinds[thing.kind]
        width = float(outline(kind, thing.up)[1])
        x, _, z = base.to_arm(np.array([thing.x, 0.0, thing.z]))
        wanted = not widths or min(abs(width - w) for w in widths) < 1.0
        if wanted and not kind.round and thing.sure >= 0.5 and thing.tilt < LEANS and thing.foot < 2.0:
            found.append((abs(hypot(x, z - AXLE) - 190.0), thing.name, thing, width))
    return [(thing, width) for _, _, thing, width in sorted(found, key=lambda f: f[:2])]
