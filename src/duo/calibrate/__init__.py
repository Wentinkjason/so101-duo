"""Measure this desk and these arms. Each command finds its own numbers, says how well they fit, and writes them into
duo.measured.toml. None of them takes a number from a person.

    limits   an arm is moved by hand through its whole range, limp: where the stops are             once
    camera   where a pixel lies on the desk, how high the lens hangs, whether it hangs crooked      when the camera or desk moved
    hand     a block is held, lifted, put down and let go in front of the camera: is the hand
             where the joints say, in every direction, and how do both arms stand to each other?   after screws, weekly
    touch    soft touches on the bare desk: the same, quicker, for up and down alone                in between, when in doubt
    jaws     the jaws close on blocks of known width, and on nothing                                once
    lag      a tour of the desk at rising speed: by how much each joint trails, how fast it can go  when something got stiffer
    meet     where in the air both hands can hold a block                                           when an arm was moved

The order is the order to do them in: each one uses what the ones before it found. `next_one` says which is due. An arm of
which only the stops are known comes down one to three centimetres from where it should. `hand` can begin with that and the others can't: touches
would take it for the height of the arm, and jaws would tip a log over and measure another side of it. Both arms are measured the same way and
neither borrows a number from the other. """
from __future__ import annotations

import importlib
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from math import radians
from typing import TYPE_CHECKING, Any

from duo.config import MEASURED, as_toml, save_measured
from duo.errors import NotSafe

if TYPE_CHECKING:
    from duo.config import ArmConfig, Config
    from duo.duo import Duo

ORDER = ("limits", "camera", "hand", "touch", "jaws", "lag", "meet")
FOR_BOTH = ("camera", "meet")
"""these measure the whole desk; the others one arm at a time"""
FLY = ("hand", "touch", "jaws", "lag")
"""in these an arm moves by itself"""
FINDS = {"limits": "arms.{arm}.stops", "camera": "camera.h", "hand": "arms.{arm}.zero", "touch": "arms.{arm}.base.y", "jaws": "arms.{arm}.jaws.counts",
         "lag": "arms.{arm}.speed"}
"""the number by which one can tell when each was done last; `meet` writes none. What ordinary jobs say about lag is no tour: the speed is"""
TAKES = {"limits": "both arms limp, and somebody who moves this one by hand for a few minutes",
         "camera": "both arms folded up, a dozen blocks all over the desk, some on top of each other, and the desk's edges bare",
         "hand": "a small cube with a marker on top where the arm can fetch it, and else a bare desk",
         "touch": "a bare desk in front of the arm",
         "jaws": "a log that lies flat, one on its edge and a cube in front of the arm, each with a hand's width of room",
         "lag": "nothing higher than a few blocks on the desk",
         "meet": "nothing at all"}
"""what has to be there for each"""
FRESH = {"touch": 7, "hand": 7}
"""days after which a measurement is old; the others stay good until something is moved or taken apart"""
ELSEWHERE = 1.5
"""mm: a hand that turns out to be this far from where it was taken to be has learned its landing map from a fault"""


@dataclass(frozen=True)
class Measured:
    """One calibration's result."""

    what: str
    values: Mapping[str, Any]
    """as they go into duo.measured.toml: degrees, mm and raw counts, by the names duo.config lists. A table under a dotted
    name, such as "kinds.cube", goes into the section of that name, and everything else into the arm's own or the camera's"""
    left_over: float
    """what the fit couldn't explain, mm unless `unit` says otherwise"""
    unit: str
    good: bool
    """is that as good as it should be? False = nothing has been written"""
    words: str


def run(duo: Duo, what: str, *, arm: str | None = None, say: Callable[[str], None] = lambda line: None) -> list[Measured]:
    """One of the names above but `limits`, for one arm or for both. Writes what is good, and says each result as soon as it is there. Raises
    NotSafe when one that has to come first is missing.

    The numbers come into force when duo.toml is loaded again: the arms go on flying by the old ones until then."""
    if what not in ORDER:
        raise ValueError(f'there is no calibration called "{what}": it is one of {", ".join(ORDER)}')
    if what == "limits":
        raise NotSafe("for `limits` the arms have to be in nobody's hands but yours: calibrate.by_hand does it, and needs no Duo")
    if what in FLY:
        _what_comes_first(duo, what)
        duo.ready(measured=False)
    measure = importlib.import_module(f"duo.calibrate.{what}").measure
    if what in FOR_BOTH:
        return [_written(duo.config, "camera", measure(duo), say)]
    return [_written(duo.config, f"arms.{name}", _without_old_landing(duo.config.arm(name), measure(duo, duo.config.arm(name).name)), say)
            for name in ([arm] if arm else duo.config.arms)]


def by_hand(config: Config, *, arm: str | None = None, say: Callable[[str], None] = print) -> list[Measured]:
    """`limits`, for one arm or for both, one after the other. Opens the servo port itself, so nobody else may have it: a new arm can't be flown
    yet, and there need be no camera. `say` has to reach the person who moves the arm."""
    from duo.calibrate import limits

    return [_written(config, f"arms.{name}", limits.measure(config, name, say=say), say) for name in ([arm] if arm else config.arms)]


def _what_comes_first(duo: Duo, what: str) -> None:
    """Raises NotSafe while something is missing that this one can't do without. Both arms have to be known, also when only one is measured: it
    keeps clear of the other. In the simulator every arm is as it is believed to be, and there is no camera."""
    if duo.world is not None:
        return
    for before in ("limits", "camera", *(("hand",) if what != "hand" else ())):
        for name in duo.config.arms:
            if not duo.config.knows(FINDS[before].format(arm=name)):
                raise NotSafe(f"`{what}` needs what `{before}` finds. First `duo calibrate {before}{'' if before in FOR_BOTH else ' --arm ' + name}`.")


def _without_old_landing(arm: ArmConfig, result: Measured) -> Measured:
    """The landing map says by how much a block comes to rest beside where the hand was believed to be. When new zeros or a new base say that
    the hand is somewhere else, the map would go on making up for a fault that is gone, and would be the fault itself. So it goes back to 0 with
    the same write, and the result says so.

    `limits` moves counts and zero together, which moves no hand. And what the jaws read doesn't matter here: a block lies against the
    finger, and that is part of the hand."""
    if not result.good or result.what == "limits" or "landing" in result.values or not arm.landing.any():
        return result
    mm = _moves_the_hand(arm, result.values)
    if mm < ELSEWHERE:
        return result
    why = f". The landing map goes back to 0: it was learned while the hand was taken to be {mm:.0f} mm from where it is"
    return replace(result, values={**result.values, "landing": [0.0, 0.0, 0.0, 0.0]}, words=result.words + why)


def _moves_the_hand(arm: ArmConfig, values: Mapping[str, Any]) -> float:
    """By how many mm, seen from above, these numbers say that the hand is somewhere else than the old ones did, for the same servo counts:
    low over the desk and upright, in the middle of all the places it works at."""
    import numpy as np

    from duo.config import COUNTS_PER_RAD
    from duo.kinematics import AXLE, fk, ik

    way, out = (v.ravel() for v in np.meshgrid(radians(1.0) * np.array([-50, 0, 50]), np.linspace(130.0, 250.0, 7)))
    q = ik(np.stack([out * np.sin(way), np.full(len(out), 8.0), AXLE - out * np.cos(way)], 1), 0.0, roll=arm.home[4])[0]
    now = q + (arm.zero - np.asarray(values.get("zero", arm.zero), float)) / COUNTS_PER_RAD
    base = replace(arm.base, **{key: value if key in ("x", "z", "y") else radians(value) for key, value in values.get("base", {}).items()})
    moved = base.to_desk(fk(now).P) - arm.base.to_desk(fk(q).P)
    return float(np.median(np.hypot(moved[:, 0], moved[:, 2])))


def _written(config: Config, section: str, result: Measured, say: Callable[[str], None]) -> Measured:
    """Every table of a good result into the section it belongs to; and the result in words. When the file can't be written, its numbers are said,
    or minutes of measuring would be lost."""
    said = f"{result.what}{'' if section == 'camera' else ', ' + section.removeprefix('arms.') + ' arm'}: {result.words.rstrip('.')}."
    if not result.good:
        say(f"{said} Nothing was written.")
        return result
    tables = {section: {k: v for k, v in result.values.items() if "." not in k}}
    tables |= {k: v for k, v in result.values.items() if "." in k}
    try:
        for name, values in tables.items():
            if values:
                save_measured(config, name, values, left_over=result.left_over, note=f"{result.what}. {result.words}")
    except OSError as why:
        found = "\n".join(as_toml(name, values) for name, values in tables.items() if values)
        say(f"{said} But {MEASURED} can't be written: {why}. Close whatever has it open, and put this in by hand, or measure again:\n{found}")
        return replace(result, good=False)
    say(f"{said} Left over: {result.left_over:.2g} {result.unit}.")
    return result


def age(duo: Duo) -> list[str]:
    """What should be measured again, and why. [] = all is fresh enough."""
    return stale(duo.config)


def stale(config: Config, today: float | None = None) -> list[str]:
    """The same from the numbers alone: which were never measured, and which are older than they should be."""
    today, found = today or time.time(), []
    for what in ORDER:
        if what not in FINDS:
            continue
        for arm in config.arms if "{arm}" in FINDS[what] else [""]:
            name = FINDS[what].format(arm=arm)
            dates = [origin for dotted, origin in config.origin.items() if f"{dotted}.".startswith(f"{name}.") and MEASURED in origin]
            whose = f"{what}, {arm} arm" if arm else what
            if not dates:
                found.append(f"{whose}: never measured")
                continue
            days = min(_days(origin, today) for origin in dates)
            if days > FRESH.get(what, float("inf")):
                found.append(f"{whose}: {int(days)} days old")
    return found


def next_one(config: Config) -> str:
    """Which calibration is due, as it is typed, and what has to be on the desk for it. "" = all that is measured at all is fresh enough."""
    line = next(iter(stale(config)), "")
    if not line:
        return ""
    what, _, arm = line.partition(":")[0].partition(", ")
    return f"Next: `duo calibrate {what}{' --arm ' + arm.removesuffix(' arm') if arm else ''}`. That takes {TAKES[what]}."


def _days(origin: str, today: float) -> float:
    """How many days ago a number was measured, from what Config.origin says about it; 0 when that has no date in it."""
    date = re.search(r"\d{4}-\d\d-\d\d", origin)
    return 0.0 if date is None else (today - time.mktime(time.strptime(date.group(), "%Y-%m-%d"))) / 86400
