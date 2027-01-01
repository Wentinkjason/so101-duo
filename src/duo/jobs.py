"""What each command does once there is a Duo. The server and `--sim` both use these, so a job is the same in both.

A job is a small dict, as it goes through the server's pipe: {"do": "tower", "dry": False, ...}; what else it may hold is what
`duo.cli.parser` has for that command.
"""
from __future__ import annotations

import importlib
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from duo import guard, sketch
from duo.build import build, drawn
from duo.config import Config
from duo.errors import ConfigError, NotClear, NotSafe, NoWay, OutOfReach
from duo.eyes import NOT_SEEN
from duo.plan.moves import Keep, Move, Moves
from duo.shows import SHOWS
from duo.trust import Trust, first_look
from duo.world import NAMELESS, Desk, near

if TYPE_CHECKING:
    from duo.duo import Duo
    from duo.eyes.look import Eyes

Say = Callable[[str], None]
KINDS_TYPED = ("tidy", "tower", "wheel")
"""the commands that may be told which kinds of blocks"""
AS_LISTED = 600.0
"""seconds: for so long the names in the list of the last `duo look` count"""
TURNED = {"flat": "edge", "edge": "flat"}


class Onlooker:
    """A Duo without arms: enough to look, and to say what would be done. Opens no servo port."""

    def __init__(self, config: Config, eyes: Eyes) -> None:
        self.config, self.eyes, self.desk = config, eyes, Desk()

    def look(self) -> Desk:
        self.desk = self.eyes.look(self.desk if self.desk.things else None).desk
        return self.desk

    def close(self) -> None:
        """Let go of the camera: a webcam goes to one program at a time."""
        if (camera := getattr(self.eyes, "camera", None)) is not None:
            camera.close()


def needs_arms(job: Mapping[str, Any]) -> bool:
    return not (job["do"] == "look" or job.get("dry"))


def do(duo: Duo | Onlooker, job: Mapping[str, Any], say: Say) -> bool:
    """Do it. -> is it done? If not, the last thing said is why."""
    name = job["do"]
    if name == "look":
        return look(duo, say)
    if name == "home":
        return go_home(duo, job, say)
    if name == "pass":
        return hand_over(duo, job, say)
    if name == "calibrate":
        return measure(duo, job, say)
    unknown = [word for word in job.get("what", ()) if word not in duo.config.kinds] if name in KINDS_TYPED else []
    if unknown:
        raise ConfigError(f"no kind of block is called {' or '.join(map(repr, unknown))}. duo.toml has {', '.join(duo.config.kinds)}")
    show = importlib.import_module(SHOWS[name][0])
    if hasattr(show, "drawing") and (job.get("dry") or not hasattr(show, "perform")):
        return from_a_drawing(duo, show, job, say)
    if job.get("dry"):
        raise NotSafe(f"what {name!r} does can't be said beforehand. --sim shows it, and moves nothing either")
    return act(duo, show, job, say)


def go_home(duo: Duo, job: Mapping[str, Any], say: Say) -> bool:
    """Both arms folded up, by the desk as it is now."""
    if getattr(duo, "world", None) is None and (why := guard.stands_anywhere(duo.config)):
        raise NotSafe(why)                        # (a simulated arm stands where it is believed to)
    try:
        duo.home(fresh=True, blind=bool(job.get("blind")))
    except NotClear as no:
        raise NotClear(f"{no} See that nobody reaches in and ask again. If it is the camera that is wrong, `duo home --blind` does without it.") from no
    say("Both arms are folded up.")
    return True


def look(duo: Duo | Onlooker, say: Say) -> bool:
    """What is on the desk, as a list and as a picture, and both in the folder for runs: look.jpg and look.json."""
    config, body = duo.config, getattr(duo, "body", None)
    config.runs.mkdir(parents=True, exist_ok=True)
    seen = duo.eyes.look(duo.desk if duo.desk.things else None, arms=body.state() if body else None)
    duo.desk, picture = seen.desk, config.runs / "look.jpg"
    if seen.frames:
        from duo.eyes.look import draw

        draw(seen, config, str(picture))
    else:
        sketch.draw(seen.desk, config, path=picture)
    seen.desk.save(config.runs / "look.json")
    trust = Trust(config)
    trust.of(seen.desk)
    for line in (*_listed(seen.desk), f"Not seen at all: {NOT_SEEN}.", *seen.doubts, trust.words() and f"Left alone by every job: {trust.words()}.", f"As a picture: {picture}"):
        if line:
            say(line)
    return True


def from_a_drawing(duo: Duo | Onlooker, show: Any, job: Mapping[str, Any], say: Say) -> bool:
    """A tower, a house, a tidy desk: look, draw, build."""
    stacks, what = bool(job.get("stacks")), tuple(job.get("what", ()))
    draw = partial(show.drawing, config=duo.config, **({"only": what} if what and job["do"] == "tidy" else {"kinds": what} if what else {}))
    seen = first_look(duo, say=say)
    goal = drawn(draw, seen, duo.config, stacks=stacks)
    left = show.left_out(Trust(duo.config, stacks=stacks).of(seen), duo.config, only=what) if job["do"] == "tidy" else {}
    so = "Left as they lie: " + "; ".join(f"{name}, {why}" for name, why in sorted(left.items()))
    if not goal:
        say(so if left else "There is nothing to do.")
        return not left
    report = build(duo, goal, dry=bool(job.get("dry")), say=say, stacks=stacks, partly=job["do"] == "tidy",
                   again=draw if job["do"] == "tidy" else None)
    if report.moves:
        say(f"{len(report.moves)} moves, {report.arm_seconds:.0f} s of them moving, {report.seconds:.0f} s in all.")
    if left:
        say(so)
    return bool(job.get("dry")) and not report.why or report.finished and not left


def act(duo: Duo, show: Any, job: Mapping[str, Any], say: Say) -> bool:
    """Something for both hands at once. Every one of them gets what was typed for it, and nothing else. -> is it done? A jenga is when every
    log was caught and nothing else moved."""
    name, what = job["do"], list(job.get("what", ()))
    if name == "jenga":
        caught = [c.ok for c in show.perform(duo, turns=job.get("turns", 1), stacks=bool(job.get("stacks")), say=say)]
        duo.home()
        if not all(caught):
            say(f"The tower stands again. Caught, and nothing else moved: {sum(caught)} of {len(caught)} times.")
        return all(caught)
    else:
        duo.ready()
        show.perform(duo, **({"lines": what[0]} if name == "draw" else {"kinds": what} if name == "wheel" and what else {}))
    duo.home()
    return True


def hand_over(duo: Duo, job: Mapping[str, Any], say: Say) -> bool:
    """One log from one hand to the other, in the air, and down again on its other side: the one that was named, else the nearest."""
    _as_listed(duo)
    config, trust = duo.config, Trust(duo.config)
    desk = trust.of(first_look(duo, say=say))
    alone = sorted({t.name for t in duo.desk.things} & set(job.get("what", ())) - {t.name for t in desk.things if t.sure >= 0.5})
    if alone:
        say(f"{', '.join(alone)} is left alone: {trust.words() or 'it is in the holder, or nobody can see it well enough'}")
        return False
    moves = Moves(desk, config)
    middle = sum(config.arm(name).base.x for name in ("left", "right")) / 2
    names = list(job.get("what", ())) or [t.name for t in sorted(desk.things, key=lambda t: math.hypot(t.x - middle, t.z))]
    why = "nothing on the desk can be passed across: that takes a log that one hand can get at"
    ready = False
    for name in names:
        thing = desk.find(name)
        for move in moves.parks(name, Keep(desk, [], config, moves.memory), 4, up=TURNED.get(thing.up, "")) if thing.up in TURNED else []:
            if not ready:
                duo.ready()
                ready = True
            say(f"{move.hand} hand takes {name}, the other one sets it down {'on its edge' if move.to.up == 'edge' else 'flat'}")
            try:
                duo.pass_across(thing, move.to, giver=move.hand)
            except (NoWay, OutOfReach) as no:     # before anything has moved: the next spot
                why = str(no)
                continue
            duo.home()
            return _where_it_should_be(duo, move, say)
    say(why)
    return False


def _as_listed(duo: Duo) -> None:
    """Whoever types "log 7" has read it in the list of the last `duo look`. That one may have been another program's, and this one would hand
    out the names afresh: so it goes by that list, as long as it is fresh."""
    listed = duo.config.runs / "look.json"
    if not duo.desk.things and getattr(duo, "world", None) is None and listed.exists() and time.time() - listed.stat().st_mtime < AS_LISTED:
        duo.desk = Desk.load(listed)


def _where_it_should_be(duo: Duo, move: Move, say: Say) -> bool:
    there = next((t for t in duo.look().things if t.name == move.thing), None)
    if there is None:
        say(f"{move.thing} is nowhere to be seen")
        return False
    off = math.hypot(there.x - move.to.x, there.z - move.to.z)
    good = near(replace(there, foot=move.to.foot), move.to, mm=12.0, deg=12.0, kind=duo.config.kinds[there.kind])
    say(f"{move.thing} stands {off:.0f} mm from where it was to go" + ("" if good else ", and not as it should"))
    return good


def measure(duo: Duo, job: Mapping[str, Any], say: Say) -> bool:
    """One of the calibrations. What it finds counts from the next job on."""
    from duo import calibrate

    return all(m.good for m in calibrate.run(duo, job["what"][0], arm=job.get("arm"), say=say))


def _listed(desk: Desk) -> list[str]:
    """One line a thing: where it is, mm; how it is turned, degrees; how high it lies, which side is up, how sure that is."""
    lines = [f"{'':12}{'x':>7}{'z':>7}{'turn':>7}{'foot':>6}  {'up':6}{'sure':>5}"]
    lines += [f"{t.name:12}{t.x:7.0f}{t.z:7.0f}{math.degrees(t.yaw):7.0f}{t.foot:6.0f}  {t.up:6}{t.sure:5.1f}  {t.height_in_words}".rstrip() for t in sorted(desk.things, key=lambda t: (t.kind, t.x))]
    return lines + [f"{s.name:12}{s.x:7.0f}{s.z:7.0f}{math.degrees(s.yaw):7.0f}{s.foot:6.0f}  {'go round it' if s.name.startswith(NAMELESS) else 'never moves'}"
                    for s in desk.fixed]
