"""Bare wooden logs: no marker, little contrast, often side by side. What they have is four straight edges and a known size.

    find    every log in a picture, without being told where to look
    seen    the same, with what a Thing has no room for: what lies on what, and why a log isn't sure
    refine  one log whose place is roughly known

How it is done, one file a step:

    _wood_search    an outline is tried at every place and every turn; the best 100 places go on
    _wood_fit       each is slid and turned until its sides lie on edges
    _wood_choose    each is measured, and they are settled together: the best is a log, and takes away what it explains
    _wood_height    who lies on whom, and how high

    python -m duo.eyes.wood look [PICTURE OR ADDRESS] OUT.jpg       draws what it finds

The first call on a machine takes half a minute, because the compiled parts are made then. They are kept.
Labelled pictures to test against are in tests/data/wood.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import atan2, exp, hypot, pi, radians

import cv2
import numpy as np

from duo.eyes._box import lay
from duo.eyes._outlines import LONG, PX_PER_MM, THICK, WIDE, Lens, Picture, covers, ready
from duo.eyes._wood_choose import CLEAR, WEIGHTS, Guesses, choose
from duo.eyes._wood_fit import fit
from duo.eyes._wood_height import Buried, Height, heights
from duo.eyes._wood_search import guesses
from duo.eyes.camera import CameraMap
from duo.world import GUESS, Kind, Thing, height

LOG = Kind("log", (LONG, WIDE, THICK))
LISTED = -1.75
"""a score from which on a place is called a log at all"""
MORE = 1.5
"""what a log under others needs on top of that: among edges that belong to other logs more goes wrong"""
HALF, STEEP = -0.75, 1.3
"""the score that makes it half sure, and how fast that changes. On pictures the weights had not seen nine in ten answers were right
round this score, a quarter from -2.5 to -2, and 99 in 100 from 1 up"""
UNSURE = 0.45
"""the most that is said of a log whose place along its length can't be seen"""
SAME_PX, SAME_TURN = 8.0, 0.2
"""a log this near to where a known one was, in the picture, is that one"""
COVERED, STILL = 0.25, 0.5
"""a known log nobody found is still there when others cover this much of its rim or more, and what shows of it is this clear. Of the
buried logs in the tuning pictures 98 % are, and 5 % of places 10 to 30 mm beside them"""


@dataclass(frozen=True)
class Seen:
    """One log, and what its Thing has no room for."""

    thing: Thing
    rests_on: tuple[str, ...]
    carries: tuple[str, ...]
    """names of the logs it lies on, and of those that lie on it"""
    foot_sure: float
    """0..1: how likely it is that it lies that high"""
    between: tuple[float, float] | None
    """mm: where it lies most likely, and how low it can be. None = nobody has asked the picture"""
    shadow: bool
    """did its shadow say something about that? False when the light throws none that can be measured, or none falls on bare desk"""
    why: str
    """what isn't sure about it, in words; "" = nothing"""


@dataclass(frozen=True)
class View:
    """From the picture that came to the one that is worked on, and back."""

    where: CameraMap
    left: float
    up: float
    """pixels cut off"""
    times: float
    """how much larger it was made"""
    unit: float
    """mm a log-millimetre: 1 for a log of 75 x 25 x 15"""

    def work(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv, float) - (self.left, self.up) + 0.5) * self.times - 0.5

    def given(self, uv: np.ndarray) -> np.ndarray:
        return (np.asarray(uv, float) + 0.5) / self.times - 0.5 + (self.left, self.up)


def find(images: np.ndarray | Sequence[np.ndarray], where: CameraMap, kind: Kind = LOG,
         search: tuple[int, int, int, int] | None = None, *, known: Sequence[Thing] = (), hidden: np.ndarray | None = None,
         lamps: Sequence[tuple[float, float]] = ()) -> list[Thing]:
    """Every log, WITHOUT being told where to look: flat, on edge, and stacked. Not yet: on end.

    images   blue green red, one or several of the same desk: they are averaged, three are plenty
    where    the camera map. What it says is believed: a picture of another size needs another map
    search   the part of the picture the desk is in: left, top, right, bottom. Else all of it
    known    the logs of a look ago: one that is still where it was keeps its name, and its height unless the picture says otherwise.
             One that only peeks out from under others is recognised too, and carries them
    hidden   (h, w) yes or no: where an arm is in front of the desk. Nothing is looked for there
    lamps    for each lamp where a shadow falls: mm of x and of z for every mm of height. Shadows say best how high a log lies

    A log it isn't sure of is in the list with `sure` below 0.5; `seen` has the reason."""
    return [s.thing for s in seen(images, where, kind, search, known=known, hidden=hidden, lamps=lamps)]


def seen(images: np.ndarray | Sequence[np.ndarray], where: CameraMap, kind: Kind = LOG,
         search: tuple[int, int, int, int] | None = None, *, known: Sequence[Thing] = (), hidden: np.ndarray | None = None,
         lamps: Sequence[tuple[float, float]] = (), none: Callable[[Sequence[Thing]], Sequence[bool]] | None = None) -> list[Seen]:
    """As `find`, from the left to the right. `none`: asked about all of them as they would lie if nobody knew what is under them, before that is
    settled: True = this is no log. One that is none would else lift others."""
    guess, picture, view = measured(images, where, kind, search, hidden)
    taken, scores = choose(guess, LISTED, MORE)
    if none is not None and taken:
        high = [max(0.0, guess.tops[m] - (WIDE if guess.faces[m] == THICK else THICK)) * view.unit for m in taken]
        wrong = none([_thing(view, guess, m, kind, "", foot, 1 / (1 + exp(STEEP * (HALF - score))))
                      for m, foot, score in zip(taken, high, scores, strict=True)])
        taken, scores = ([v for v, no in zip(values, wrong, strict=True) if not no] for values in (taken, scores))
    before = [t for t in known if t.kind == kind.name and t.up != "end"]
    spots = [_spot(view, t, kind) for t in before]
    same = _same(guess, taken, before, spots)
    feet = [None if j is None else before[j].foot / view.unit for j in same]
    lost = [j for j in range(len(before)) if j not in same]
    places = [Buried(spots[j], before[j].foot / view.unit, before[j].up == "edge") for j in lost]
    shows = _shows(picture, guess, taken, places)
    buried = [(before[j], place, share) for j, place, share in zip(lost, places, shows, strict=True) if share is not None]
    middle = where.to_desk(view.given(np.array(picture.gray.shape[::-1]) / 2))
    begun = where.to_pixel(middle)
    thrown = [(where.to_pixel(middle + np.array(lamp)) - begun) * view.times * view.unit for lamp in lamps]
    high = heights(picture, guess, taken, feet, [place for _, place, _ in buried], thrown)
    names = _names(same, before, kind, [guess.boxes[m, 0] for m in taken]) + [t.name for t, _, _ in buried]
    out = [Seen(replace(t, sure=min(t.sure, UNSURE)), (), tuple(names[k] for k, other in enumerate(high) if len(taken) + b in other.on), 1.0, None, False,
                f"{100 * share:.0f} % of its rim shows, just where it was; the rest is under others") for b, (t, _, share) in enumerate(buried)]
    for i, (m, score, h) in enumerate(zip(taken, scores, high, strict=True)):
        sure, why = _doubts(guess, m, score, h, [names[k] for k in h.over])
        out.append(Seen(_thing(view, guess, m, kind, names[i], h.foot * view.unit, sure), tuple(names[k] for k in h.on),
                        tuple(names[k] for k, other in enumerate(high) if i in other.on), h.sure, (h.likely * view.unit, h.least * view.unit), h.shadow, why))
    return sorted(out, key=lambda s: s.thing.x)


def _thing(view: View, guess: Guesses, m: int, kind: Kind, name: str, foot: float, sure: float) -> Thing:
    """Guess number m, if it lies that high."""
    up = "edge" if guess.faces[m] == THICK else "flat"
    way = np.array([np.cos(guess.boxes[m, 2]), np.sin(guess.boxes[m, 2])]) * 30
    a, b = view.where.to_desk(view.given(np.array([guess.boxes[m, :2] - way, guess.boxes[m, :2] + way])), foot + height(kind, up))
    return Thing(kind.name, name, float(a[0] + b[0]) / 2, float(a[1] + b[1]) / 2, _half_turn(atan2(b[1] - a[1], b[0] - a[0])), foot, up, sure)


def measured(images: np.ndarray | Sequence[np.ndarray], where: CameraMap, kind: Kind = LOG,
             search: tuple[int, int, int, int] | None = None, hidden: np.ndarray | None = None) -> tuple[Guesses, Picture, View]:
    """The first three steps: all the places a log could be at, and what was measured there."""
    image = images if isinstance(images, np.ndarray) and images.ndim == 3 else np.mean(np.stack(list(images)), 0).round().astype(np.uint8)
    h, w = image.shape[:2]
    left, up, right, down = (0, 0, w, h) if search is None else (max(0, search[0]), max(0, search[1]), min(w, search[2]), min(h, search[3]))
    unit = kind.size[0] / LONG
    if max(abs(kind.size[1] / unit - WIDE), abs(kind.size[2] / unit - THICK)) > 1.5:
        raise ValueError(f"these eyes know logs shaped like {LONG:g} x {WIDE:g} x {THICK:g} mm, and {kind.name!r} is {kind.size}")
    if min(right - left, down - up) < 100:
        raise ValueError(f"there is too little picture to look at: {right - left} x {down - up} pixels")
    times = PX_PER_MM / (where.scale() * unit)
    times = 1.0 if abs(times - 1) < 0.03 else times
    image = image[up:down, left:right]
    if times != 1:
        image = cv2.resize(image, None, fx=times, fy=times, interpolation=cv2.INTER_AREA if times < 1 else cv2.INTER_CUBIC)
    if hidden is not None:
        hidden = cv2.resize(hidden[up:down, left:right].astype(np.uint8), image.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    view = View(where, left, up, times, unit)
    lens = Lens(view.work(where.below), where.height / unit, where.scale() * unit * times)
    picture = ready(image)
    boxes, faces, search_score = guesses(picture, lens)
    boxes, tops = fit(picture, lens, boxes, faces)
    return Guesses(lens, picture.desk, boxes, faces, tops, search_score).measure(picture, hidden), picture, view


def refine(images: np.ndarray | Sequence[np.ndarray], where: CameraMap, guess: Thing, kind: Kind, *, reach: float = 7.0) -> tuple[Thing, int]:
    """One log whose place is known to within `reach` mm -> where it really is, and how many of its four edges were seen. A few
    milliseconds, where `find` takes a hundred. With fewer than three edges it may as well be gone."""
    image = images if isinstance(images, np.ndarray) and images.ndim == 3 else np.mean(np.stack(list(images)), 0).round().astype(np.uint8)
    laid = lay(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), where, [guess], {guess.kind: kind}, reach=reach, turn=radians(10))[0]
    return laid.thing, laid.sides


def _doubts(guess: Guesses, m: int, score: float, h: Height, over: Sequence[str]) -> tuple[float, str]:
    """-> how sure it is that this is a log and lies there, and what speaks against it, in words."""
    sure, why = 1 / (1 + exp(STEEP * (HALF - score))), []
    value = dict(zip(WEIGHTS, guess.values[m], strict=True))
    near, far = guess.hidden[m, 12:14].all(), guess.hidden[m, 14:16].all()
    if near or far:
        sure = min(sure, UNSURE)
        by = f"under {' and '.join(over)}" if over else "behind something"
        why.append(f"{'both its ends are' if near and far else 'one end is'} hidden {by}, so where it lies along its length is a guess")
    if sure < 0.5 and not (near or far):
        if value["dark all round"] > 0.4:
            why.append("it could be a shadow: no side of it is lit")
        elif value["spoken for"] > 0.5:
            why.append("most of its rim could as well be its neighbours'")
        elif value["weaker side"] < 0.35:
            why.append("one of its long sides can hardly be made out")
        elif value["weaker end"] < 0.35:
            why.append("one of its ends can hardly be made out")
        elif value["line across"] > 0.35:
            why.append("a line runs across it, so it could be two things")
        else:
            why.append("its outline is faint")
    if h.sure < GUESS:
        why.append("how high it lies is a guess" + ("" if h.shadow else ", because its shadow can't be measured") + ", on the high side")
    return sure, "; ".join(why)


def _half_turn(yaw: float) -> float:
    """A log turned end for end is the same log: between -90 and 90 degrees."""
    return (yaw + pi / 2) % pi - pi / 2


def _spot(view: View, thing: Thing, kind: Kind) -> np.ndarray:
    """(3,) where the top of a known log would show in the working picture: u, v, turn."""
    way = np.array([np.cos(thing.yaw), np.sin(thing.yaw)]) * 30
    a, b = view.work(view.where.to_pixel(np.array([[thing.x, thing.z] - way, [thing.x, thing.z] + way]), thing.foot + height(kind, thing.up)))
    return np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, atan2(b[1] - a[1], b[0] - a[0])])


def _same(guess: Guesses, taken: Sequence[int], before: Sequence[Thing], spots: Sequence[np.ndarray]) -> list[int | None]:
    """For each log that was found, which of the known ones it is."""
    near = []
    for i, m in enumerate(taken):
        for j, (thing, spot) in enumerate(zip(before, spots, strict=True)):
            off = hypot(*(guess.boxes[m, :2] - spot[:2]))
            if off < SAME_PX and abs(_half_turn(guess.boxes[m, 2] - spot[2])) < SAME_TURN and (thing.up == "edge") == (guess.faces[m] == THICK):
                near.append((off, i, j))
    out: list[int | None] = [None] * len(taken)
    for _, i, j in sorted(near):
        if out[i] is None and j not in out:
            out[i] = j
    return out


def _shows(picture: Picture, guess: Guesses, taken: Sequence[int], places: Sequence[Buried]) -> list[float | None]:
    """Known logs that weren't found, and the found ones over them: how much of each one's rim shows, 0..1, when it is still there,
    else None."""
    if not places:
        return []
    faces = np.array([THICK if p.edge else WIDE for p in places])
    tops = np.array([p.foot + (WIDE if p.edge else THICK) for p in places])
    look = Guesses(guess.lens, guess.desk, np.array([p.box for p in places]), faces, tops, np.zeros(len(places))).measure(picture)
    out: list[float | None] = []
    for i in range(len(places)):
        under = np.array([any(covers(guess.boxes[m], guess.long[m], guess.wide[m], u, v, 2.0) for m in taken) for u, v in look.at[i, :16]])
        open_ = ~under & ~look.hidden[i, :16]
        there = under.mean() >= COVERED and (not open_.any() or look.pieces[i, :16, CLEAR][open_].mean() >= STILL)
        out.append(float(open_.mean()) if there else None)
    return out


def _names(same: Sequence[int | None], before: Sequence[Thing], kind: Kind, order: Sequence[float]) -> list[str]:
    """Known ones keep theirs, new ones get the next free number, from the left to the right."""
    used, out, n = {t.name for t in before}, [""] * len(same), 0
    for i in sorted(range(len(same)), key=lambda i: order[i]):
        j = same[i]
        if j is not None:
            out[i] = before[j].name
            continue
        n += 1
        while f"{kind.name} {n}" in used:
            n += 1
        out[i] = f"{kind.name} {n}"
    return out


if __name__ == "__main__":
    from duo.eyes._wood_look import main

    raise SystemExit(main())
