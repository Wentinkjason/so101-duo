"""What lies on the desk and has no name: a telephone, a cup, a hand that rests there. Nobody knows what it is or how high it stands,
so it is something to go round.

Whatever can't be bare desk counts, once everything the eyes know is taken out of the picture:

    its colour     is none that wood can have in this light
    it is dark     as no shadow is under these lamps
    it is skin     darker than the desk, and yet redder and yellower than the desk is in the shade. Light skin differs from wood in
                   the shade by no more than that, so there has to be a good deal of it, and lit desk beside it: deep in the shadow of
                   a tower the wood looks the same

Tried on 99 real pictures, and on 72 with a hand drawn into them; no real hand has been tried. In daylight or the light of two lamps all 54 hands
were seen, from very light skin to very dark; under a single dim lamp only the dark ones, and a look says so then. Not seen at all: what is thin, as a cable or a
pair of glasses, and bare wood that is no log.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from math import hypot, radians

import cv2
import numpy as np

from duo.eyes.blanks import shapes_of
from duo.eyes.camera import CameraMap
from duo.world import NAMELESS, Kind, Solid, Thing, corners, overlap, solid

HIGH = 160.0
"""mm: how high it is taken to be. Nobody has measured it, so this is a guess to be safe with: higher than a cup, a glass or a hand that rests
there, and no claw flies over it. A bottle is higher, and the arm behind a claw might meet it"""
RED, YELLOW = (-6, 9), (-7, 14)
"""shades redder and yellower than bare desk that wood can be: the same as in _outlines.ready"""
BRIGHT, DARK, SHADE = 1.35, 0.36, 0.93
"""times as bright as bare desk. Nothing wooden is above the first, hardly a shadow below the second; skin is below the third"""
SHADOW, DEEPEST, SKIN, PALER = 27.0, 10.0, 4.5, 2.0
"""a shadow is so many shades redder and yellower (both together) for all of the light it takes away, and never by more than the second. What is
so by the third more than that is no shadow; and right beside such a place the fourth is enough, or the fingers would be missing from a hand"""
AREAS = {"colour": 500.0, "dark": 1200.0, "skin": 4000.0}
"""mm^2 of each that it takes to be something; of several kinds together it takes a share of each. Smaller ones are a log's sunny end, the
dark between two logs, and the red light that lies in a shadow among towers"""
SHEET = 30000.0
"""mm^2: something white, as large as this, is a sheet of paper, and things may stand on it"""
ROUND_IT = 6.0
"""mm round everything that is known: there the colours run into each other"""
LOOSE, LONGEST = 0.6, 60.0
"""a box that is filled less than this, and longer than that many mm, is cut in two: two small boxes lie closer round an arm than one"""
SAME, CLOSE = 30.0, 10.0
"""mm: a box this near to where one was belongs to the same thing; and nearer and as large as it was, it is the very same box"""
LIT = 0.25
"""this much of what lies right round a piece of skin is desk in the light. Of all the hands that were drawn 0.29 and more was. In 99 pictures 46
places in the shadow of towers had the colour of skin, and two of them were as large as a hand and reached this"""
FINGER, SPREAD = 60.0, 2.2
"""mm from what is surely skin to where paler places still belong to it; and by how many times it may grow through them"""
FINGERS = 80.0
"""mm: as far as fingers reach from the back of a hand. The palest ones are missing from the boxes round it, and look like logs on their edge, any
height up: so nobody takes what is as near as that to skin"""
HIDES = 0.05
"""this much of a box behind an arm is enough for it to be as it was"""
IN_A_CLAW = 6000.0
"""mm^2: something smaller than this that hangs on an arm is what the arm has in its claw"""


def others(unlike: tuple[np.ndarray, np.ndarray, np.ndarray], where: CameraMap, kinds: dict[str, Kind], search: tuple[int, int, int, int], *,
           things: Sequence[Thing], fixed: Sequence[Solid], outline: np.ndarray, covered: np.ndarray, arms: np.ndarray, before: Sequence[Solid] = (),
           out: bool = False) -> tuple[list[Solid], list[Solid]]:
    """-> boxes round everything that none of `things` and `fixed` explains, all parts of one thing with the same name; and those of them, as they are
    seen now, that have the colour of skin.

    unlike    what blanks.unlike_desk says about the picture
    outline   (n, 2) the desk's corners, mm
    covered   (h, w) yes or no: what else is known, such as the paper of a marker
    arms      (h, w) where the arms are, with a margin. `out`: they aren't folded up, and one may be carrying something
    before    what was there a look ago: it keeps its name, and stays when an arm is in front of it"""
    left, up, right, down = search
    light, red, yellow = unlike
    off = np.ones(arms.shape, np.uint8)
    cv2.fillPoly(off, [where.to_pixel(outline).round().astype(np.int32)], 0)
    off = cv2.dilate(off, np.ones((15, 15), np.uint8)) | covered
    known = shapes_of(things, where, kinds, arms.shape, ROUND_IT) | _shown(fixed, where, arms.shape)

    def small(mask: np.ndarray) -> np.ndarray:
        return cv2.resize(mask[up:down, left:right].astype(np.uint8), light.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0

    wooden = (red > RED[0]) & (red < RED[1]) & (yellow > YELLOW[0]) & (yellow < YELLOW[1]) & (light < BRIGHT)
    more = np.where(wooden & (light < SHADE), red + yellow - np.minimum(SHADOW * (1 - light), DEEPEST), 0)
    marks = {"colour": ~wooden, "dark": wooden & (light < DARK), "skin": more > SKIN}
    mm2, known = (2 / where.scale()) ** 2, small(known)
    white = (yellow < -4) & (np.abs(red) < 10) & (light > 0.75)
    sheets = _large(white & ~small(off) | known, white, SHEET / mm2)
    free = ~(known | small(off) | small(arms) | sheets & white)
    count, which, stats, _ = cv2.connectedComponentsWithStats(_open(np.logical_or.reduce(list(marks.values())) & free))
    beside = cv2.dilate(small(arms).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    found, skin, seen = [], [], [s for s in before if s.name.startswith(NAMELESS)]
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] * mm2 < min(AREAS.values()):
            continue
        it = which == i
        parts = {name: float((it & mask).sum()) * mm2 / AREAS[name] for name, mask in marks.items()}
        if not _is_lit_round(it, light, free):
            parts["skin"] = 0.0
        if sum(parts.values()) < 1:
            continue
        if parts["skin"] > 0.5:
            it = _with_fingers(it, more, free, round(FINGER / mm2 ** 0.5))
        v, u = np.nonzero(it)
        boxes = _boxes(where.to_desk(np.column_stack([2 * u + left + 0.5, 2 * v + up + 0.5])).astype(np.float32), 2 / where.scale())
        in_a_claw = out and len(u) * mm2 < IN_A_CLAW and (it & beside).any() and not any(overlap(b, s) for b in boxes for s in seen)
        if not in_a_claw:
            found.append(boxes)
            skin += boxes if parts["skin"] > 0.5 else []
    return _named(found, seen, [s for s in seen if out and _behind(s, arms, where)]), skin


def _open(mask: np.ndarray) -> np.ndarray:
    """Without what is thinner than a centimetre."""
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


def _is_lit_round(it: np.ndarray, light: np.ndarray, free: np.ndarray) -> bool:
    """Is there desk in the light a centimetre beside it?"""
    near, far = (cv2.dilate(it.astype(np.uint8), np.ones((n, n), np.uint8)) > 0 for n in (9, 17))
    round_it = light[far & ~near & free]
    return bool(round_it.size and (round_it > 0.9).mean() > LIT)


def _with_fingers(hand: np.ndarray, more: np.ndarray, free: np.ndarray, reach: int) -> np.ndarray:
    """A piece of skin, with the paler places round it that hang together with it. Should that be a great deal more, it is a shadow."""
    near = cv2.dilate(hand.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=reach) > 0
    _, which = cv2.connectedComponents(_open(hand | (more > PALER) & near & free))
    whole = np.isin(which, np.setdiff1d(which[hand], [0]))
    return whole if whole.sum() < SPREAD * hand.sum() else hand


def touches(things: Sequence[Thing], kinds: dict[str, Kind], boxes: Sequence[Solid], near: float = 4.0) -> set[str]:
    """The names of those that lie within `near` mm of something without a name."""
    return {t.name for t in things if any(overlap(solid(kinds[t.kind], t), box, near) for box in boxes)}


def _shown(fixed: Sequence[Solid], where: CameraMap, size: tuple[int, int]) -> np.ndarray:
    """(h, w) yes or no: where these show, foot to top, and a finger's breadth round them."""
    mask = np.zeros(size, np.uint8)
    for s in fixed:
        rim = corners(Kind("", (s.long, s.wide, 1.0)), Thing("", "", s.x, s.z, s.yaw), 2 * ROUND_IT)
        if s.round:
            a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            rim = np.array([s.x, s.z]) + (s.long / 2 + 2 * ROUND_IT) * np.column_stack([np.cos(a), np.sin(a)])
        seen = [where.to_pixel(rim, y) for y in (s.foot, min(s.foot + s.high, 0.8 * where.height))]
        cv2.fillConvexPoly(mask, cv2.convexHull(np.concatenate(seen).astype(np.float32)).round().astype(np.int32), 1)
    return mask > 0


def _behind(box: Solid, arms: np.ndarray, where: CameraMap) -> bool:
    """Is an arm in front of a part of it?"""
    a, b = (g.ravel() for g in np.meshgrid(np.linspace(-0.5, 0.5, 9), np.linspace(-0.5, 0.5, 9)))
    c, s = np.cos(box.yaw), np.sin(box.yaw)
    spots = where.to_pixel(np.column_stack([box.x + c * a * box.long - s * b * box.wide, box.z + s * a * box.long + c * b * box.wide]))
    u, v = np.clip(spots.astype(int), 0, np.array(arms.shape[::-1]) - 1).T
    return bool(arms[v, u].mean() > HIDES)


def _large(joined: np.ndarray, counts: np.ndarray, least: float) -> np.ndarray:
    """The pieces of `joined` in which at least so many pixels are in `counts` as well."""
    n, which = cv2.connectedComponents(joined.astype(np.uint8))
    enough = np.bincount(which.ravel(), (joined & counts).ravel(), n) >= least
    enough[0] = False
    return enough[which]


def _boxes(spots: np.ndarray, side: float) -> list[Solid]:
    """Boxes that hold all of these (n, 2), mm. Each spot stands for a square of `side` mm."""
    (x, z), (a, b), turn = cv2.minAreaRect(spots)
    a, b = a + side, b + side
    if max(a, b) > LONGEST and len(spots) * side ** 2 < LOOSE * a * b:
        way = np.array([np.cos(radians(turn)), np.sin(radians(turn))]) if a > b else np.array([-np.sin(radians(turn)), np.cos(radians(turn))])
        first = (spots - (x, z)) @ way < 0
        if first.any() and not first.all():
            return [*_boxes(spots[first], side), *_boxes(spots[~first], side)]
    return [Solid(NAMELESS, float(x), float(z), radians(turn), float(a), float(b), 0.0, HIGH)]


def _named(found: Sequence[list[Solid]], before: Sequence[Solid], behind: Sequence[Solid]) -> list[Solid]:
    """Each with the name it had, and where nothing has changed the very box it had: a plan would otherwise be made for nothing."""
    out, used = list(behind), {s.name for s in before}
    for boxes in ([b for b in boxes if not any(overlap(b, s) for s in behind)] for boxes in found):
        if not boxes:
            continue
        near = [(hypot(s.x - b.x, s.z - b.z), s.name) for s in before for b in boxes]
        name = min(near)[1] if near and min(near)[0] < SAME else next(f"{NAMELESS} {n}" for n in range(1, 1000) if f"{NAMELESS} {n}" not in used)
        used.add(name)
        for b in boxes:
            was = next((s for s in before if s.name == name and hypot(s.x - b.x, s.z - b.z) < CLOSE
                        and abs(max(s.long, s.wide) - max(b.long, b.wide)) < CLOSE and abs(min(s.long, s.wide) - min(b.long, b.wide)) < CLOSE), None)
            out.append(was or replace(b, name=name))
    return list(dict.fromkeys(out))
