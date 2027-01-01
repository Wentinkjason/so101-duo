"""One look at work: from a picture to the things in it. What `look.Eyes` calls, step by step:

    1. the bare logs are found, and each is laid on its edges once more, to a tenth of a millimetre; what has no edges of its own was none
    2. markers are read: quickly everywhere, then with care where one should be or where something white is
    3. the turning holder, and the blocks with a marker, each set on what it stands on
    4. what is white and nobody has explained is fitted with the blocks that are still missing
    5. what is left that can't be bare desk is something without a name, and is gone round: _other.py
    6. each thing gets back the name it had. What was there before and isn't found is looked for right where it was; else an arm hides
       it, or others lie on it, or it is gone
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from math import cos, hypot, radians, sin

import cv2
import numpy as np

from duo.config import Config
from duo.eyes import _other, _wheel, blanks, tags, wood
from duo.eyes._box import Laid, lay
from duo.eyes._names import named, partners
from duo.eyes._outlines import LONG, THICK, WIDE
from duo.eyes.camera import CameraMap
from duo.world import Desk, Kind, Solid, Thing, corners, height, outline, overlap, solid

STAYED = 25.0
"""mm: a thing this near to where one of its kind was is that one"""
HIDES = 0.15
"""this much of a thing behind an arm is enough for the eyes to miss it"""
COVERED, PARTLY = 0.6, 0.2
"""this much of a thing under others is enough to believe that it is still there; and this much, if what shows of it is in its place"""
UNSURE, THERE = 0.45, 0.9
"""the most that is said of a thing that others lie on, and of one that was found only by looking right where it was"""
PHANTOM = 0.4
"""a log less sure than this, of which no more than two sides have an edge, is none: of 452 real ones not a single one was like that"""
INTO = -4.0
"""mm: two outlines that overlap by more than this can't both stand on the desk"""
ROUND_IT = 45
"""pixels round the spot where a marker should be that are read once more, more carefully"""
PAPER, ALL_OF_IT = 1.9, 2.3
"""a marker's white paper is this many times as wide as the marker, and with its edges and its shadow so many"""
IN_THE_SHADE = 0.82
"""times as bright as bare desk in the light: a log darker than this lies deep in the shade, or is somebody's finger. Of 1154 logs in real
pictures 97 % were brighter; of 22 drawn fingers that had been taken for logs none was"""
INSIDE = -6.0
"""mm: a block with its outline so deep in something without a name stands on it"""
HAND = 40.0
"""mm: no part of a hand that rests on the desk is taken for a block that lies higher than this, unless it is as dark as that"""
DIM = 115.0
"""shades, 0 to 255: a desk darker than this is lit by one weak lamp. Its shadows are then as red and as yellow as skin. Real pictures had 97 on
two such evenings and 133 to 167 else"""
aside = ThreadPoolExecutor(2, thread_name_prefix="eyes aside")
"""for what can be done while the logs are being searched, which takes longest"""
MERE_LINE = 8.0
"""shades: what is no brighter on one side of an edge than on the other by this is a line, not the side of a log"""
BARE, NOTHING, SHOWS = (6.0, 0.72, 1.25), 0.95, 0.3
"""bare desk: no redder or yellower than that, in shades, and as bright as the desk round there, give or take; so much of a place has to be bare for
nothing to stand there; and that share of it has to be on the desk and in the picture, or nobody can tell"""
EDGE, ON_EDGE = 4.0, 8.0
"""mm: what has its middle nearer to the desk's edge than the first, or beyond it, would fall off: it is a line on the floor. What has
a side nearer to it than the second may be the edge itself: nobody measures a desk better than that"""


class Scene:
    """The picture, what hides parts of it, and what was there before."""

    def __init__(self, image: np.ndarray, singles: Sequence[np.ndarray], config: Config, where: CameraMap, before: Desk | None,
                 hidden: np.ndarray, near: np.ndarray, out: bool = False) -> None:
        """`image`: all of them as one; `singles`: one by one. `hidden`, `near`: (h, w) what an arm is in front of, and the same with a
        good margin. `out`: the arms aren't both folded up, so their shadows may fall anywhere."""
        self.shadows = out and before is not None
        """may what looks like one more log be desk between two edges of an arm's shadow? Only who knows what was there can tell"""
        self.image, self.singles, self.config, self.where, self.before, self.hidden, self.near = image, singles, config, where, before, hidden, near
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.kinds, self.search = {k.name: k for k in config.kinds.values()}, config.camera.search
        self.known: Sequence[Thing] = before.things if before else ()
        self.edge = np.array(config.desk.outline, np.float32)
        self.doubts: list[str] = []
        """what this look can't be trusted for, in words"""
        self.read: list[tuple[int, np.ndarray]] = []
        """every marker that was read: its number and corners"""

    @cached_property
    def unlike(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return blanks.unlike_desk(self.image, self.search)

    def everything(self) -> tuple[list[Thing], tuple[str, ...], Solid | None]:
        """-> what is on the desk, the names of what an arm hides, and the turning holder."""
        quick, white = aside.submit(tags.markers, self.image, self.search, ("gray",)), aside.submit(blanks.white, self.image, self.search)
        logs = [t for kind in self.kinds.values() if like_a_log(kind) for t in self.logs(kind)]
        read = self._where_one_was([(n, c) for n, c in quick.result() if not _in(self.hidden, c).any()])
        shapes = self._unexplained(white.result(), read, logs)
        more = self._in_frames(shapes)
        if more:
            read += more
            shapes = self._unexplained(white.result(), read, logs)
        holder, self.read = self._holder(read), read
        blocks = self._standing(tags.placed(read, self.where, tuple(self.kinds.values()), self.known), logs, holder)
        plain = self._standing(self._plain(shapes, blocks), [*logs, *blocks], holder)
        things, behind = self._settled([t for t in (*blocks, *plain, *logs) if self._on_desk(t)])
        return things, behind, holder

    def others(self, things: Sequence[Thing], fixed: Sequence[Solid], out: bool) -> tuple[list[Thing], list[Solid]]:
        """-> the same things, and round what else lies there boxes to keep clear of. What touches such a thing, and has no marker to say what
        it is, may be a part of it, as a finger is of a hand; and a block that is inside of it stands on it, and nobody knows how high: nobody
        takes either. `out`: the arms aren't folded up."""
        left, up, right, down = self.search
        if np.median(self.gray[up:down:4, left:right:4]) < DIM:
            self.doubts.append("It is so dim over the desk that a hand which lies still can't be told from a shadow. Turn a lamp on.")
        covered, mine = np.zeros(self.gray.shape, np.uint8), {k.tag for k in self.kinds.values() if k.tag is not None}
        for _, c in (m for m in self.read if m[0] not in mine):
            cv2.fillConvexPoly(covered, ((c - c.mean(0)) * ALL_OF_IT + c.mean(0)).round().astype(np.int32), 1)
        explained = [t for t in things if t.sure > UNSURE or not self._in_the_shade(t)]
        boxes, skin = _other.others(self.unlike, self.where, self.kinds, self.search, things=explained, fixed=fixed, outline=self.edge, covered=covered,
                                    arms=self.near, before=self.before.fixed if self.before else (), out=out)
        marked = {t.name for t in things if self.kinds[t.kind].tag is not None and t.up == tags.marked_side(self.kinds[t.kind])}
        doubted = _other.touches([t for t in things if t.name not in marked and t.foot < HAND], self.kinds, boxes)
        doubted |= _other.touches(things, self.kinds, skin, _other.FINGERS)
        inside = _other.touches([t for t in things if t.name in marked and t.foot == 0], self.kinds, boxes, INSIDE)
        wheel = self.config.desk.wheel
        if inside and wheel and not any(s.name == _wheel.NAME for s in fixed):
            self.doubts.append(f"{', '.join(sorted(inside))} may sit in the turning holder, but its marker (number {wheel.get('tag')}) can't be read, so they are "
                               "left alone. Turn a lamp on, or take [desk.wheel] out of duo.toml.")
        doubted |= inside
        strange = self._as_large_as_a_log(boxes)
        if strange > 1:                           # one alone may be anything
            self.doubts.append(f"{strange} things here are as large as a log, but on this desk their colour isn't wood's. Bare logs are told from a desk of "
                               "light wood only: on any other they are gone round, and not used.")
        return [replace(t, sure=min(t.sure, UNSURE)) if t.name in doubted else t for t in things], boxes

    def fenced_for_nothing(self, fixed: Sequence[Solid], things: Sequence[Thing]) -> list[str]:
        """What to say about those of duo.toml's fixed things in whose place there is bare desk: somebody has taken them away or moved them."""
        light, red, yellow = self.unlike
        bare = (np.abs(red) < BARE[0]) & (np.abs(yellow) < BARE[0]) & (light > BARE[1]) & (light < BARE[2])
        (left, up, right, down), said = self.search, []
        for s in fixed:
            a, b = (g.ravel() for g in np.meshgrid(*(np.linspace(-d / 2, d / 2, 25) for d in (s.long, s.wide))))
            inside = np.hypot(a, b) < s.long / 2 if s.round else np.ones(len(a), bool)
            c, n = cos(s.yaw), sin(s.yaw)
            spots = np.column_stack([s.x + c * a - n * b, s.z + n * a + c * b])[inside]
            u, v = self.where.to_pixel(spots, s.foot).astype(int).T
            on_desk = np.array([cv2.pointPolygonTest(self.edge, (x, z), True) > EDGE for x, z in spots.tolist()])
            seen = (u >= left) & (u < right - 1) & (v >= up) & (v < down - 1) & on_desk
            u, v = u[seen], v[seen]
            if seen.mean() < SHOWS or self.near[v, u].mean() > HIDES or any(overlap(solid(self.kinds[t.kind], t), s) for t in things):
                continue
            if bare[(v - up) // 2, (u - left) // 2].mean() > NOTHING:
                said.append(f"{s.name} should stand at x {s.x:.0f}, z {s.z:.0f} (desk.fixed in {self.config.file.name}), and the picture shows bare desk there. If it was "
                            "moved, put in where it is now: until then nobody goes round it.")
        return said

    def _as_large_as_a_log(self, boxes: Sequence[Solid]) -> int:
        """How many of these, that are all there is of their thing, have the size that a log would have, flat or on its edge?"""
        sizes, names = [outline(k, up) for k in self.kinds.values() if like_a_log(k) for up in ("flat", "edge")], [b.name for b in boxes]
        alone = [sorted((b.wide, b.long)) for b in boxes if names.count(b.name) == 1]
        return sum(any(-5 < long - l < 20 and -3 < wide - w < 17 for l, w in sizes) for wide, long in alone)

    # ---- logs
    def logs(self, kind: Kind) -> list[Thing]:
        """Each where its edges are."""
        seen = wood.seen(self.image, self.where, kind, self.search, known=self.known, hidden=self.hidden, lamps=self.config.camera.lamps, none=self._are_none)
        if seen and not any(s.shadow for s in seen):
            why = "In this light no shadow can be measured" if self.config.camera.lamps else "Nobody has said where the lamps are (camera.lamps in duo.toml)"
            self.doubts.append(f"{why}, so how high the logs lie is less certain. Where it is a guess, it is told on the high side.")
        laid, old, out = self._laid(seen), {t.name: t for t in self.known}, []
        self._as_before(laid, old)
        for t, on, foot_sure, guess in ((s.thing, s.rests_on, s.foot_sure, s.between) for s in seen):
            one, was = laid[t.name], old.get(t.name)
            if self.shadows and was is not None and was.up == t.up and on and not any(name in old for name in on):
                one = lay(self.gray, self.where, [was], self.kinds, reach=2.5, behind=self.hidden)[0]
                t, foot_sure, guess = was, was.foot_sure, was.foot_guess      # nothing has come to lie under it
            sure = min(t.sure, UNSURE) if doubtful(t, one) or self._on_the_edge(one.thing)[1::2].any() else t.sure
            place = one.thing if one.sides else t
            if (was is None or was.sure <= UNSURE) and self._in_the_shade(place):
                sure = min(sure, UNSURE)
            if was is not None:
                if sure <= UNSURE < was.sure and was.up == t.up and hypot(was.x - t.x, was.z - t.z) < STAYED / 2:
                    place = replace(was, foot=t.foot)               # now an end of it is hidden, or it is in the shade: then it was seen better before
                sure = (sure + was.sure) / 2                        # one that is still there is as sure as all the looks at it together
                if abs(was.foot - t.foot) < 1 and hypot(was.x - t.x, was.z - t.z) < STAYED:
                    foot_sure, guess = was.foot_sure, was.foot_guess      # it was told how high that one lies: that it says the same is no news
            out.append(replace(place, sure=sure, foot_sure=foot_sure, foot_guess=guess))
        return out

    def _as_before(self, laid: dict[str, Laid], old: dict[str, Thing]) -> None:
        """Where edges are poor there can be two places that fit as well as each other, and a log would jump to and fro between them from
        look to look. Of two that are as good it is the one where it was. `laid` is changed."""
        moved = [name for name, one in laid.items() if name in old and old[name].up == one.thing.up and abs(old[name].foot - one.thing.foot) < 1
                 and (hypot(old[name].x - one.thing.x, old[name].z - one.thing.z) > 0.8 or abs(sin(old[name].yaw - one.thing.yaw)) > radians(0.8))]
        there = lay(self.gray, self.where, [old[name] for name in moved], self.kinds, reach=0.5, turn=radians(1), behind=self.hidden)
        for name, was in zip(moved, there, strict=True):
            if was.sides >= min(3, laid[name].sides) and was.rim >= laid[name].rim - 0.1:
                laid[name] = was

    def _in_the_shade(self, t: Thing) -> bool:
        u, v = ((self._spots(t) - self.search[:2]) / 2 - 0.25).astype(np.float32).T
        return float(np.median(cv2.remap(self.unlike[0], u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))) < IN_THE_SHADE

    def _are_none(self, logs: Sequence[Thing]) -> list[bool]:
        """Which of these aren't logs: two edges that happen to lie as far apart as a log's, of a shadow, or of the desk itself. But one that
        was there before is one, and so is what something else has been lying on."""
        maybe = [n for n, t in enumerate(logs) if t.sure < THERE]
        out = [False] * len(logs)
        for n, laid in zip(maybe, lay(self.gray, self.where, [logs[n] for n in maybe], self.kinds, behind=self.hidden), strict=True):
            t, edge = logs[n], self._on_the_edge(laid.thing)
            out[n] = (t.sure < PHANTOM and laid.sides <= 2 or bool(edge.any()) and (laid.seen & ~edge & (laid.levels > MERE_LINE)).sum() <= 1) and not any(
                like_a_log(self.kinds[k.kind]) and hypot(k.x - t.x, k.z - t.z) < 100 and (k.foot > 6 and self._under(replace(t, foot=0.0), [k]) > 0.05 or
                hypot(k.x - t.x, k.z - t.z) < STAYED / 2) for k in self.known)
        return out

    def _laid(self, seen: Sequence[wood.Seen]) -> dict[str, Laid]:
        """Every log on its edges. One that carries others is laid after them: what they hide of it says nothing about it."""
        free, out, over = [s.thing for s in seen if not s.carries], {}, self.hidden
        for foot in (None, *sorted({s.thing.foot for s in seen if s.carries}, reverse=True)):
            these = free if foot is None else [s.thing for s in seen if s.carries and s.thing.foot == foot]
            if foot is not None:
                over = self.hidden | blanks.shapes_of([s.thing for s in seen if s.thing.foot > foot + 6], self.where, self.kinds, self.hidden.shape, 0.5)
            out |= zip((t.name for t in these), lay(self.gray, self.where, these, self.kinds, behind=over), strict=True)
        return out

    def _on_the_edge(self, log: Thing) -> np.ndarray:
        """(4,) which of its sides lie, in the picture, on the desk's own edge: beside a marker's paper, or with a shadow, the edge makes strips
        like logs."""
        a, b = self.edge, np.roll(self.edge, -1, 0)
        way = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
        out, half = log.yaw + np.arange(4) * np.pi / 2, np.array(outline(self.kinds[log.kind], log.up) * 2) / 2
        normal = np.column_stack([np.cos(out), np.sin(out)])
        at = self.where.to_desk(self.where.to_pixel((log.x, log.z) + normal * half[:, None], log.foot + height(self.kinds[log.kind], log.up)))
        off = np.abs(way[:, 0] * (at[:, 1:] - a[:, 1]) - way[:, 1] * (at[:, :1] - a[:, 0]))
        return ((off < ON_EDGE) & (np.abs(normal @ way.T) < 0.15)).any(1)

    # ---- markers and white blocks
    def _where_one_was(self, read: list[tuple[int, np.ndarray]]) -> list[tuple[int, np.ndarray]]:
        """A marker that was there and wasn't read: once more with more care, only round its place, until one picture shows it."""
        for t in self.known:
            kind = self.kinds[t.kind]
            if kind.tag is None or t.up != tags.marked_side(kind):
                continue
            u, v = self.where.to_pixel(np.array([t.x, t.z]), t.foot + height(kind, t.up)).astype(int).tolist()
            if not any(n == kind.tag and hypot(*(c.mean(0) - (u, v))) < ROUND_IT for n, c in read):
                read += self._read_closely((u - ROUND_IT, v - ROUND_IT, u + ROUND_IT, v + ROUND_IT), {kind.tag})[:1]
        return read

    def _in_frames(self, shapes: Sequence[blanks.Shape]) -> list[tuple[int, np.ndarray]]:
        """A white frame that nobody has explained, no larger than a block, may have a marker in it that the quick reading missed."""
        numbers, largest = {k.tag for k in self.kinds.values() if k.tag is not None}, max((k.size[0] for k in self.kinds.values()), default=0.0)
        reach = 1.3 * largest * self.where.scale()
        return [m for s in shapes if min(s.mask.shape) > 10 and 2 * max(s.mask.shape) < reach and s.is_a_frame for m in self._read_closely(s.box(8), numbers)]

    def _read_closely(self, around: tuple[int, int, int, int], numbers: set[int | None]) -> list[tuple[int, np.ndarray]]:
        for image in (self.image, *(self.singles if len(self.singles) > 1 else ())):
            found = [(n, c) for n, c in tags.markers(image, around) if n in numbers and not _in(self.hidden, c).any()]
            if found:
                return found
        return []

    def _unexplained(self, white: np.ndarray, read: Sequence[tuple[int, np.ndarray]], logs: Sequence[Thing]) -> list[blanks.Shape]:
        """Everything white that isn't a block whose marker was read, a marker's own paper, the sunny end of a log, or off the desk."""
        size, mine = self.gray.shape, {k.tag for k in self.kinds.values() if k.tag is not None}
        covered = np.ones(size, np.uint8)
        cv2.fillPoly(covered, [self.where.to_pixel(self.edge).round().astype(np.int32)], 0)
        for _, c in (m for m in read if m[0] not in mine):
            cv2.fillConvexPoly(covered, ((c - c.mean(0)) * PAPER + c.mean(0)).round().astype(np.int32), 1)
        known = [*tags.placed(read, self.where, tuple(self.kinds.values()), self.known), *logs]
        return blanks.shapes(white, self.where, self.search, (covered > 0) | self.hidden | blanks.shapes_of(known, self.where, self.kinds, size, 2.5))

    def _plain(self, shapes: Sequence[blanks.Shape], blocks: Sequence[Thing]) -> list[Thing]:
        """Blocks with a blank side up, among those of which fewer have been found than there are."""
        before = [t for j, t in enumerate(self.known) if j not in partners(blocks, self.known, STAYED).values() and not like_a_log(self.kinds[t.kind])]
        away = [t for t in before if _in(self.near, self._spots(t)).mean() > HIDES or self._under(t, blocks) > COVERED]
        left = {name: (99 if kind.count is None else kind.count) - sum(t.kind == name for t in (*blocks, *away))
                for name, kind in self.kinds.items() if not like_a_log(kind)}
        return blanks.settle(self.gray, self.where, self.kinds, shapes, {name: max(n, 0) for name, n in left.items()},
                             [t for t in before if t not in away], self.hidden)

    def _holder(self, read: Sequence[tuple[int, np.ndarray]]) -> Solid | None:
        """The turning holder, if there is one on this desk: by its marker, else where it was."""
        if not self.config.desk.wheel:
            return None
        seen = _wheel.wheel(read, self.where, tuple(self.kinds.values()), self.config.desk.wheel)
        return seen or next((s for s in (self.before.fixed if self.before else ()) if s.name == _wheel.NAME), None)

    def _standing(self, blocks: Sequence[Thing], others: Sequence[Thing], holder: Solid | None) -> list[Thing]:
        """Blocks, set on what they stand on: the holder, a log, a block that was there. Their tops show, so where two outlines overlap
        it is they that lie on top."""
        stayed, seen = partners(blocks, self.known, STAYED), {t.name for t in others}
        others = [*others, *(t for j, t in enumerate(self.known) if j not in stayed.values() and t.name not in seen)]
        out = []
        for i, t in enumerate(blocks):
            if i in stayed:
                t = replace(t, name=self.known[stayed[i]].name)
            if holder and _wheel.sits_in(holder, t.x, t.z):
                t = self._lifted(t, float(self.config.desk.wheel["high"]))
            elif t.foot == 0:
                for _ in range(2):                  # what stands higher lies nearer to the spot under the lens than it looks
                    under = [solid(self.kinds[o.kind], o) for o in others if o.kind != t.kind]
                    t = self._lifted(t, max([s.foot + s.high for s in under if overlap(solid(self.kinds[t.kind], t), s, INTO)], default=0.0))
            out.append(t)
        return out

    def _lifted(self, t: Thing, foot: float) -> Thing:
        """What is seen there, if it stands this high."""
        high = height(self.kinds[t.kind], t.up)
        x, z = self.where.to_desk(self.where.to_pixel(np.array([t.x, t.z]), t.foot + high), foot + high)
        return replace(t, x=float(x), z=float(z), foot=foot)

    # ---- who is who, and who is missing
    def _settled(self, found: Sequence[Thing]) -> tuple[list[Thing], tuple[str, ...]]:
        """-> everything on the desk, each with its name, and the names of what an arm hides."""
        old, seen = {t.name for t in self.known}, {t.name for t in found}
        lost, kept, behind, gone = [t for t in self.known if t.name not in seen], [], [], []
        found = self._without_false_ones(found, old)
        over = self.hidden | blanks.shapes_of(found, self.where, self.kinds, self.hidden.shape, -1.0) if lost else self.hidden
        for t, laid in zip(lost, lay(self.gray, self.where, lost, self.kinds, reach=2.5, turn=radians(4), behind=over), strict=True):
            spots = self._spots(t)
            covered = self._under(t, found, spots)
            if is_there(laid):                      # where a marker lies is known better than edges can tell
                marked = self.kinds[t.kind].tag is not None and t.up == tags.marked_side(self.kinds[t.kind])
                kept.append(replace(t if marked else laid.thing, sure=min(t.sure, THERE)))
            elif _in(self.near, spots).mean() > HIDES:
                kept.append(t)
                behind.append(t.name)
            elif covered > COVERED or covered > PARTLY and laid.rim > 0.6 or laid.sides >= 3:
                kept.append(replace(t, sure=min(t.sure, UNSURE)))
            else:
                gone.append(t)
        # One that is gone and one that is new of the same kind: somebody has moved it.
        new = named([t for t in found if t.name not in old], gone, old)
        if self.shadows:
            new = [replace(t, sure=min(t.sure, UNSURE)) if t.name not in old and like_a_log(self.kinds[t.kind]) else t for t in new]
        return [*(t for t in found if t.name in old), *new, *kept], tuple(behind)

    def _without_false_ones(self, found: Sequence[Thing], old: set[str]) -> list[Thing]:
        """A new log is said to lie on one that was there before, but the rim of that one runs on through it, unbroken: then it is none.
        The edge of an arm's shadow beside a log looks like another log."""
        new = [t for t in found if t.name not in old and like_a_log(self.kinds[t.kind])]
        under = {t.name: [k for k in self.known if hypot(k.x - t.x, k.z - t.z) < 100 and self._under(k, [t]) > 0.05] for t in new}
        none = {t.name for t in new if any(self._shows_through(k, t) for k in under[t.name])}
        if not none:
            return list(found)
        doubted = {k.name: k for name in none for k in under[name]}      # they had been taken for buried
        out = []
        for t in (t for t in found if t.name not in none):
            if t.name in doubted and t.sure <= UNSURE:
                laid = lay(self.gray, self.where, [doubted[t.name]], self.kinds, reach=2.5, turn=radians(4), behind=self.hidden)[0]
                t = replace(laid.thing, sure=min(doubted[t.name].sure, THERE)) if is_there(laid) else t
            out.append(t)
        return out

    def _shows_through(self, known: Thing, new: Thing) -> bool:
        only = self.hidden | ~blanks.shapes_of([new], self.where, self.kinds, self.hidden.shape, -2.0)
        laid = lay(self.gray, self.where, [known], self.kinds, reach=1.0, turn=radians(2), behind=only)[0]
        return bool(laid.open.sum() >= 0.4 and (laid.shows * laid.open).sum() > 0.6 * laid.open.sum())

    def _on_desk(self, t: Thing) -> bool:
        return cv2.pointPolygonTest(self.edge, (t.x, t.z), True) > EDGE

    def _spots(self, t: Thing) -> np.ndarray:
        return spots_on(t, self.kinds[t.kind], self.where)

    def _under(self, t: Thing, found: Sequence[Thing], spots: np.ndarray | None = None) -> float:
        """How much of a thing is under others that lie higher, as the camera sees it, 0..1."""
        spots = self._spots(t) if spots is None else spots
        top, under = t.foot + height(self.kinds[t.kind], t.up), np.zeros(len(spots), bool)
        for o in found:
            kind = self.kinds[o.kind]
            if o.foot > top - 6 and hypot(o.x - t.x, o.z - t.z) < 120:
                rim = self.where.to_pixel(corners(kind, o), o.foot + height(kind, o.up)).astype(np.float32)
                under |= np.array([cv2.pointPolygonTest(rim, spot, False) >= 0 for spot in spots.tolist()])
        return float(under.mean())


def spots_on(t: Thing, kind: Kind, where: CameraMap, long: int = 7, wide: int = 5, pad: float = -1.0) -> np.ndarray:
    """(long * wide, 2) pixels spread evenly over the top of a thing."""
    a, b, c, _ = corners(kind, t, pad)
    along, across = (g.reshape(-1, 1) for g in np.meshgrid(np.linspace(0, 1, long), np.linspace(0, 1, wide)))
    return where.to_pixel(b + across * (a - b) + along * (c - b), t.foot + height(kind, t.up))


def is_there(laid: Laid) -> bool:
    """Is it certain that this block lies there, by its edges alone? Three of its sides at least, three quarters of all that can be
    seen of its rim, and the right size: 3 in 1000 places of logs that had been taken away looked like that, and 8 in 10 of those that
    hadn't. Of one that is half behind something two sides have to do, if they are clear."""
    few = laid.open.sum() < 3
    return laid.sides >= (2 if few else 3) and laid.rim >= (0.85 if few else 0.75) and float(np.abs(laid.larger).max()) < 1.6


def doubtful(log: Thing, laid: Laid) -> bool:
    """A log that was found but hardly has edges where they should be, or only lines and no steps in brightness: the arms of a pair of
    glasses and their shadow look like that."""
    return (log.sure < 0.7 and laid.rim < 0.65 or log.sure < 0.9 and laid.sides <= 2 and laid.open.sum() > 3.5
            or log.sure < 0.9 and laid.rim < 0.85 and float(np.sort(laid.levels)[-2]) < 15)


def like_a_log(kind: Kind) -> bool:
    """Is it one the eyes for wood know: bare, and shaped like a log?"""
    unit = outline(kind, "flat")[0] / LONG
    return kind.tag is None and not kind.round and max(abs(kind.size[1] / unit - WIDE), abs(kind.size[2] / unit - THICK)) <= 1.5


def _in(mask: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """(n,) is the mask set at these pixels (n, 2)?"""
    return mask[np.clip(pixels[:, 1].astype(int), 0, mask.shape[0] - 1), np.clip(pixels[:, 0].astype(int), 0, mask.shape[1] - 1)]
