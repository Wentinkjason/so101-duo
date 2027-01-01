"""What is on the desk: plain data, no camera and no arm in here. What the eyes produce and everybody else works from.

A block is a box of three lengths, long >= wide >= thick (or a disc), and lies in one of three ways:

    up = "flat"   on its largest side, as high as it is thick
    up = "edge"   on its long narrow side, as high as it is wide
    up = "end"    upright, as high as it is long

`foot` is the height of its underside: 0 on the desk, more when it stands on something. `yaw` is the direction of the longest
side you see from above.
"""
from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from duo.errors import NotSeen

LEANS = 0.06
"""rad: from here on a thing counts as leaning over and no longer as standing a little crooked"""
RESTS = 6.0
"""mm: an underside this near to a top rests on it. Less than half of the thinnest block"""

NAMELESS = "something"
"""what the eyes call a thing among the fixed ones that they have no name for, with a number behind it. It may be gone at the next look"""
GUESS = 0.9
"""a height less sure than this is a guess: of those above it nine in ten were right, of those below it half or fewer"""


@dataclass(frozen=True)
class Kind:
    """What a block is like. Comes from duo.toml."""

    name: str
    size: tuple[float, float, float]
    """long, wide, thick, mm. A disc: diameter, diameter, height"""
    round: bool = False
    tag: int | None = None
    """number of the printed marker on its top, if it has one"""
    tag_turn: float = 0.0
    """how far that marker is turned on the block, rad"""
    count: int | None = None
    """how many of them there are; None = nobody has counted (logs)"""
    grams: float = 20.0
    squeeze: float = 1.0
    """how hard to hold it, 0..1: a thin slick one shoots out of the jaws at 1"""
    parts: int = 1
    """more than 1: so many blocks side by side, taken as one (grip.Several)"""


@dataclass(frozen=True)
class Thing:
    """One thing on the desk, as the eyes have it."""

    kind: str
    name: str
    """its own name for as long as it is watched: "cube 1", "log 7" """
    x: float
    z: float
    """its middle, mm, desk frame"""
    yaw: float
    foot: float = 0.0
    up: str = "flat"
    sure: float = 1.0
    """0..1. Below 0.5: go round it, don't grab it"""
    tilt: float = 0.0
    """how far it leans over, rad; 0 = it stands or lies level"""
    tilt_to: float = 0.0
    """which way its top leans, a yaw"""
    foot_sure: float = 1.0
    """0..1: how sure `foot` is. Below `GUESS` the eyes have guessed it"""
    foot_guess: tuple[float, float] | None = None
    """mm: where it lies most likely, and where at the least. `foot` itself is told on the high side, so that no hand runs into it. None = no picture
    was asked"""

    @property
    def height_in_words(self) -> str:
        """What to add when its height is said, if it may well lie lower; "" = nothing."""
        if self.foot_guess is None or self.foot - self.foot_guess[0] < RESTS:
            return ""
        return "most likely {:.0f} mm up, {:.0f} at the least".format(*self.foot_guess)


@dataclass(frozen=True)
class Place:
    """Where a thing should be. A drawing is a list of these."""

    x: float
    z: float
    yaw: float
    foot: float = 0.0
    up: str = "flat"
    kind: str = "log"
    name: str = ""
    on: tuple[str, ...] = ()
    """names of the places whose things this one stands on; () = the desk"""


@dataclass(frozen=True)
class Solid:
    """A box or an upright cylinder to keep clear of."""

    name: str
    x: float
    z: float
    yaw: float
    long: float
    """along its yaw; a cylinder: its diameter"""
    wide: float
    foot: float
    high: float
    """how tall it is, counted from its foot: its top is at foot + high"""
    round: bool = False
    holds: bool = False
    """is it a holder, in which a hand may reach down to what stands there? Into anything else no hand goes, whatever lies in it"""


@dataclass(frozen=True)
class Change:
    """One difference between two desks."""

    name: str
    what: str
    """"moved", "turned", "gone", "new", "fell over" """
    mm: float = 0.0
    deg: float = 0.0


@dataclass(frozen=True)
class Desk:
    """Everything on the desk at one moment. Never changed: each of these gives back a new one."""

    things: tuple[Thing, ...] = ()
    fixed: tuple[Solid, ...] = ()
    t: float = 0.0
    """when it was seen, seconds"""
    kinds: tuple[Kind, ...] = ()
    """what its things are like. `on_top_of` and `leaning_on` can't do without: a Thing doesn't say how big it is"""

    def find(self, name: str) -> Thing:
        """Raises NotSeen."""
        for t in self.things:
            if t.name == name:
                return t
        raise NotSeen(f"there is no {name!r} on the desk; there is {', '.join(t.name for t in self.things) or 'nothing'}")

    def without(self, *names: str) -> Desk:
        return replace(self, things=tuple(t for t in self.things if t.name not in names))

    def moved(self, name: str, place: Place) -> Desk:
        """The same desk with this thing there."""
        there = put(self.find(name), place)
        return replace(self, things=tuple(there if t.name == name else t for t in self.things))

    def on_top_of(self, name: str) -> tuple[Thing, ...]:
        """What stands on it, also with one end only."""
        below = self.find(name)
        return tuple(t for t in self.things if t.name != name and stands_on(t, self._solid(t), below, self._solid(below)))

    def leaning_on(self, name: str) -> tuple[Thing, ...]:
        """What would fall if it went away sideways: things tilted toward it, close enough to touch."""
        prop = self._solid(self.find(name))
        return tuple(t for t in self.things if t.name != name and leans_on(t, self._solid(t), prop))

    def solids(self, kinds: Sequence[Kind] = (), *, skip: Sequence[str] = ()) -> list[Solid]:
        """Everything as shapes to keep clear of, the fixed ones included. A block with one end up comes as several, all with its name."""
        by_name = {k.name: k for k in (kinds or self.kinds)}
        return [s for t in self.things if t.name not in skip for s in slices(by_name[t.kind], t)] + list(self.fixed)

    def changes(self, later: Desk, *, mm: float = 4.0, deg: float = 5.0) -> list[Change]:
        """What is different in `later`, beyond what the eyes can be wrong by."""
        kinds = {k.name: k for k in self.kinds}
        before, after, out = {t.name: t for t in self.things}, {t.name: t for t in later.things}, []
        for name, a in before.items():
            b = after.get(name)
            if b is None:
                out.append(Change(name, "gone"))
                continue
            kind = kinds.get(a.kind)
            far = math.hypot(b.x - a.x, b.z - a.z, b.foot - a.foot)
            turn = math.degrees(turned(a, b, kind))
            if not same_way_up(a, b, kind) or abs(b.tilt - a.tilt) > math.radians(3 * deg):
                out.append(Change(name, "fell over", far, turn))
            elif far > mm:
                out.append(Change(name, "moved", far, turn))
            elif turn > deg:
                out.append(Change(name, "turned", far, turn))
        return out + [Change(name, "new") for name in after if name not in before]

    def save(self, path: str | Path) -> None:
        """As text a person can read: mm and degrees."""
        def degrees(d: dict) -> dict:
            return {k: round(math.degrees(v) if k in ANGLES else v, 3) if isinstance(v, float) else v for k, v in d.items()}

        whole = {"t": self.t, "things": [degrees(asdict(t)) for t in self.things],
                 "fixed": [degrees(asdict(s)) for s in self.fixed], "kinds": [degrees(asdict(k)) for k in self.kinds]}
        Path(path).write_text(json.dumps(whole, indent=1), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> Desk:
        def radians(d: dict) -> dict:
            return {k: math.radians(v) if k in ANGLES else tuple(v) if isinstance(v, list) else v for k, v in d.items()}

        whole = json.loads(Path(path).read_text(encoding="utf-8"))
        return Desk(tuple(Thing(**radians(d)) for d in whole["things"]), tuple(Solid(**radians(d)) for d in whole.get("fixed", ())),
                    whole.get("t", 0.0), tuple(Kind(**radians(d)) for d in whole.get("kinds", ())))

    def _solid(self, thing: Thing) -> Solid:
        for k in self.kinds:
            if k.name == thing.kind:
                return solid(k, thing)
        raise ValueError(f"this desk doesn't know how big a {thing.kind!r} is: make it with Desk(..., kinds=tuple(config.kinds.values()))")


ANGLES = ("yaw", "tilt", "tilt_to", "tag_turn")
"""what is in degrees in a saved desk"""


def height(kind: Kind, up: str) -> float:
    """How high it stands when it lies this way, mm."""
    return {"flat": kind.size[2], "edge": kind.size[1], "end": kind.size[0]}[up]


def outline(kind: Kind, up: str) -> tuple[float, float]:
    """(along its yaw, across it), mm, seen from above."""
    long, wide, thick = kind.size
    return {"flat": (long, wide), "edge": (long, thick), "end": (wide, thick)}[up]


def corners(kind: Kind, thing: Thing | Place, pad: float = 0.0) -> np.ndarray:
    """(4, 2) its outline's corners on the desk (x, z), `pad` mm wider all round."""
    long, wide = outline(kind, thing.up)
    u, v, c, s = long / 2 + pad, wide / 2 + pad, math.cos(thing.yaw), math.sin(thing.yaw)
    return np.array([(thing.x + c * a - s * b, thing.z + s * a + c * b) for a, b in ((u, v), (u, -v), (-u, -v), (-u, v))])


def near(thing: Thing, place: Place, *, mm: float = 5.0, deg: float = 6.0, kind: Kind | None = None) -> bool:
    """Is it where it should be, the right way up? A box turned end for end counts as the same. With its `kind` also a square one
    that is turned a quarter, and a round one however it is turned."""
    return (thing.kind == place.kind and math.hypot(thing.x - place.x, thing.z - place.z) <= mm and abs(thing.foot - place.foot) <= mm
            and same_way_up(thing, place, kind) and thing.tilt <= LEANS and turned(thing, place, kind) <= math.radians(deg))


def put(thing: Thing, place: Place) -> Thing:
    """This thing, standing there."""
    return replace(thing, x=place.x, z=place.z, yaw=place.yaw, foot=place.foot, up=place.up, tilt=0.0, tilt_to=0.0, foot_guess=None)


def turned(a: Thing | Place, b: Thing | Place, kind: Kind | None = None) -> float:
    """By how much one is turned against the other, rad, as far as anybody could see: a box is the same turned end for end, a
    square one also turned a quarter, a round one always."""
    whole = math.pi
    if kind is not None:
        long, wide = outline(kind, a.up)
        if kind.round and a.up == "flat":
            return 0.0
        whole = math.pi / 2 if long == wide else math.pi
    d = (a.yaw - b.yaw) % whole
    return min(d, whole - d)


def same_way_up(a: Thing | Place, b: Thing | Place, kind: Kind | None = None) -> bool:
    """Do they lie on the same side? A cube always does: for it the three words mean the same."""
    return a.up == b.up or kind is not None and height(kind, a.up) == height(kind, b.up) and outline(kind, a.up) == outline(kind, b.up)


def solid(kind: Kind, thing: Thing | Place) -> Solid:
    """It as a shape to keep clear of. For one that leans over: a box just large enough to hold it as it leans."""
    long, wide = outline(kind, thing.up)
    high, tilt = height(kind, thing.up), getattr(thing, "tilt", 0.0)
    if tilt:
        along, across = abs(math.cos(thing.tilt_to - thing.yaw)), abs(math.sin(thing.tilt_to - thing.yaw))
        less, more = 1 - math.cos(tilt), math.sin(tilt)
        long, wide, high = (long * (1 - along**2 * less) + along * high * more, wide * (1 - across**2 * less) + across * high * more,
                            high * (1 - less) + (along * long + across * wide) * more)
    return Solid(thing.name, thing.x, thing.z, thing.yaw, long, wide, thing.foot, high, kind.round and thing.up == "flat")


def slices(kind: Kind, thing: Thing | Place, n: int = 4) -> list[Solid]:
    """The same as `solid`; but one that lies with one end up is cut into `n` along its length, each as high as it is there. As one box it
    would seem to be a wall."""
    whole, tilt = solid(kind, thing), getattr(thing, "tilt", 0.0)
    falls = math.tan(tilt) * math.cos(thing.tilt_to - thing.yaw) if tilt else 0.0        # mm down for every mm along its yaw
    if abs(falls) < 0.05:
        return [whole]
    long, middle, top = whole.long / n, whole.foot + whole.high / 2, whole.foot + whole.high
    thick = (whole.high - abs(math.sin(tilt) * math.cos(thing.tilt_to - thing.yaw)) * outline(kind, thing.up)[0]) / math.cos(tilt) ** 2
    parts = []
    for u in ((k - (n - 1) / 2) * long for k in range(n)):
        low, high = middle - falls * u - (thick + abs(falls) * long) / 2, middle - falls * u + (thick + abs(falls) * long) / 2
        low, high = max(low, whole.foot), min(high, top)
        parts.append(replace(whole, x=whole.x + u * math.cos(thing.yaw), z=whole.z + u * math.sin(thing.yaw), long=long, foot=low, high=high - low))
    return parts


def apart(a: Solid, b: Solid) -> float:
    """Seen from above, how much room is there between their outlines, mm? Below 0: so far they overlap. Corner to corner it may
    say less than there is, never more. How high they stand isn't looked at."""
    dx, dz = b.x - a.x, b.z - a.z
    if a.round and b.round:
        return math.hypot(dx, dz) - (a.long + b.long) / 2
    if a.round or b.round:
        box, disc = (b, a) if a.round else (a, b)
        c, s, x, z = math.cos(box.yaw), math.sin(box.yaw), disc.x - box.x, disc.z - box.z
        out, off = abs(c * x + s * z) - box.long / 2, abs(c * z - s * x) - box.wide / 2
        return math.hypot(max(out, 0.0), max(off, 0.0)) + min(max(out, off), 0.0) - disc.long / 2
    ca, sa, cb, sb = math.cos(a.yaw), math.sin(a.yaw), math.cos(b.yaw), math.sin(b.yaw)
    c, s = abs(ca * cb + sa * sb), abs(ca * sb - sa * cb)        # how the two are turned against each other
    return max(abs(ca * dx + sa * dz) - (a.long + c * b.long + s * b.wide) / 2,
               abs(ca * dz - sa * dx) - (a.wide + s * b.long + c * b.wide) / 2,
               abs(cb * dx + sb * dz) - (b.long + c * a.long + s * a.wide) / 2,
               abs(cb * dz - sb * dx) - (b.wide + s * a.long + c * a.wide) / 2)


def overlap(a: Solid, b: Solid, pad: float = 0.0) -> bool:
    """Seen from above, do their outlines come nearer than `pad` mm to each other? Below 0: do they overlap by more than that?"""
    return apart(a, b) < pad


def stands_on(thing: Thing, shape: Solid, below: Thing, below_shape: Solid) -> bool:
    """Does `below` carry this thing, be it at one end or along one edge only? shape, below_shape = what `solid` says about the two."""
    if max(thing.tilt, below.tilt) <= LEANS:
        return abs(shape.foot - below_shape.foot - below_shape.high) < RESTS and overlap(shape, below_shape, 1.0)
    if not overlap(shape, below_shape, -2.5):
        return False
    common = _common(_rim(shape), _rim(below_shape))                               # crooked: who is the upper one, there where they cross?
    x, z = (sum(p[i] for p in common) / len(common) for i in (0, 1))
    return _middle_at(thing, shape, x, z) > _middle_at(below, below_shape, x, z)


def _middle_at(thing: Thing, shape: Solid, x: float, z: float) -> float:
    """How high the middle of a crooked thing is over this spot, mm."""
    away = (x - shape.x) * math.cos(thing.tilt_to) + (z - shape.z) * math.sin(thing.tilt_to)
    return shape.foot + shape.high / 2 - math.tan(thing.tilt) * away


def leans_on(thing: Thing, shape: Solid, prop: Solid, touch: float = 4.0) -> bool:
    """Is this thing, whose shape is `shape`, tipping over and held up by `prop`? It is when `prop` stands on the side its top
    leans to, no more than `touch` mm away."""
    if thing.tilt <= LEANS:
        return False
    beside = (prop.x - shape.x) * math.cos(thing.tilt_to) + (prop.z - shape.z) * math.sin(thing.tilt_to) > 0
    same_level = prop.foot < shape.foot + shape.high and prop.foot + prop.high > shape.foot
    return beside and same_level and overlap(shape, prop, touch)


def level_at(kind: Kind, thing: Thing, along: float, pad: float = 8.0) -> Thing:
    """A sloping block the way a hand has to see it that takes it `along` mm off its middle: level, and as high as its underside is there
    (at the lowest within `pad` mm, which is how wide a finger is). It turns in the jaws and comes down flat."""
    if not thing.tilt:
        return thing
    falls = math.tan(thing.tilt) * math.cos(thing.tilt_to - thing.yaw)
    middle = solid(kind, thing).high / 2 - height(kind, thing.up) / 2 / math.cos(thing.tilt)
    return replace(thing, foot=thing.foot + max(0.0, middle - falls * along - abs(falls) * pad), tilt=0.0, tilt_to=0.0)


def rests(shape: Solid, below: Sequence[Solid], spare: float = 3.0) -> bool:
    """Would it stay there, standing on these? It does when its middle is over the ground it stands on, or between two such grounds, and
    `spare` mm in from the edge."""
    ground = [p for b in below for p in _common(_rim(shape), _rim(b))]
    hull = _hull(ground)
    if len(hull) < 3:
        return False
    return all((bx - ax) * (shape.z - az) - (bz - az) * (shape.x - ax) >= spare * math.hypot(bx - ax, bz - az)
               for (ax, az), (bx, bz) in zip(hull, hull[1:] + hull[:1]))


def _rim(s: Solid) -> list[tuple[float, float]]:
    """Its outline's corners (x, z), one after the other, always the same way round."""
    c, n = math.cos(s.yaw), math.sin(s.yaw)
    if s.round:
        return [(s.x + s.long / 2 * math.cos(a), s.z + s.long / 2 * math.sin(a)) for a in (k * math.pi / 8 for k in range(16))]
    u, v = s.long / 2, s.wide / 2
    return [(s.x + c * a - n * b, s.z + n * a + c * b) for a, b in ((u, v), (-u, v), (-u, -v), (u, -v))]


def _common(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The corners of what two outlines have in common: `a`, cut off along every side of `b`."""
    for (px, pz), (qx, qz) in zip(b, b[1:] + b[:1]):
        inside = [(qx - px) * (z - pz) - (qz - pz) * (x - px) for x, z in a]
        cut = []
        for (x, z), d, (x2, z2), d2 in zip(a, inside, a[1:] + a[:1], inside[1:] + inside[:1]):
            if d >= 0:
                cut.append((x, z))
            if d * d2 < 0:
                t = d / (d - d2)
                cut.append((x + t * (x2 - x), z + t * (z2 - z)))
        a = cut
        if not a:
            return []
    return a


def _hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The corners of the smallest outline without dents round all of these, one after the other, the same way round as `_rim`."""
    points = sorted(set(points))

    def half(row: list[tuple[float, float]]) -> list[tuple[float, float]]:
        line: list[tuple[float, float]] = []
        for x, z in row:
            while len(line) > 1 and ((line[-1][0] - line[-2][0]) * (z - line[-2][1]) - (line[-1][1] - line[-2][1]) * (x - line[-2][0])) <= 0:
                line.pop()
            line.append((x, z))
        return line[:-1]

    return half(points) + half(points[::-1]) if len(points) > 2 else points
