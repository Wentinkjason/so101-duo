"""Where in the air a block changes hands, and how each hand holds it there.

The giver holds the block near one end, the taker closes on it near the other. What has to be found is one pose for each arm so
that the block is in both claws, neither claw touches the other, both can get there, and both can get away again. That used to be
a place somebody had found once and typed in; here it is looked for every time, for this block, this grip and this destination.

It also turns a block onto another side: the taker may take it a quarter turn round its length. That is the only proven way to
get a log from flat to edge.

How it is looked for. How the giver holds the block follows from how it lies now; how the taker holds it, from how it is to lie in
the end. So for each pair of holds the two claws stand in one fixed way to each other, wherever in the air the block is. And an arm
with five joints can only point its claw within its own upright plane. For a place in the air and a lean of the giver's claw that
leaves just two ways to have the block in both claws (`_both_claws`). All that is arithmetic, twenty thousand poses in a tenth of
a second. Only the best few are looked at closely.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import permutations, product
from math import atan2, pi, sin
from pathlib import Path

import numpy as np

from duo.config import ArmConfig, Config
from duo.errors import NoWay, OutOfReach
from duo.grip import CROOKED, Grip, Held, Hold, aimed, beside, grip, looks_the_same, roll_inside
from duo.kinematics import ALONG, AXLE, SIDE, TOOL, Base, fk, heading, ik, inside
from duo.plan.room import CLEAR, Arms, Room, desk_for, from_the_edge
from duo.plan.routes import SPARE, TOP, Also, Way, home, line, reached, route
from duo.world import Desk, Kind, Place, Thing, corners, outline, put

GIVES, TAKES = 21.5, 14.0
"""mm from the block's end to the middle of the giver's fingers, and from the other end to the middle of the taker's"""
LEAST_LONG = 56.0
"""mm a block has to be long so that two claws fit on it. plan.moves, and with it every plan, goes by this number, too"""
FROM_THE_TOP = 24.0
"""mm from the top of a block that stands on end down to the fingertips"""
LEANS = (0.0,), (0.0, 0.1, 0.2, 0.35, -0.1, -0.2, -0.35)
"""rad: of a claw that takes the block off something, or sets it down. First straight down at both ends: that is the surest, and it always
does when the block is to be turned onto another side. To end up on the side it lay on, it has to be held by both claws from the same
side, and two palms don't fit next to each other: then one of them has to lean away along the block"""
ROOMS = (7.0, 5.0, 3.5, 2.0)
"""mm of air beside the block on the way down to it: tried in turn"""
LET_GO = 3.5, 10.0
"""mm: when the block stands, the taker's finger backs away from it so far, and its jaws are so much wider than it"""
FINGER, THUMB = 6.0, 12.0
"""mm of air between the block and the taker's finger when it comes in, and its thumb: two arms in the air are never quite where they
are meant to be"""
PALM, HAND = 75.0, 46.0
"""mm up the claw from its tool point, where the hand is widest, and how wide it is there"""
ASIDE, WIDER = 3.5, 12.0
"""mm: when the giver draws back, its finger moves off the block so far, and its jaws are so much wider than it"""
COMES, LEAVES = (48.0, 75.0, 100.0), (22.0, 45.0, 70.0)
"""mm in a straight line: so far the taker comes onto the block, and the giver draws back off it. The shortest with which the rest of the
way keeps clear of the other hand"""
KEEPS_OFF = 12.0
"""mm between an arm on its way and the other one while that stands folded up"""
# ---- where in the air it is looked for
RASTERS = (60.0, (105.0, 155.0)), (30.0, (75.0, 100.0, 125.0, 150.0, 175.0, 200.0))
"""mm between two places, and how high they are over the desk: coarse, and then, if that leads nowhere, fine"""
REACHES, THIN = (130.0, 320.0), 40.0
"""mm: how near and how far from both pan axles; and how far apart the places are that are kept of those in the file"""
IN_THE_AIR = np.radians([-15.0, 0.0, 15.0, 30.0, 50.0, 70.0])
"""leans of the giver's claw"""
CLOSER = (25.0, np.radians(8.0)), (12.0, np.radians(4.0)), (6.0, np.radians(2.0))
"""then, round a good one: so many mm and so many rad to every side, in smaller and smaller steps"""
ALIKE, UP = 0.15, np.array([0.0, 1.0, 0.0])
"""two arms whose planes stand at less than this to each other, rad, don't meet anywhere in particular"""
EACH, TRIES = 2, 16
"""so many are kept of each pair of holds; and so many in all are looked at closely before it gives up"""
STORED = "meet.npz"
"""in the runs folder: what `duo calibrate meet` has found"""
# ---- what it costs, seconds
TAKING, CHANGING, LANDING = 0.5, 0.9, 0.35
"""closing the jaws on the desk, changing hands, and letting go: all that isn't a way"""
TIGHT, LEANING = 0.15, 0.6
"""for every step down in ROOMS, and for every rad that a claw leans on the desk, either way"""


@dataclass(frozen=True)
class Handover:
    """Everything about one pass, worked out before anything moves."""

    giver: str
    taker: str
    take: Hold
    """how the giver picks the block up"""
    give: Grip
    """the giver's claw in the air, its arm's frame"""
    receive: Grip
    """the taker's claw in the air, its arm's frame"""
    fetch: Way
    """giver: from where it is to the block"""
    offer: Way
    """giver: from there to the meeting place"""
    meet: Way
    """taker: from where it is to the block in the air, its finger still beside it"""
    lay: Way
    """taker: from there to where the block goes"""
    back: Way
    """giver: off the block and home"""
    air: float
    """mm between the two claws at their nearest"""
    seconds: float
    gives: Held
    takes: Held
    """the block in the giver's claw, and in the taker's"""
    wide: tuple[float, float, float]
    """mm the jaws are open: the giver's on the way to the block, the taker's when it comes in, the giver's when it draws back"""


@dataclass(frozen=True)
class End:
    """One hand on the block near one of its ends, where it lies or where it is to lie."""

    held: Held
    q: np.ndarray
    off: float
    """mm of air beside the block on the way down"""
    price: float


@dataclass(frozen=True)
class Pair:
    """Both hands on the block at once, and how the taker's claw stands in the giver's: the same wherever in the air they do it."""

    gives: End
    takes: End
    turn: np.ndarray
    """(3, 3) the taker's axes"""
    at: np.ndarray
    """(3,) its tool point, mm"""


@dataclass(frozen=True)
class Meeting:
    """A pair of holds and a place in the air, before anybody has looked for the ways."""

    pair: Pair
    giver: ArmConfig
    taker: ArmConfig
    where: np.ndarray
    """(3,) mm, desk frame: both arms turn toward this place, and the block is at this height"""
    lean: float
    """of the giver's claw, rad"""
    seconds: float
    """about how long the pass takes, with a little on top for what makes it harder"""


def find(desk: Desk, thing: str, to: Place, config: Config, q0: dict[str, np.ndarray], *, giver: str | None = None,
         least: float = 5.0) -> Handover:
    """The quickest pass that gets this block to `to`. giver None = whoever can fetch it. Raises OutOfReach or NoWay."""
    it, kinds = desk.find(thing), {**config.kinds, **{k.name: k for k in desk.kinds}}
    kind, arms, why = kinds[it.kind], Arms(config), None
    if kind.size[0] < LEAST_LONG or kind.round:
        raise OutOfReach(f"two hands don't fit on {thing}: it would have to be {LEAST_LONG:.0f} mm long")
    if from_the_edge(corners(kind, to), config.desk.outline).min() < 0.0:
        raise OutOfReach(f"{thing} would stand over the edge of the desk there")
    takes_it, leaves_it = ({name: desk_for(arm.base, desk, kinds, without=(thing,), at=at) for name, arm in config.arms.items()}
                           for at in (it, put(it, to)))
    hands = [(gv, next(tk for tk in config.arms.values() if tk is not gv)) for gv in config.arms.values() if giver in (None, gv.name)]
    for leans in LEANS:
        pairs = []
        for gv, tk in hands:
            gives = _ends(it, kind, gv, takes_it[gv.name], leans)
            takes = _ends(put(it, to), kind, tk, leaves_it[tk.name], leans, leaving=True)
            pairs.append((_pairs(gives, takes, arms, least), gv, tk))
            if not gives or not takes:
                why = why or OutOfReach(f"the {gv.name} hand can't take {thing} near one end" if not gives
                                        else f"the {tk.name} hand can't set {thing} down there, held near one end")
        for where in places(kind, config):
            found = [m for some, gv, tk in pairs for m in _meetings(some, gv, tk, where, q0[tk.name])]
            for meeting in sorted(found, key=lambda m: m.seconds)[:TRIES]:
                gv, tk = meeting.giver, meeting.taker
                try:
                    before = desk_for(gv.base, desk, kinds, at=it)
                    return _worked_out(_closer(meeting, q0), to, arms, before, takes_it[gv.name], leaves_it[tk.name], q0, least)
                except (NoWay, OutOfReach) as no:
                    why = why if isinstance(why, NoWay) else no
    raise why or OutOfReach(f"there is no place in the air where both hands get hold of {thing}")


def clear_of(rooms: dict[str, Room], h: Handover) -> list[str]:
    """Names of what stands in the way of any part of this pass; [] = go."""
    fetch, come, leave = h.wide
    found: list[str] = []
    for arm, way, wide, held in ((h.giver, h.fetch, fetch, None), (h.giver, h.offer, h.give.width, h.gives), (h.giver, h.back, leave, None),
                                 (h.taker, h.meet, come, None), (h.taker, h.lay, h.receive.width, h.takes)):
        first, last = (k if k > 1 else 0 for k in way.keep)                        # the last mm round a thing are meant to be near
        near = (rooms[arm].gaps(way.q[first:len(way.q) - last], wide, held) < 0.0).any(0)
        found += [name for name, bad in zip([*rooms[arm].names, "the desk"], near) if bad and name not in found]
    return found


def meeting_places(thing_length: float, arms: Arms, config: Config, *, least: float = 5.0, n: int = 2000) -> np.ndarray:
    """(k, 7) places both hands can hold a block of this length with at least `least` mm between them: x, y, z of its middle, its
    yaw, each claw's lean, mm of air. Depends on nothing but the two arms, so `duo calibrate meet` works it out once.

    The block is a log of this length that one hand has taken flat and the other one is to set down on edge. The roomiest places first."""
    kind, rng, found = Kind("log", (thing_length, 25.0, 15.0)), np.random.default_rng(0), []
    rough = _raster(tuple(arm.base for arm in config.arms.values()), *RASTERS[1])
    for gv, tk in permutations(config.arms.values()):
        flat, edge = (Thing("log", "log", *arm.base.to_desk(np.array([0.0, 0.0, AXLE - 190.0]))[[0, 2]], 0.4, up=up)
                      for arm, up in ((gv, "flat"), (tk, "edge")))
        gives, takes = _ends(flat, kind, gv, Room([], gv.base), LEANS[0]), _ends(edge, kind, tk, Room([], tk.base), LEANS[0], leaving=True)
        pairs = _pairs(gives, takes, arms, least)
        if not pairs:
            continue
        k, where = rng.integers(len(pairs), size=n), rough[rng.integers(len(rough), size=n)] + rng.uniform(-15, 15, (n, 3))
        lean = rng.uniform(IN_THE_AIR[0], IN_THE_AIR[-1], n)
        for way in (1.0, -1.0):
            (P, R), (P2, R2), ok = _both_claws(pairs, k, where, lean, way, gv.base, tk.base)
            (q, there), (q2, there2) = _joints(P, R, gv), _joints(P2, R2, tk)
            for m in np.flatnonzero(ok & there & there2):
                air = _between(arms, gv, q[m:m + 1], 25.0, q2[m:m + 1], 15.0)
                if air >= least:
                    block = pairs[k[m]].gives.held.where(P[m], R[m])
                    leans = {gv.name: fk(q[m]).lean[0], tk.name: fk(q2[m]).lean[0]}
                    found.append((*(gv.base.to_desk(P[m] + R[m] @ pairs[k[m]].gives.held.sits[1])), block.yaw, leans["left"], leans["right"], air))
    return np.array(sorted(found, key=lambda row: -row[6])).reshape(-1, 7)


def coming(far: float) -> np.ndarray:
    """(n, 3) mm in the taker's claw: its tool point on its way onto the block, from so far, its finger still beside the block."""
    return np.linspace((FINGER, 0.0, -far), (FINGER, 0.0, 0.0), round(far / 2.5) + 1)


def leaving(far: float) -> np.ndarray:
    """(n, 3) mm in the giver's claw: its tool point on its way off the block, first aside, then so far back."""
    u = np.linspace(0, 1, round(far / 2.5) + 3)
    aside = np.minimum(1.0, 2 * u)
    return np.stack([ASIDE * aside * (2 - aside), 0 * u, -far * u ** 1.7], 1)


# ------------------------------------------------------------------ how each of them holds it
def _ends(it: Thing, kind: Kind, arm: ArmConfig, room: Room, leans: Sequence[float], *, leaving: bool = False) -> list[End]:
    """Every way for this hand to hold the block near one of its ends as it lies here, with room to get there; or, `leaving`, to let go of
    it and get away."""
    long, across = outline(kind, it.up)
    out = kind.size[0] / 2 - (TAKES if leaving else GIVES)
    where = [(0.0, kind.size[0] - FROM_THE_TOP)] if it.up == "end" else [(out, None), (-out, None)]
    found = []
    for (along, low), turn, side, lean in product(where, (0.0, pi / 2) if long == across else (0.0,), (1, -1), leans):
        here = replace(it, yaw=it.yaw + turn)
        g = grip(here, kind, Hold(along, side, lean, low), arm.base)
        if abs(arm.base.axes[1] @ g.R[:, 0]) > sin(CROOKED):
            continue                              # its pads would stand slanted to the block, and turn it when the other hand lets go
        q = reached(g, arm)
        for tight, off in enumerate(LET_GO[:1] if leaving else ROOMS):
            claw, wide = beside(g, off), g.width + (LET_GO[1] if leaving else 2 * off + 1.5)
            if q is not None and reached(claw, arm) is not None and room.below(claw.P, claw.R, wide)[0] == CLEAR:
                found.append(End(Held(g, here, kind, arm.base), q, off, TIGHT * tight + LEANING * abs(lean)))
                break
    return found


def _pairs(gives: list[End], takes: list[End], arms: Arms, least: float) -> list[Pair]:
    """Every giver with every taker at the other end, with at least so many mm between their claws. A block that looks the same when it is
    turned over or round may be handed over like that, too."""
    found = []
    for a, b in product(gives, takes):
        (axes, middle), (its_axes, its_middle) = a.held.sits, b.held.sits
        for same in looks_the_same(a.held.kind.size, a.held.kind.round):
            one, other = -(axes.T @ middle)[0], -(same @ its_axes.T @ its_middle)[0]      # mm from the block's middle to each claw
            turn = axes @ same @ its_axes.T
            at = middle - turn @ its_middle
            palms = np.linalg.norm(at - PALM * turn[:, 2] + (0.0, 0.0, PALM))
            if one * other < 0 and abs(one - other) > 20.0 and palms > HAND + least:
                found.append(Pair(a, b, turn, at))
    return [pair for pair in found if _apart(pair, arms, least)]


def _apart(p: Pair, arms: Arms, least: float) -> bool:
    """Do the two claws of this pair keep their distance: when both have the block, while the taker comes in, while the giver draws back?"""
    a, b = p.gives.held.grip.width, p.takes.held.grip.width
    return (arms.claws_apart(p.turn, p.at[None], least, open_one=a, open_other=b)
            and arms.claws_apart(p.turn, p.at + coming(COMES[0])[::-4] @ p.turn.T, least, open_one=a, open_other=b + FINGER + THUMB)
            and arms.claws_apart(p.turn, p.at - leaving(LEAVES[0])[2::3], least, open_one=a + WIDER, open_other=b))


# ------------------------------------------------------------------ where in the air
def places(kind: Kind, config: Config) -> Iterator[np.ndarray]:
    """(k, 3) mm, desk frame: where to look first, and where after that when it leads nowhere. What `duo calibrate meet` has found for this
    kind, if it has; then a coarse raster over all that both arms can reach; then a fine one."""
    bases, file = tuple(arm.base for arm in config.arms.values()), config.runs / STORED
    if file.exists() and (found := _stored(file, file.stat().st_mtime, kind.name, bases)) is not None:
        yield found
    for mm, heights in RASTERS:
        yield _raster(bases, mm, heights)


@lru_cache(maxsize=8)
def _stored(file: Path, when: float, kind: str, bases: tuple[Base, ...]) -> np.ndarray | None:
    """The places in the file, thinned out. None = it has none for this kind, or the arms stand elsewhere by now."""
    with np.load(file) as found:
        if kind not in found or not np.allclose(found["bases"], numbers(bases), atol=0.01):
            return None
        return np.unique(np.round(found[kind][:, :3] / THIN), axis=0) * THIN


def numbers(bases: Sequence[Base]) -> np.ndarray:
    """(arms, 6) how the arms stand, to tell later whether they still do."""
    return np.array([(b.x, b.z, b.y, b.turn, b.tip_x, b.tip_z) for b in bases])


@lru_cache(maxsize=8)
def _raster(bases: tuple[Base, ...], mm: float, heights: tuple[float, ...]) -> np.ndarray:
    axles = np.array([b.to_desk(np.array([0.0, 0.0, AXLE])) for b in bases])[:, [0, 2]]
    near, far = REACHES
    low, high = axles.min(0) - far, axles.max(0) + far
    flat = np.stack(np.meshgrid(np.arange(low[0], high[0], mm), np.arange(low[1], high[1], mm), indexing="ij"), -1).reshape(-1, 2)
    away = np.linalg.norm(flat[:, None] - axles, axis=2)
    return np.array([(x, y, z) for x, z in flat[((away > near) & (away < far)).all(1)] for y in heights])


def _meetings(pairs: list[Pair], gv: ArmConfig, tk: ArmConfig, where: np.ndarray, q0: np.ndarray) -> list[Meeting]:
    """For each pair of holds the quickest few of all these places and leans. q0 = where the taker is now."""
    if not pairs:
        return []
    k, i, j = (a.ravel() for a in np.meshgrid(np.arange(len(pairs)), np.arange(len(where)), np.arange(len(IN_THE_AIR)), indexing="ij"))
    seconds = _seconds(pairs, k, where[i], IN_THE_AIR[j], gv, tk, q0)
    found = []
    for n, pair in enumerate(pairs):
        mine = np.flatnonzero((k == n) & np.isfinite(seconds))
        found += [Meeting(pair, gv, tk, where[i[m]], float(IN_THE_AIR[j[m]]), float(seconds[m])) for m in mine[seconds[mine].argsort()[:EACH]]]
    return found


def _closer(m: Meeting, q0: dict[str, np.ndarray]) -> Meeting:
    """The quickest one round about this one: a step to every side, in place and lean, then smaller steps from there."""
    steps = np.array([s for s in product((-1.0, 0.0, 1.0), repeat=4) if np.abs(s).sum() <= 2])
    for mm, rad in CLOSER:
        where, lean = m.where + mm * steps[:, :3], m.lean + rad * steps[:, 3]
        seconds = _seconds([m.pair], np.zeros(len(steps), int), where, lean, m.giver, m.taker, q0[m.taker.name])
        best = seconds.argmin()
        m = replace(m, where=where[best], lean=float(lean[best]), seconds=float(seconds[best]))
    return m


def _seconds(pairs: list[Pair], k: np.ndarray, where: np.ndarray, lean: np.ndarray, gv: ArmConfig, tk: ArmConfig, q0: np.ndarray) -> np.ndarray:
    """(n,) about how long a pass takes with pair k, the block here and the giver's claw leaning so; inf where an arm doesn't get there."""
    return np.min([_one_way(pairs, k, where, lean, way, gv, tk, q0) for way in (1.0, -1.0)], 0)


def _one_way(pairs: list[Pair], k: np.ndarray, where: np.ndarray, lean: np.ndarray, way: float, gv: ArmConfig, tk: ArmConfig,
             q0: np.ndarray) -> np.ndarray:
    """`_seconds` for one of the two ways to have the block in both claws."""
    (P, R), (P2, R2), ok = _both_claws(pairs, k, where, lean, way, gv.base, tk.base)
    q, there = _joints(P, R, gv)
    q2, there2 = _joints(P2, R2, tk)
    ok &= there & there2
    ok[ok] &= _joints(P[ok] + R[ok] @ leaving(LEAVES[0])[-1], R[ok], gv)[1] & _joints(P2[ok] + R2[ok] @ coming(COMES[0])[0], R2[ok], tk)[1]
    offer = _travel(q - np.array([p.gives.q for p in pairs])[k], gv)
    lay = _travel(q2 - np.array([p.takes.q for p in pairs])[k], tk)
    waits = np.maximum(0.0, _travel(q2 - q0, tk) - offer - 1.5)                     # the taker has all the time that the giver needs
    price = np.array([p.gives.price + p.takes.price for p in pairs])[k]
    return np.where(ok, offer + lay + waits + price, np.inf)


def _travel(turn: np.ndarray, arm: ArmConfig) -> np.ndarray:
    """(n,) seconds an arm takes at least to turn its joints so far (n, 5), from rest to rest."""
    turn, speed, push = np.abs(turn), TOP * arm.speed, arm.push
    return np.where(turn > speed ** 2 / push, turn / speed + speed / push, 2 * np.sqrt(turn / push)).max(1)


def _both_claws(pairs: list[Pair], k: np.ndarray, where: np.ndarray, lean: np.ndarray, way: float, giver: Base,
                taker: Base) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Both claws on one block about here (n, 3), desk frame, the giver's claw leaning so (n,). -> tool points (n, 3) and axes (n, 3, 3) of
    the giver's and of the taker's claw, each in its own arm's frame, and whether there is such a way.

    Both arms turn toward that place. With that their upright planes are known, and a claw can only point within its own. The giver's
    claw can still be rolled, and the taker's goes round with it until it points within the taker's plane, which is to say square to that
    plane's side. Written out for the angle of the roll that is  a cos + b sin + c = 0. It has two answers or none; `way` (+1 or -1)
    says which. Now both claws are turned as they will be, and each wrist has to lie in its own plane too: that makes one line on the
    desk for each arm, and the block goes over the point where they cross."""
    sits, its, turn = (np.array(of)[k] for of in zip(*((p.gives.held.sits[1], p.takes.held.sits[1], p.turn) for p in pairs)))
    points, across = turn[:, :, 2], giver.axes.T @ taker.axes      # the taker's z in the giver's claw; its directions in the giver's frame
    (ahead, side), (_, its_side) = (_plane(heading(*base.to_arm(where)[:, [0, 2]].T)) for base in (giver, taker))
    square, cl, sl = its_side @ across.T, np.cos(lean)[:, None], np.sin(lean)[:, None]
    level, out = cl * ahead + sl * UP, sl * ahead - cl * UP
    on_level, on_side, on_out = ((square * v).sum(1) for v in (level, side, out))
    a, b = points[:, 0] * on_level + points[:, 1] * on_side, points[:, 0] * on_side - points[:, 1] * on_level
    cosine = -points[:, 2] * on_out / np.maximum(np.hypot(a, b), 1e-9)
    roll = np.arctan2(b, a) + way * np.arccos(np.clip(cosine, -1, 1))
    c, s = np.cos(roll)[:, None], np.sin(roll)[:, None]
    R = np.stack([c * level + s * side, c * side - s * level, out], 2)
    R2 = across.T @ R @ turn
    lines = []
    for base, axes, hold, right in ((giver, R, sits, side), (taker, R2, its, its_side)):
        normal = right @ base.axes.T
        far = SIDE + AXLE * right[:, 2] + (np.einsum("nij,nj->ni", axes, hold + TOOL) * right).sum(1) + normal @ (base.x, base.y, base.z)
        lines.append((normal[:, 0], normal[:, 2], far - normal[:, 1] * where[:, 1]))
    (x1, z1, d1), (x2, z2, d2) = lines
    apart = x1 * z2 - x2 * z1                     # the sine of the angle between the two planes
    safe = np.where(np.abs(apart) > ALIKE, apart, 1.0)
    middle = np.stack([(d1 * z2 - d2 * z1) / safe, where[:, 1], (x1 * d2 - x2 * d1) / safe], 1)
    P, P2 = giver.to_arm(middle) - np.einsum("nij,nj->ni", R, sits), taker.to_arm(middle) - np.einsum("nij,nj->ni", R2, its)
    return (P, R), (P2, R2), (np.abs(cosine) < 1.0) & (np.abs(apart) > ALIKE)


def _plane(pan: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 3) twice: straight ahead, and to the right, for an arm turned like this."""
    c, s, o = np.cos(pan), np.sin(pan), np.zeros(len(pan))
    return np.stack([s, o, -c], 1), np.stack([c, o, s], 1)


def _pan(P: np.ndarray, R: np.ndarray) -> np.ndarray:
    """(n,) the pan joint of an arm whose claw stands like this: its wrist says it."""
    x, _, z = (P - R @ np.array(TOOL)).T
    return np.arctan2(x, AXLE - z) - np.arcsin(np.minimum(1.0, SIDE / np.hypot(x, AXLE - z)))


def _joints(P: np.ndarray, R: np.ndarray, arm: ArmConfig) -> tuple[np.ndarray, np.ndarray]:
    """Claws (n, 3) and (n, 3, 3) that point within the arm's plane -> joints (n, 5), and whether the arm gets there (n,)."""
    ahead, side = _plane(_pan(P, R))
    lean = np.arctan2((R[:, :, 2] * ahead).sum(1), -R[:, 1, 2])
    level = np.cos(lean)[:, None] * ahead + np.sin(lean)[:, None] * np.array([0.0, 1.0, 0.0])
    q, short = ik(P, lean, roll=ALONG - np.arctan2((R[:, :, 0] * side).sum(1), (R[:, :, 0] * level).sum(1)))
    q[:, 4] = roll_inside(q[:, 4], arm)
    return q, (short == 0) & inside(q, arm.low, arm.high, SPARE)


# ------------------------------------------------------------------ and the ways there
def _worked_out(m: Meeting, to: Place, arms: Arms, before: Room, room: Room, its_room: Room, q0: dict[str, np.ndarray],
                least: float) -> Handover:
    """Look up all the ways for this meeting. Raises NoWay or OutOfReach. The desk as the giver has to avoid it while the block still lies
    there, and without it; and as the taker has to."""
    gv, tk, gives, takes = m.giver, m.taker, m.pair.gives.held, m.pair.takes.held
    give, receive = _in_the_air(m, q0[tk.name])
    q, q2 = reached(give, gv), reached(receive, tk)
    if q is None or q2 is None:
        raise OutOfReach(f"the two hands don't get together round {gives.name}")
    wide = gives.grip.width + 2 * m.pair.gives.off + 1.5, receive.width + FINGER + THUMB, give.width + WIDER

    def clear(arm: ArmConfig, open_mm: float, other: ArmConfig, stands: np.ndarray, its_open: float, mm: float) -> Also:
        return lambda rows: ~_near(arms, other, stands[None], its_open, rows, open_mm, mm)[0]

    aim = aimed(min(takes.claw_for(to), key=lambda g: np.abs(g.R - takes.grip.R).max(), default=takes.grip), to, tk)
    offer = route(m.pair.gives.q, give, gv, room, held=gives, fall=0, also=clear(gv, give.width, tk, q0[tk.name], 20.0, KEEPS_OFF))
    lay = route(q2, aim, tk, its_room, held=takes, rise=0, also=clear(tk, receive.width, gv, gv.home, 20.0, KEEPS_OFF))
    back = _first(LEAVES, lambda far: home(q, gv, room, open_mm=wide[2], out=_rows(give, q, leaving(far), gv),
                                           also=clear(gv, wide[2], tk, q2, receive.width, least)))
    beside_it = replace(receive, P=receive.P + FINGER * receive.R[:, 0])
    meet = _first(COMES, lambda far: route(q0[tk.name], beside_it, tk, its_room, open_mm=wide[1], into=_rows(receive, q2, coming(far), tk),
                                           also=clear(tk, wide[1], gv, q, give.width, least)))
    fetch = route(q0[gv.name], beside(gives.grip, m.pair.gives.off), gv, before, open_mm=wide[0],
                  also=clear(gv, wide[0], tk, q0[tk.name], 20.0, KEEPS_OFF))
    air = min(_between(arms, gv, q, give.width, meet.q[-meet.keep[1]:], wide[1]), _between(arms, gv, back.q, wide[2], q2, receive.width))
    seconds = max(fetch.seconds + TAKING + offer.seconds, meet.seconds) + CHANGING + lay.seconds + LANDING
    return Handover(gv.name, tk.name, gives.grip.hold, give, receive, fetch, offer, meet, lay, back, air, seconds, gives, takes, wide)


def _in_the_air(m: Meeting, q0: np.ndarray) -> tuple[Grip, Grip]:
    """Both claws of this meeting, the quicker of the two ways."""
    k, where, lean = np.zeros(1, int), m.where[None], np.array([m.lean])
    way = min((1.0, -1.0), key=lambda way: _one_way([m.pair], k, where, lean, way, m.giver, m.taker, q0)[0])
    *claws, _ = _both_claws([m.pair], k, where, lean, way, m.giver.base, m.taker.base)
    found = []
    for end, (P, R) in zip((m.pair.gives, m.pair.takes), claws):
        ahead, _ = _plane(_pan(P, R))
        found.append(replace(end.held.grip, P=P[0], R=R[0], lean=atan2(R[0, :, 2] @ ahead[0], -R[0, 1, 2]), yaw=atan2(R[0, 2, 0], R[0, 0, 0])))
    return found[0], found[1]


def _rows(g: Grip, q: np.ndarray, along: np.ndarray, arm: ArmConfig) -> np.ndarray:
    """(n, 5) the joints for this claw moved by so many mm in its own frame (n, 3)."""
    return line(g.P + along @ g.R.T, np.full(len(along), g.lean), np.full(len(along), q[4]), arm)


def _first(choices: Sequence[float], way: Callable[[float], Way]) -> Way:
    """The way for the first of these with which there is one. Raises what the last one raised."""
    for choice in choices[:-1]:
        try:
            return way(choice)
        except (NoWay, OutOfReach):
            pass
    return way(choices[-1])


def _near(arms: Arms, one: ArmConfig, q: np.ndarray, open_mm: float, q2: np.ndarray, its_open: float, least: float) -> np.ndarray:
    """(n, m) yes or no: this arm in poses q (n, 5), and the other one in poses q2 (m, 5), nearer than that?"""
    if one.name == "left":
        return arms.too_near(q, q2, least=least, open_left=open_mm, open_right=its_open)
    return arms.too_near(q2, q, least=least, open_left=its_open, open_right=open_mm).T


def _between(arms: Arms, gv: ArmConfig, q: np.ndarray, open_mm: float, q2: np.ndarray, its_open: float) -> float:
    """mm between the giver in these poses and the taker in those."""
    if gv.name == "left":
        return arms.between(q, q2, open_left=open_mm, open_right=its_open)[0]
    return arms.between(q2, q, open_left=its_open, open_right=open_mm)[0]
