"""One on top of the other. And what every building job asks first: where on this desk?"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from duo import kinematics as kin
from duo.config import Config
from duo.errors import NoWay
from duo.plan.claws import LEAVING, Memory, clear_of
from duo.plan.order import IN_PLACE, TURNED
from duo.world import Desk, Place, Thing, height, near, outline, same_way_up

GAP = 21.0
"""mm between two logs that lie side by side: enough for the finger that lets go of the second one"""
HAND = 32.0
"""mm round a building that a hand needs to come down beside it"""
GIVE_OR_TAKE = (0.0, 0.0), (0.0, -6.0), (6.0, 0.0), (-6.0, 0.0), (0.0, 6.0)
"""mm: how far off a building may come to stand"""
CARRY, MOVE_AWAY = 4.7, 5.0
"""seconds: what it saves when a piece stands in its place already, and what it costs when somebody lies where the building is to go"""


def drawing(desk: Desk, config: Config, *, kinds: Sequence[str] = ()) -> list[Place]:
    """The blocks that are there, widest at the bottom, the tall one last, on the nearest clear spot both the blocks and the
    hand's way out fit round. kinds = bottom first, to say it yourself. It ends where no hand gets any higher. Where there are no
    blocks, one of logs."""
    memory = Memory(config, desk.fixed)
    there = [t for t in loose(desk, memory) if (t.kind in kinds if kinds else t.kind != "log")]
    if not kinds and len(there) < 2:
        return crosswise(desk, config)
    size = {t.name: outline(config.kinds[t.kind], t.up) for t in there}
    if kinds:
        there.sort(key=lambda t: kinds.index(t.kind))
    else:                                         # every block keeps the side it lies on: a hand alone can't turn one over
        there.sort(key=lambda t: (t.up == "end", -size[t.name][1], -size[t.name][0]))
    tower, foot = [], 0.0
    for t in there:
        if not _so_high(memory, t.kind, t.up, 0.0, foot):
            break
        below = (tower[-1].name,) if tower else ()
        tower.append(Place(0.0, 0.0, 0.0, foot, t.up, t.kind, f"{len(tower) + 1}: {t.kind}", below))
        foot += height(config.kinds[t.kind], t.up)
    return site(desk, config, tower)


def crosswise(desk: Desk, config: Config, *, stories: int | None = None) -> list[Place]:
    """Logs two by two, each pair across the one below. None = as many stories as there are flat ones for, and a hand gets up to."""
    log, memory = config.kinds["log"], Memory(config, desk.fixed)
    flat = [t for t in loose(desk, memory) if t.kind == "log" and t.up == "flat"]
    _, wide = outline(log, "flat")
    off, pile = (wide + GAP) / 2, []
    for s in range(len(flat) // 2 if stories is None else stories):
        foot, across = s * height(log, "flat"), s % 2 == 1
        yaw = 0.0 if across else math.pi / 2
        if stories is None and not _so_high(memory, "log", "flat", yaw, foot):
            break
        on = tuple(p.name for p in pile[-2:])
        for side in (-1, 1):
            x, z = (0.0, side * off) if across else (side * off, 0.0)
            pile.append(Place(x, z, yaw, foot, "flat", "log", f"story {s + 1}, {'left' if side < 0 else 'right'}", on))
    return site(desk, config, pile)


def loose(desk: Desk, memory: Memory) -> list[Thing]:
    """What there is to build with: seen well, and where a hand can pick it up."""
    return [t for t in desk.things if t.sure >= 0.5 and memory.graspable(memory.spot(t))]


def site(desk: Desk, config: Config, parts: Sequence[Place], *, fits: Callable[[list[Place]], bool] | None = None) -> list[Place]:
    """This drawing, which is round (0, 0), on the spot where it takes the least work: where part of it stands already, or else where nobody
    lies in the way, near the blocks it is made of. One and the same hand has to reach all of it. fits = anything else a spot has to have,
    and a few mm to every side as well, because nothing is ever set down exactly. Raises NoWay when there is none."""
    if not parts:
        raise NoWay("there is nothing on the desk to build this from")
    memory, stands = Memory(config, desk.fixed), _where_it_stands(desk, config, parts)
    spots = np.concatenate([stands, _all_over(config, memory)])
    worth = _work(desk, config, memory, parts, spots)
    for k in np.argsort(worth, kind="stable"):
        if not np.isfinite(worth[k]):
            break
        there = laid_over(desk, config, [replace(p, x=p.x + float(spots[k, 0]), z=p.z + float(spots[k, 1])) for p in parts])
        near_by = [[replace(p, x=p.x + x, z=p.z + z) for p in there] for x, z in GIVE_OR_TAKE]
        some = any if k < len(stands) else all    # what stands there already needn't move for a mm
        if (fits is None or some(map(fits, near_by))) and some(_one_hand_builds_it(memory, places) for places in near_by):
            return there
    raise NoWay("there is no spot on this desk where a hand could build it: something that never moves is in the way, or it is out of reach")


def laid_over(desk: Desk, config: Config, places: Sequence[Place]) -> list[Place]:
    """A little to one side, so that it lies as well as it can over all the pieces that stand there already, and not only over one."""
    off = [(t.x - p.x, t.z - p.z) for p in places for t in desk.things if near(t, p, mm=2 * IN_PLACE, deg=TURNED, kind=config.kinds[p.kind])]
    x, z = np.median(off, axis=0).tolist() if len(off) > 1 else (0.0, 0.0)
    return [replace(p, x=p.x + x, z=p.z + z) for p in places]


def _so_high(memory: Memory, kind: str, up: str, yaw: float, foot: float) -> bool:
    """Could any hand set such a block down that high, on the best spot it has?"""
    for hand in memory.hands:
        arm = memory.config.arm(hand)
        for away in (150.0, 180.0, 210.0, 240.0):
            x, _, z = arm.base.to_desk((0.0, 0.0, kin.AXLE - away))
            if memory.claws(memory.spot(Thing(kind, "", float(x), float(z), yaw, foot, up)), hand).open[LEAVING]:
                return True
    return False


def _all_over(config: Config, memory: Memory) -> np.ndarray:
    """(n, 2) mm: every 13 mm wherever a hand could set something down."""
    spots = np.concatenate([memory.parking(kind, "flat", hand, 0.0)[:, :2] for kind in config.kinds for hand in memory.hands])
    return np.unique(spots, axis=0)


def _where_it_stands(desk: Desk, config: Config, parts: Sequence[Place]) -> np.ndarray:
    """(n, 2) mm: where the middle would have to be so that some block that is there already is a part of it."""
    found = [(t.x - p.x, t.z - p.z) for p in parts if p.foot < 1.0 for t in desk.things
             if t.kind == p.kind and near(t, replace(p, x=t.x, z=t.z), mm=IN_PLACE, deg=TURNED, kind=config.kinds[p.kind])]
    return np.array(found, float).reshape(-1, 2)


def _work(desk: Desk, config: Config, memory: Memory, parts: Sequence[Place], spots: np.ndarray) -> np.ndarray:
    """(n,) seconds, roughly, to clear each of these spots and to bring the parts there, less for every part that stands there already.
    Infinite where something that never moves is in the way."""
    far = np.array([[t.x, t.z] for t in loose(desk, memory) if t.kind in {p.kind for p in parts}]).reshape(-1, 2)
    far = np.sort(np.hypot(spots[:, None, 0] - far[:, 0], spots[:, None, 1] - far[:, 1]), axis=1)[:, :len(parts)].sum(1) / 1000.0 if len(far) else 0.0
    work = np.zeros(len(spots)) + far
    things = [memory.spot(t) for t in desk.things]
    rows = np.array([(*s.bare[:6], s.top, s.bare[7]) for s in things]).reshape(-1, 8)
    still = np.array([s.rows[0] for s in {s.number: s for of in memory.round.values() for _, s in of}.values()])
    stands, in_the_way = np.zeros((len(spots), len(things)), bool), np.zeros((len(spots), len(things)), bool)
    for p in parts:
        kind, boxes = config.kinds[p.kind], np.column_stack([spots + (p.x, p.z), np.full(len(spots), p.yaw)])
        long, wide = outline(kind, p.up)
        if p.foot < 1.0:
            work[~clear_of(boxes, long / 2, wide / 2 + HAND / 2, still).all(1)] = np.inf
        for j, t in enumerate(desk.things):
            if t.kind == p.kind and same_way_up(t, p, kind) and abs(t.foot - p.foot) < IN_PLACE:
                turn = (t.yaw - p.yaw + math.pi / 2) % math.pi - math.pi / 2
                stands[:, j] |= (np.hypot(boxes[:, 0] - t.x, boxes[:, 1] - t.z) < IN_PLACE) & (abs(turn) < math.radians(TURNED))
        in_the_way |= ~clear_of(boxes, long / 2 + 2.0, wide / 2 + HAND, rows) & (rows[:, 6] > p.foot)
    return work + MOVE_AWAY * (in_the_way & ~stands).sum(1) - CARRY * stands.sum(1)


def _one_hand_builds_it(memory: Memory, places: Sequence[Place]) -> bool:
    """Is there a hand that could set down every part of it, if nothing but what never moves were in the way?"""
    spots = [memory.spot(Thing(p.kind, "", p.x, p.z, p.yaw, p.foot, p.up)) for p in places]
    near, far = memory.config.desk.reach
    for hand in memory.hands:
        x, _, z = memory.config.arm(hand).base.to_desk((0.0, 0.0, kin.AXLE))
        away = [math.hypot(p.x - x, p.z - z) for p in places]
        if near < min(away) and max(away) < far:                                   # the farthest first: that is where it fails
            if all(memory.claws(s, hand).open[LEAVING] for _, _, s in sorted(zip(away, range(len(spots)), spots, strict=True), reverse=True)):
                return True
    return False
