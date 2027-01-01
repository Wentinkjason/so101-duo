"""A tidy desk, as a drawing: every block with a home of its own goes there, everything else in rows along the back edge."""
from __future__ import annotations

import math
from collections.abc import Collection, Iterator, Sequence
from dataclasses import replace

import numpy as np

from duo.config import Config
from duo.plan.claws import EASY, Memory, clear_of
from duo.world import Desk, Place, Thing, outline

BESIDE, BEHIND = 30.0, 14.0
"""mm of air that a thing gets at its sides, where the fingers go, and at its ends"""
STRAIGHT = math.radians(10.0)
"""a thing lies straight when it is turned no more than this from pointing away from the arms or lying square to that"""


def drawing(desk: Desk, config: Config, *, only: Sequence[str] = ()) -> list[Place]:
    """A place for every loose thing on this desk (or for the kinds in `only`): first the ones named in duo.toml, then rows with
    room for a hand between them, in front of the arm that is nearer. What already lies well stays, and so does what `left_out` tells."""
    return _sorted_out(desk, config, only)[0]


def left_out(desk: Desk, config: Config, *, only: Sequence[str] = ()) -> dict[str, str]:
    """What lies about and has no place in that drawing: name -> why."""
    return _sorted_out(desk, config, only)[1]


def _sorted_out(desk: Desk, config: Config, only: Sequence[str]) -> tuple[list[Place], dict[str, str]]:
    memory = Memory(config, desk.fixed)
    loose = [t for t in desk.things if t.sure >= 0.5 and (not only or t.kind in only) and memory.graspable(memory.spot(t))]
    there = [t for t in desk.things if t not in loose]
    left = {t.name: "no hand can pick it up where it lies" for t in there if t.sure >= 0.5 and (not only or t.kind in only) and not _straight(t)}
    places = []
    for name, p in config.desk.places.items():
        fitting = [t for t in loose if t.kind == p.kind]
        if fitting:                               # whoever is nearest to a home gets it, the right way up before the others
            loose.remove(min(fitting, key=lambda t: (t.up != p.up, math.hypot(t.x - p.x, t.z - p.z))))
            places.append(Place(p.x, p.z, p.yaw, p.foot, p.up, p.kind, name))
    stay = [t for t in loose if _lies_well(t, desk, memory) and _clear(t, np.array([_with_room(p, config) for p in places]).reshape(-1, 8), config)]
    places += [Place(t.x, t.z, t.yaw, 0.0, t.up, t.kind, f"where {t.name} is") for t in stay]
    for t in sorted((t for t in loose if t not in stay), key=lambda t: (t.kind, t.up, t.x)):
        spot = next(_free_spots(t, [*places, *there], memory), None)
        if spot is not None:
            places.append(Place(*spot, 0.0, t.up, t.kind, f"row, {len(places) + 1}"))
        else:                                     # a desk that is that full stays as it is
            left[t.name] = "there is no room for it in any row"
    return places, left


def aside(desk: Desk, config: Config, *, keep_free: Sequence[Place], who: Collection[str] = ()) -> list[Place]:
    """Everything that lies where `keep_free` wants to be, somewhere else, and nothing more: to clear a building site. who = names, when it is
    known who is in the way. What isn't has a place in this drawing as well, the one where it is, or it would be taken for what has to go."""
    memory, kept = Memory(config, desk.fixed), np.array([_with_room(p, config) for p in keep_free]).reshape(-1, 8)
    loose = [t for t in desk.things if t.sure >= 0.5]
    in_the_way = [t for t in loose if (t.name in who if who else not _clear(t, kept, config))]
    places = [Place(t.x, t.z, t.yaw, t.foot, t.up, t.kind, f"where {t.name} is") for t in loose if t not in in_the_way and t.foot < 1.0 and not t.tilt]
    there = [t for t in desk.things if t not in in_the_way]
    for t in in_the_way:
        spot = next(_free_spots(t, [*keep_free, *places, *there], memory), None)
        if spot is not None:
            places.append(Place(*spot, 0.0, t.up, t.kind, f"aside, {len(places) + 1}"))
    return places


def _straight(t: Thing) -> bool:
    """On the desk, level, and square to the arms."""
    return t.foot < 1.0 and not t.tilt and (t.yaw + STRAIGHT) % (math.pi / 2) <= 2 * STRAIGHT


def _lies_well(t: Thing, desk: Desk, memory: Memory) -> bool:
    """Straight, where a hand can take it without having to be careful about anybody."""
    if not _straight(t):
        return False
    others = np.array([memory.spot(o).bare for o in desk.things if o.name != t.name]).reshape(-1, 8)
    return any(memory.claws(memory.spot(t), hand).open[EASY] for hand in memory.hands) and _clear(t, others, memory.config)


def _free_spots(t: Thing, there: Sequence[Thing | Place], memory: Memory) -> Iterator[tuple[float, float, float]]:
    """x, z, yaw where this thing could lie in a row, pointing away from the arms: in front of the nearer arm before the other one, the
    back row first, in it from the thing itself outward."""
    config = memory.config
    rows = np.array([_with_room(o, config) for o in there]).reshape(-1, 8)
    long, wide = outline(config.kinds[t.kind], t.up)
    for hand in sorted(memory.reachable(memory.spot(t), leaving=False), key=lambda hand: abs(t.x - config.arm(hand).base.x)):
        spots = memory.parking(t.kind, t.up, hand, BEHIND)
        spots = spots[spots[:, 2] > 0.1]                                           # those that point away from the arms
        spots = spots[clear_of(spots, long / 2 + 1.0, wide / 2 + 1.0, rows).all(1)]
        back = spots[:, 1] - spots[:, 1].min(initial=0.0)
        row = np.round(back / (long + BEHIND))
        in_line = np.abs(back - row * (long + BEHIND)) < 7.0                       # a row is one line, and not wherever there is room
        spots, row = spots[in_line], row[in_line]
        for x, z, yaw in spots[np.lexsort((np.abs(spots[:, 0] - t.x), row))].tolist():
            if memory.reachable(memory.spot(replace(t, x=x, z=z, yaw=yaw, foot=0.0)), leaving=True):
                yield x, z, yaw


def _with_room(p: Thing | Place, config: Config) -> tuple[float, ...]:
    """Its outline with the air it is to have, as a row for `clear_of`."""
    long, wide = outline(config.kinds[p.kind], p.up)
    return p.x, p.z, math.cos(p.yaw), math.sin(p.yaw), long / 2 + BEHIND, wide / 2 + BESIDE, 1e3, 0.0


def _clear(t: Thing, rows: np.ndarray, config: Config) -> bool:
    long, wide = outline(config.kinds[t.kind], t.up)
    return bool(clear_of(np.array([[t.x, t.z, t.yaw]]), long / 2 + BEHIND / 2, wide / 2 + BESIDE / 2, rows).all())
