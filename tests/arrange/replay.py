"""A plan, done on paper and watched by somebody who doesn't know how it was made.

Nothing of duo.plan's geometry is used in here: outlines are clouds of points, a hand is two fingers, each a little box. So a
mistake in the planner can't hide behind the same mistake in its test."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from duo.config import Config
from duo.grip import Hold
from duo.plan.moves import Move
from duo.world import Desk, Place, Thing

RESTS = 6.0
"""mm: an underside this near to a top stands on it"""
SPARE = 2.0
"""mm a block's middle has to be in from the edge of what carries it"""


class NotPossible(AssertionError):
    """The plan does something no hand can do."""


def size(config: Config, t: Thing | Place) -> tuple[float, float, float]:
    """(along its yaw, across it, high) mm."""
    long, wide, thick = config.kinds[t.kind].size
    return {"flat": (long, wide, thick), "edge": (long, thick, wide), "end": (wide, thick, long)}[t.up]


def cloud(config: Config, t: Thing | Place, step: float = 2.5) -> np.ndarray:
    """(n, 2) points all over its outline."""
    long, wide, _ = size(config, t)
    u, v = (np.linspace(-d / 2, d / 2, int(d / step) + 2) for d in (long, wide))
    p = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
    if config.kinds[t.kind].round and t.up == "flat":
        p = p[np.hypot(*p.T) <= long / 2]
    c, s = math.cos(t.yaw), math.sin(t.yaw)
    return p @ np.array([[c, s], [-s, c]]) + (t.x, t.z)


def inside(config: Config, t: Thing | Place, p: np.ndarray, deep: float = 0.0) -> np.ndarray:
    """Which of these points are in its outline, more than `deep` mm from the edge?"""
    long, wide, _ = size(config, t)
    d, c, s = p - (t.x, t.z), math.cos(t.yaw), math.sin(t.yaw)
    if config.kinds[t.kind].round and t.up == "flat":
        return np.hypot(*d.T) < long / 2 - deep
    return (np.abs(d @ (c, s)) < long / 2 - deep) & (np.abs(d @ (-s, c)) < wide / 2 - deep)


def top(config: Config, t: Thing | Place, at: np.ndarray | None = None) -> np.ndarray | float:
    """How high it is at these points, or at its highest. A block with one end up is a slope."""
    long, wide, high = size(config, t)
    tilt = getattr(t, "tilt", 0.0)
    if not tilt:
        return t.foot + high
    a, b = abs(math.cos(t.tilt_to - t.yaw)), abs(math.sin(t.tilt_to - t.yaw))
    middle = t.foot + (high * math.cos(tilt) + (a * long + b * wide) * math.sin(tilt)) / 2
    if at is None:
        return t.foot + high * math.cos(tilt) + (a * long + b * wide) * math.sin(tilt)
    return middle + high / 2 / math.cos(tilt) - ((at - (t.x, t.z)) @ (math.cos(t.tilt_to), math.sin(t.tilt_to))) * math.tan(tilt)


def stands_on(config: Config, t: Thing, others: Sequence[Thing]) -> list[Thing]:
    """Which of these carry it, be it at one end only?"""
    found = []
    for o in others:
        over = cloud(config, t)[inside(config, o, cloud(config, t), 2.5)]
        if len(over) and (abs(float(top(config, o)) - t.foot) < RESTS or (t.tilt or o.tilt) and t.foot + 2 * size(config, t)[2] > float(top(config, o)) > t.foot + 2
                          and float(top(config, t)) > float(top(config, o)) + 2):
            found.append(o)
    return found


def carried(config: Config, t: Thing, others: Sequence[Thing], spare: float = SPARE) -> bool:
    """Is its middle over the desk, or between what it stands on?"""
    if t.foot < 1.0:
        return True
    p = cloud(config, t, 1.5)
    ground = np.zeros(len(p), bool)
    for o in others:
        if abs(float(top(config, o)) - t.foot) < RESTS:
            ground |= inside(config, o, p)
    if not ground.any():
        return False
    ways = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    return float(((p[ground] - (t.x, t.z)) @ np.stack([np.cos(ways), np.sin(ways)])).max(0).min()) > spare


def fingers(config: Config, t: Thing | Place, hold: Hold) -> list[tuple[np.ndarray, float]]:
    """Where the finger and the thumb are beside a block that is held like this: points, and how high their tips are. Thinner than they really
    are (7 mm of 11, close to the block), and as high as the claw's lean can lift one of them, so what this complains about is wrong for
    certain."""
    long, wide, _ = size(config, t)
    wide, yaw = (long, t.yaw + math.pi / 2) if hold.ends else (wide, t.yaw)
    u = np.linspace(-5.0, 5.0, 5) + hold.along
    c, s = math.cos(yaw), math.sin(yaw)
    jaws = []
    tilt, held_at = getattr(t, "tilt", 0.0), np.array([[t.x + hold.along * math.cos(t.yaw), t.z + hold.along * math.sin(t.yaw)]])
    under = float(top(config, t, held_at)[0]) - size(config, t)[2] / math.cos(tilt) - 8.0 * math.tan(tilt) if tilt else t.foot
    low = max(t.foot, under) + {"flat": 4.0, "edge": 8.0, "end": 12.5}[t.up] + 32.0 * math.sin(hold.lean)
    for v in (hold.side * (wide / 2 + np.linspace(1.0, 8.0, 4)), -hold.side * (wide / 2 + np.linspace(3.0, 10.0, 4))):
        p = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2)
        jaws.append((p @ np.array([[c, s], [-s, c]]) + (t.x, t.z), low))
    return jaws


def no_finger_in_anybody(config: Config, t: Thing | Place, hold: Hold, others: Sequence[Thing], fixed: Sequence, when: str) -> None:
    for p, low in fingers(config, t, hold):
        for o in others:
            hit = inside(config, o, p, 1.0)
            if hit.any() and np.any(top(config, o, p[hit]) > low + 2.0):
                raise NotPossible(f"{when}: a finger comes down in {o.name}")
        for f in fixed:
            d, c, s = p - (f.x, f.z), math.cos(f.yaw), math.sin(f.yaw)
            hit = np.hypot(*d.T) < f.long / 2 if f.round else (np.abs(d @ (c, s)) < f.long / 2) & (np.abs(d @ (-s, c)) < f.wide / 2)
            if hit.any() and f.foot + f.high > low:
                raise NotPossible(f"{when}: a finger comes down in {f.name}")


def reach(config: Config, hand: str, t: Thing | Place) -> float:
    """mm from this arm's pan axle."""
    x, _, z = config.arm(hand).base.to_desk((0.0, 0.0, 30.4))
    return math.hypot(t.x - x, t.z - z)


def replay(desk: Desk, moves: Sequence[Move], config: Config) -> tuple[Desk, int]:
    """Do it. Raises NotPossible with the number of the move and what is wrong with it. It ends early after a move that lets something come
    down that was leaning: nobody can say how that one lies before he has looked, and the plan is made again from there. -> the desk
    afterwards, and how many moves were made"""
    now = {t.name: t for t in desk.things}
    fixed = [*desk.fixed, *(f for f in config.desk.fixed if f not in desk.fixed)]
    for n, move in enumerate(moves, 1):
        t, to, when = now[move.thing], move.to, f"move {n}, {move.kind} {move.thing}"
        others = [o for o in now.values() if o.name != t.name]
        for o in others:
            if any(below.name == t.name for below in stands_on(config, o, [t])):
                raise NotPossible(f"{when}: {o.name} stands on it")
        if t.sure < 0.5:
            raise NotPossible(f"{when}: nobody is sure it is there")
        if move.kind not in ("hook", "shove"):
            nothing_over_it(config, t, others, when)
        there = Thing(t.kind, t.name, to.x, to.z, to.yaw, to.foot, to.up)
        if size(config, t) != size(config, there) and move.kind != "across":
            raise NotPossible(f"{when}: one hand can't turn it onto another side")
        if not 45 < reach(config, move.hand, t) < 345:
            raise NotPossible(f"{when}: {reach(config, move.hand, t):.0f} mm from the {move.hand} arm")
        if move.kind in ("hook", "shove"):
            slide(config, t, there, others, fixed, when)
        else:
            lie_in_the_way(config, there, others, fixed, when)
            giver, taker = move.hand, move.hand
            if move.kind == "across":
                taker = {"left": "right", "right": "left"}[giver]
                if config.kinds[t.kind].size[0] < 55 or "end" in (t.up, to.up):
                    raise NotPossible(f"{when}: two hands can't hold it")
            else:                                 # the same claw on it at both ends
                no_finger_in_anybody(config, there, move.hold, others, fixed, when + " set down")
            no_finger_in_anybody(config, t, move.hold, others, fixed, when + " taken")
            if not 60 < reach(config, taker, there) < 345:
                raise NotPossible(f"{when}: it goes {reach(config, taker, there):.0f} mm from the {taker} arm")
        if not carried(config, there, others):
            raise NotPossible(f"{when}: it is left in the air")
        now[t.name] = there
        for o in now.values():
            if o.foot > 1.0 and not o.tilt and not carried(config, o, [q for q in now.values() if q.name != o.name], 0.0) and carried(config, o, [t, *others], 0.0):
                raise NotPossible(f"{when}: {o.name} has nothing under it any more")
        if move.look and any(o.tilt and math.hypot(o.x - t.x, o.z - t.z) < 140 for o in others):
            break
    return replace(desk, things=tuple(now[t.name] for t in desk.things)), n if moves else 0


def nothing_over_it(config: Config, t: Thing, others: Sequence[Thing], when: str) -> None:
    """It goes straight up, so nobody may be over any of it, touching or not."""
    p = cloud(config, t)
    for o in others:
        if o.foot > float(np.median(top(config, t, p))) - 3.0 and inside(config, o, p, 3.0).any():
            raise NotPossible(f"{when}: {o.name} is over it")


def lie_in_the_way(config: Config, there: Thing, others: Sequence[Thing], fixed: Sequence, when: str) -> None:
    """Nobody may be where the block goes, or over it: it comes straight down."""
    p = cloud(config, there)
    for o in others:
        hit = inside(config, o, p, 2.0)
        if hit.any() and np.any(top(config, o, p[hit]) > there.foot + 3.0):
            raise NotPossible(f"{when}: {o.name} lies there")
    for f in fixed:
        d, c, s = p - (f.x, f.z), math.cos(f.yaw), math.sin(f.yaw)
        hit = np.hypot(*d.T) < f.long / 2 if f.round else (np.abs(d @ (c, s)) < f.long / 2) & (np.abs(d @ (-s, c)) < f.wide / 2)
        if hit.any() and f.foot + f.high > there.foot + 1.0:
            raise NotPossible(f"{when}: {f.name} stands there")


def slide(config: Config, t: Thing, there: Thing, others: Sequence[Thing], fixed: Sequence, when: str) -> None:
    """Pushed over the desk it may rub along somebody, and never goes deeper into him than it was."""
    def deep(a: Thing, o: Thing) -> int:
        return int(inside(config, o, cloud(config, a), 1.5).sum())

    level = [o for o in others if float(top(config, o)) > t.foot + 2.0]
    was = [deep(t, o) for o in level]
    for k in np.linspace(0.1, 1.0, 10):
        at = replace(t, x=t.x + k * (there.x - t.x), z=t.z + k * (there.z - t.z))
        for o, before in zip(level, was):
            if deep(at, o) > before + 4:
                raise NotPossible(f"{when}: it is pushed into {o.name}")
        for f in fixed:
            d = cloud(config, at) - (f.x, f.z)
            if f.round and np.hypot(*d.T).min() < f.long / 2 - 1.0 and f.high > 1:
                raise NotPossible(f"{when}: it is pushed into {f.name}")
