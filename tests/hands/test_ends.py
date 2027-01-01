"""Both ends of a carry: what the plan takes for possible, and what the hand then finds."""
from __future__ import annotations

from dataclasses import replace
from math import cos, hypot, pi, sin

import numpy as np
import pytest

from duo.cli import _thrown
from duo.config import Config
from duo.errors import NoWay, OutOfReach
from duo.grip import Held, Hold, aimed, grip
from duo.kinematics import fk
from duo.plan.claws import LEAVING, WAYS, Memory, members
from duo.plan.ends import set_downs
from duo.plan.moves import Moves
from duo.plan.order import arrange
from duo.plan.room import desk_for
from duo.shows import house, jenga
from duo.world import Desk, Place, Thing


def nobody(config: Config, *things: Thing) -> Desk:
    return Desk(things, config.desk.fixed, kinds=tuple(config.kinds.values()))


def test_the_plan_and_the_hand_say_the_same(simulate, config: Config) -> None:
    """The long look at a move, against the hand that works out its rides. Ten logs as if somebody had thrown them, and every carry on the way to
    a tower or a house."""
    duo, looked = simulate().duo, 0
    for seed in range(100, 106):
        desk = replace(_thrown(config, seed), kinds=tuple(config.kinds.values()))
        goal = (house if seed % 2 else jenga).drawing(desk, config)
        now = Moves(desk, config)
        for move in arrange(desk, goal, config).moves:
            if move.kind in ("carry", "park"):
                hand, there, flies = duo.hand(move.hand), now.desk, True
                try:
                    job = hand.plan_pick(there.find(move.thing), hold=move.hold, desk=there, start=hand.arm.home)
                    hand.plan_place(move.to, held=job.held, desk=there.without(move.thing), start=job.ends)
                except (NoWay, OutOfReach):
                    flies = False
                assert now.route_ok(move) == flies, (seed, move)
                looked += 1
            now = now.after(move)
    assert looked > 20


@pytest.mark.parametrize(("up", "foot"), (("edge", 25.0), ("flat", 0.0), ("edge", 0.0)))
def test_what_may_be_left_there_can_be_let_go_of_there(config: Config, up: str, foot: float) -> None:
    """Of the ways to have taken a log that the quick look leaves for a place, nearly every one is good for the hand: also far out, where a wrist
    comes to the end of its range, and for a log on edge, that lies flat against the pads however the claw leaned when it took it."""
    memory, rng, log, good, bad = Memory(config), np.random.default_rng(0), config.kinds["log"], 0, []
    for _ in range(40):
        name = str(rng.choice(["left", "right"]))
        arm, way, away, yaw = config.arm(name), rng.uniform(-1, 1), rng.uniform(170, 275), float(rng.choice([0.0, pi / 2]))
        place = Place(arm.base.x + away * sin(way), 30.4 - away * cos(way), yaw, foot, up, "log", "there")
        there = Thing("log", "it", place.x, place.z, yaw, foot, up)
        spot = memory.spot(there)
        if memory.stands_there(spot):
            continue
        for k in members(memory.claws(spot, name).open[LEAVING]):
            held = Held(grip(there, log, WAYS[k], arm.base), there, log, arm.base)
            try:
                next(set_downs(arm.home, held, place, arm, desk_for(arm.base, nobody(config), config.kinds, at=place)))
                good += 1
            except (NoWay, OutOfReach) as no:
                bad.append((name, round(away), WAYS[k], str(no)))
    assert good > 300 and len(bad) < 0.02 * good, bad


def test_an_arm_that_lands_short_gets_between_two_others_as_well(simulate, config: Config) -> None:
    """One arm's blocks land 9 mm short of where it is told to go, so it is told to go 9 mm farther. Its fingers are where the block lands, and run
    into nobody there."""
    right = config.arm("right")
    short = replace(config, arms={**config.arms, "right": replace(right, landing=np.array([-1.2, -1.0, -9.1, -0.4]))})
    x, z, gap = right.base.x, -170.0, 15.0 + 17.5
    desk = nobody(config, *(Thing("log", name, x, z + by, 0.0, up="edge") for name, by in (("far", -gap), ("near", gap))), Thing("log", "it", x + 90, -110, 0.3, up="edge"))
    place, ends = Place(x, z, 0.0, 0.0, "edge", "log", "between"), {}
    for which, its in (("exact", config), ("short", short)):
        hand = simulate(desk.things, config=its, really=config).right
        take = hand.plan_pick(desk.find("it"), hold=Hold(0.0, -1, 0.0))
        ends[which] = hand.plan_place(place, held=take.held, desk=desk.without("it"), start=take.ends).rides[0].q[-1]
    exact, told = (fk(q).P[0] for q in ends.values())
    assert 9.0 < hypot(told[0] - exact[0], told[2] - exact[2]) < 11.0 and told[2] < exact[2], "farther out"
    assert aimed(take.held.claw_for(place)[0], place, short.arm("right")).P == pytest.approx(told, abs=0.1)
