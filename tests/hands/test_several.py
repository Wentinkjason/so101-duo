"""A log by its two ends, so that it can lie flat against another one; and several logs in one grab."""
from __future__ import annotations

from dataclasses import replace
from math import hypot, inf, pi, radians

import numpy as np
import pytest

from duo.build import build
from duo.config import Config
from duo.errors import Missed, NoWay, OutOfReach
from duo.grip import Hold, by_its_ends, fingers, grip, side_by_side, thumb_down
from duo.plan.moves import Moves
from duo.shape import skin
from duo.world import Desk, Place, Thing, turned


def test_a_log_is_laid_flat_against_another_one(simulate, config: Config) -> None:
    """No finger fits between the two, so it is taken by its ends: the hand finds that out by itself when it is told where the log goes."""
    for name, x in (("right", 300.0), ("left", -20.0)):
        sim = simulate([Thing("log", "there", x, -185, pi / 2), Thing("log", "it", x + 80, -150, 1.9)])
        hand, sim.target = sim.hand(name), "it"
        to = Place(x + 26.0, -185, pi / 2)
        held = hand.pick(hand.desk.find("it"), to=to)
        assert held.grip.hold.ends and 66 < sim.body.state().jaws[name] < 84
        hand.place(to)
        hand.home()
        now = sim.world.desk()
        it, there = now.find("it"), now.find("there")
        assert hypot(it.x - to.x, it.z - to.z) < 2.5 and hypot(there.x - x, there.z + 185) < 1.0
        assert not sim.touched


def test_held_by_its_ends_the_thumb_is_no_higher_than_the_finger(config: Config) -> None:
    """Else it comes down on top of a flat log, and off it. A log on edge, a square one and a cube have no ends to hold."""
    log = config.kinds["log"]
    assert radians(10) < thumb_down(75.0) < radians(13) and thumb_down(40.0) == 0.0 and thumb_down(120.0) == inf
    assert [by_its_ends(config.kinds[kind], Thing(kind, "it", 0, -185, 0, up=up)) for kind, up in (("log", "flat"), ("log", "edge"), ("slab", "flat"), ("cube", "flat"))] == [True, False, False, False]
    for lean, good in ((-0.2, False), (0.0, False), (0.2, True)):
        g = grip(Thing("log", "it", 0.0, -185, pi / 2), log, Hold(side=1, lean=lean, ends=True), config.arm("left").base)
        finger, thumb = np.split(fingers(g.width) @ g.R[1], [len(skin("hand"))])
        assert (thumb.min() < finger.min() + 2.0) == good


def test_the_planner_takes_the_ends_when_the_sides_are_blocked(config: Config) -> None:
    def holds(*things: Thing) -> tuple[Hold, ...]:
        return Moves(Desk(things, config.desk.fixed, kinds=tuple(config.kinds.values())), config).holds("it", "right").ways

    it, beside = Thing("log", "it", 300, -185, pi / 2), [Thing("log", f"log {x}", x, -185, pi / 2) for x in (273, 327)]
    assert not holds(it)[0].ends, "by its sides as long as that can be"
    between = holds(it, *beside)
    assert between and all(h.ends for h in between)


def test_a_layer_of_three_without_gaps_is_built(simulate, config: Config) -> None:
    sim = simulate([Thing("log", f"log {k}", x, z, yaw) for k, (x, z, yaw) in enumerate(((380, -120, 1.2), (400, -60, 0.3), (210, -110, 2.0)))])
    sim.world._watchers.clear()                   # (here the hands may touch all three)
    goal = [Place(300 + 25.5 * k, -185, pi / 2, 0.0, "flat", "log", f"board {k}") for k in range(3)]
    report = build(sim.duo, goal, say=lambda line: None)
    assert report.finished, report.why
    assert any(d.move.hold.ends for d in report.moves)
    assert all(d.off < 3.0 for d in report.moves)


# ------------------------------------------------------------------ several at once
def beside_each_other(x: float, z: float, *at: float) -> list[Thing]:
    """Logs that lie flat across an arm's reach, their middles so many mm from the arm's side to the other."""
    return [Thing("log", f"log {k}", x + 2.0 * k, z - mm, 0.03 * k) for k, mm in enumerate(at)]


@pytest.mark.parametrize("logs", [beside_each_other(290, -150, 0, 38), beside_each_other(290, -140, 0, 28, 53.5)], ids=["two", "three"])
def test_several_lift_as_one(simulate, config: Config, logs: list[Thing]) -> None:
    """Squeezed from outside they close up, toward the finger, which is on the far side. Each of them lies where the hand says afterwards, flat against the
    next one."""
    sim = simulate(logs)
    sim.world._watchers.clear()                   # (here the hand may touch all of them)
    hand, to = sim.right, Place(330, -175, -0.2)
    held = hand.pick(logs, to=to)
    wide = 25.0 * len(logs)
    assert abs(sim.body.state().jaws["right"] - wide) < 5.0 and set(held.names) == {t.name for t in logs} and not hand.desk.things
    landing = hand.place(to)
    hand.home()
    now = sim.world.desk()
    for t in logs:
        it, said = now.find(t.name), hand.desk.find(t.name)
        assert hypot(it.x - said.x, it.z - said.z) < 3.0 and turned(it, to) < radians(3.0) and it.foot < 0.5
    ends = [now.find(t.name) for t in (logs[0], logs[-1])]
    assert hypot(ends[0].x - ends[1].x, ends[0].z - ends[1].z) < wide - 25.0 + 1.0, "no gap is left"
    assert hypot(landing.thing.x - to.x, landing.thing.z - to.z) < 0.01


def test_a_layer_goes_up_as_one(simulate, config: Config) -> None:
    """Three at a time, across the two below."""
    below = [Thing("log", f"below {k}", 290 + 50 * k, -170, pi / 2) for k in (-0.5, 0.5)]
    logs = [Thing("log", f"log {k}", 180 - 26 * k * 0.5, -130 - 26 * k * 0.866, -0.5236) for k in range(3)]
    sim = simulate([*below, *logs])
    sim.world._watchers.clear()
    to = Place(290, -170, 0.0, 15.0)
    sim.right.pick(logs, to=to)
    sim.right.place(to)
    sim.right.home()
    now = sim.world.desk()
    assert all(now.find(t.name).foot == pytest.approx(15.0, abs=0.7) and turned(now.find(t.name), to) < radians(4.0) for t in logs)
    assert hypot(now.find("log 1").x - to.x, now.find("log 1").z - to.z) < 3.0


def test_what_cannot_be_one_grab_is_said(simulate, config: Config) -> None:
    log, hand = config.kinds["log"], simulate().right
    a, b, c = beside_each_other(290, -140, 0, 26, 52)
    for these, why in (([a, replace(b, yaw=0.6)], "side by side"), ([a, replace(b, x=b.x + 30)], "side by side"), ([a, replace(b, foot=15.0)], "flat at one height"),
                       ([a, replace(b, up="edge")], "flat at one height"), ([a, b, replace(c, z=c.z - 12)], "push them closer")):
        with pytest.raises(NoWay, match=why):
            side_by_side(these, log)
    along = [Thing("log", f"log {k}", 262 + 26 * k, -185, pi / 2) for k in range(3)]
    with pytest.raises(OutOfReach, match="across the arm's reach"):
        hand.plan_pick(along, desk=Desk(tuple(along), config.desk.fixed, kinds=tuple(config.kinds.values())))


def test_two_of_three_are_not_three(simulate) -> None:
    """Somebody has taken one away: the jaws shut on 50 and not on 75, and the hand doesn't carry that off as if it were all of them."""
    logs = beside_each_other(290, -140, 0, 26, 52)
    sim = simulate(logs[:2])
    sim.world._watchers.clear()
    with pytest.raises(Missed):
        sim.right.pick(logs)
    assert sim.right.held is None
