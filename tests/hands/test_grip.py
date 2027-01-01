"""How a block sits in the fingers: geometry, checked against the published meshes and against itself."""
from __future__ import annotations

from math import cos, pi, radians, sin

import numpy as np
import pytest

from duo import grip as g
from duo.config import Config
from duo.grip import Grip, Held, Hold, beside, fingers, grip, low_for, room_to_open
from duo.kinematics import Base, fk, inside
from duo.shape import skin
from duo.world import Kind, Place, Thing, height, outline

LOG, CUBE, SMALL = Kind("log", (75, 25, 15)), Kind("cube", (40, 40, 40)), Kind("small", (30, 30, 30))
TALL, SLAB, ROUND = Kind("tall", (60, 30, 30)), Kind("slab", (50, 50, 15)), Kind("round", (40, 40, 30), round=True)
CROOKED_BASE = Base(x=288.5, z=-4.0, y=2.4, turn=radians(3.0), tip_x=radians(0.8), tip_z=radians(-0.6))


def some_grips(config: Config, n: int, seed: int = 0) -> list[tuple[Thing, Kind, Grip, Base]]:
    """Blocks here and there, held this way and that, every one of them within reach."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < n:
        kind, up = [(LOG, "flat"), (LOG, "edge"), (CUBE, "flat"), (SMALL, "flat"), (ROUND, "flat")][rng.integers(5)]
        arm = config.arm(["left", "right"][rng.integers(2)])
        base = [arm.base, CROOKED_BASE][rng.integers(2)]
        away, far = rng.uniform(-1.2, 1.2), rng.uniform(150, 260)
        thing = Thing(kind.name, "it", base.x + far * sin(away), base.z + 30.4 - far * cos(away), rng.uniform(-pi, pi), up=up,
                      foot=float(rng.choice([0.0, 25.0])))
        hold = Hold(along=rng.choice([0.0, 16.0, -16.0]) if kind is LOG else 0.0, side=int(rng.choice([1, -1])), lean=rng.uniform(0, 0.3))
        got = grip(thing, kind, hold, base)
        q, short = got.joints()
        if short == 0 and inside(q, arm.low, arm.high)[0]:
            found.append((thing, kind, got, base))
    return found


def test_the_joints_put_the_claw_where_the_grip_says(config: Config) -> None:
    for _, _, got, _ in some_grips(config, 200):
        claw = fk(got.joints()[0])
        assert np.abs(claw.P[0] - got.P).max() < 0.01 and np.abs(claw.R[0] - got.R).max() < 1e-4
        assert abs(claw.lean[0] - got.lean) < 1e-6


def test_the_tips_are_as_low_as_asked_and_the_finger_is_beside_the_block(config: Config) -> None:
    for thing, kind, got, base in some_grips(config, 100, seed=1):
        claw = base.to_desk(got.P + fingers(got.width) @ got.R.T)
        assert claw[:, 1].min() - thing.foot == pytest.approx(got.hold.low, abs=0.02)
        across = np.array([-sin(thing.yaw), cos(thing.yaw)]) * got.hold.side
        finger = base.to_desk(got.P + skin("hand") @ got.R.T)
        beside_it = finger[(finger[:, 1] > thing.foot) & (finger[:, 1] < thing.foot + height(kind, thing.up))]
        off = (beside_it[:, [0, 2]] - (thing.x, thing.z)) @ across - outline(kind, thing.up)[1] / 2
        assert off.min() == pytest.approx(g.TOUCH, abs=0.15)


def test_beside_goes_to_the_fingers_side() -> None:
    at = grip(Thing("log", "a", -60, -190, 0.0), LOG, Hold(side=1), Base())
    assert np.allclose(beside(at, 7.0).P - at.P, (0, 0, 7), atol=1e-6)      # the finger is a quarter turn on from the log: toward the arm


@pytest.mark.parametrize("kind", [LOG, CUBE, SMALL, SLAB, ROUND])
def test_a_block_is_put_down_exactly_where_it_should_be(kind: Kind) -> None:
    rng = np.random.default_rng(2)
    # an arm that stands 1 degree crooked and comes round the other way is 2 degrees off, and five joints can only take out a part of it
    for base, level in ((Base(y=2.4), 0.05), (CROOKED_BASE, 2.05)):
        for up in ("flat", "edge") if kind is LOG else ("flat",):
            thing = Thing(kind.name, "it", base.x - 40, base.z - 180, 0.4, up=up)
            held = Held(grip(thing, kind, Hold(), base), thing, kind, base)
            for _ in range(5):
                place = Place(base.x + rng.uniform(-80, 80), base.z - rng.uniform(120, 220), rng.uniform(-pi, pi), rng.choice([0, 25.0]), up, kind.name)
                ways = held.claw_for(place)
                assert sum(abs(w.lean) < 0.1 for w in ways) == {"log": 2, "cube": 4, "small": 4, "slab": 4, "round": 24}[kind.name]
                for way in ways:
                    there = held.where(way.P, way.R)
                    assert np.hypot(there.x - place.x, there.z - place.z) < 0.3 and abs(there.foot - place.foot) < 0.3
                    assert height(kind, there.up) == height(kind, up) and there.tilt < radians(level)
                    if kind is not ROUND and abs(way.lean) < 0.5:                  # a level claw can only point where the arm points
                        turn = pi if kind is LOG else pi / 2
                        assert abs((there.yaw - place.yaw + turn / 2) % turn - turn / 2) < radians(level)


def test_end_for_end_is_the_same_hold_from_the_other_side() -> None:
    thing = Thing("log", "it", -60, -190, 0.2)
    held = Held(grip(thing, LOG, Hold(along=16.0, side=1), Base()), thing, LOG, Base())
    holds = {(round(w.hold.along), w.hold.side) for w in held.claw_for(Place(-20, -200, 1.0))}
    assert holds == {(16, 1), (-16, -1)}


def test_a_leaned_hold_only_fits_where_the_arm_can_lean_the_same_way() -> None:
    """Taken with the claw leaning out along the log. Where the log lies the same way to the arm it can be put down so; where it lies
    across, the claw would have to lean sideways."""
    thing = Thing("log", "it", 0.0, -230, pi / 2)
    held = Held(grip(thing, LOG, Hold(lean=0.25), Base()), thing, LOG, Base())
    assert [round(w.lean, 2) for w in held.claw_for(Place(0.0, -200, pi / 2))] == [0.25, -0.25]
    assert held.claw_for(Place(0.0, -200, 0.0)) == []


def test_a_tall_block_ends_up_on_the_fingers_steps() -> None:
    thing = Thing("tall", "it", 0.0, -180, 0.0, up="end")
    held = Held(grip(thing, TALL, Hold(), Base()), thing, TALL, Base())
    there = held.where(held.grip.P, held.grip.R)
    assert radians(4.7) < there.tilt < radians(8.0)
    assert sin(there.tilt_to) * held.grip.hold.side > 0.99                    # its top goes to the finger's side


def test_the_block_can_be_described_however_it_is_turned() -> None:
    rng = np.random.default_rng(3)
    for _ in range(200):
        thing = Thing("log", "it", 5, -150, rng.uniform(-pi / 2, pi / 2), 30.0, str(rng.choice(["flat", "edge", "end"])), 1.0,
                      rng.uniform(0.05, 0.6), rng.uniform(-pi, pi))
        body, middle = g._pose(thing, LOG)
        again = g._thing(body, middle, LOG, "it")
        assert np.abs(np.abs(g._pose(again, LOG)[0].T @ body) - np.eye(3)).max() < 1e-6      # the same but for end for end
        assert np.allclose(g._pose(again, LOG)[1], middle)


def test_numbers_people_build_with() -> None:
    assert room_to_open(LOG, "edge") == pytest.approx(26, abs=1) and room_to_open(LOG, "edge", snug=True) == pytest.approx(21, abs=1)
    assert low_for(15) == 4.0 and min(low_for(h) for h in (25, 30, 40, 60)) >= 6.4 and low_for(15, on_desk=False) < 4.0
    assert g.ease(Kind("slab", (50, 50, 15), squeeze=0.38)) == 0.38
