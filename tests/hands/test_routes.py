"""Ways from one pose to another: clear of everything, no whip in the wrist, no nearer to anything than the careful way, and quick."""
from __future__ import annotations

from math import cos, pi, sin
from time import perf_counter

import numpy as np
import pytest

from duo.config import ArmConfig, Config
from duo.errors import NoWay, OutOfReach
from duo.grip import Grip, Held, Hold, beside, grip, roll_inside
from duo.kinematics import AXLE, fk, ik, inside
from duo.pacing import DT
from duo.plan import routes
from duo.plan.room import Room
from duo.plan.routes import Way, climb, home, line, reached, route, smooth, timed
from duo.world import Desk, Kind, Place, Solid, Thing, overlap, solid

LOG = Kind("log", (75, 25, 15))
KINDS = (LOG, Kind("cube", (40, 40, 40)), Kind("small", (30, 30, 30)))


def some_desk(rng: np.random.Generator, arm: ArmConfig, n: int) -> Desk:
    """Blocks here and there in one arm's reach, none of them touching another."""
    things: list[Thing] = []
    while len(things) < n:
        kind, away, far = KINDS[rng.integers(len(KINDS))], rng.uniform(-1.1, 1.1), rng.uniform(125, 250)
        t = Thing(kind.name, f"{kind.name} {len(things)}", arm.base.x + far * sin(away), arm.base.z + 30.4 - far * cos(away), rng.uniform(-pi, pi),
                  up=str(rng.choice(["flat", "edge"])) if kind is LOG else "flat")
        if not any(overlap(solid(kind, t), solid(next(k for k in KINDS if k.name == o.kind), o), 12.0) for o in things):
            things.append(t)
    return Desk(tuple(things), kinds=KINDS)


def jobs(config: Config, n: int, seed: int) -> list[tuple[ArmConfig, Room, Grip, Held, Grip]]:
    """A block to take, and somewhere free to put it, both within reach and with room for the claw."""
    rng, found = np.random.default_rng(seed), []
    while len(found) < n:
        arm = config.arm(["left", "right"][rng.integers(2)])
        desk = some_desk(rng, arm, 7)
        it, to = desk.things[0], some_desk(rng, arm, 1).things[0]
        kind = next(k for k in KINDS if k.name == it.kind)
        place = Place(to.x, to.z, to.yaw, up=it.up, kind=it.kind)
        others = desk.without(it.name)
        if any(overlap(solid(kind, place), s, 15.0) for s in others.solids() + [solid(kind, it)] if s):
            continue
        room = Room(others.solids(), arm.base)
        take = grip(it, kind, Hold(side=int(rng.choice([1, -1]))), arm.base)
        held = Held(take, it, kind, arm.base)
        leave = next((g for g in held.claw_for(place) if g.joints()[1] == 0 and inside(g.joints()[0], arm.low, arm.high, 0.01)[0]), None)
        down = beside(take, 6.0)
        ok = all(g is not None and g.joints()[1] == 0 and inside(g.joints()[0], arm.low, arm.high, 0.01)[0]
                 and room.below(g.P, g.R, take.width + 14)[0] == -1 for g in (take, down, leave))
        if ok:
            found.append((arm, room, down, held, leave))
    return found


def looks_right(way: Way, q0: np.ndarray, q1: np.ndarray, arm: ArmConfig) -> None:
    assert np.abs(way.q[0] - q0).max() < 1e-9 and np.abs(way.q[-1] - q1).max() < 1e-9
    assert inside(way.q, arm.low, arm.high, -1e-6).all()
    assert np.abs(np.diff(way.q, axis=0)).max() < 0.15
    turned = np.abs(np.diff(way.q[:, 4])).sum()
    assert turned - abs(q1[4] - q0[4]) < 0.05                                 # the wrist goes one way and never back
    assert np.abs(way.hand - fk(way.q).P).max() < 1e-9


def test_a_block_is_fetched_carried_and_left_without_touching_anything(config: Config) -> None:
    took = []
    for arm, room, down, held, leave in jobs(config, 40, seed=1):
        wide = held.grip.width + 14
        t = perf_counter()
        reach = route(arm.home, down, arm, room, open_mm=wide)
        carry = route(held.grip.joints()[0], leave, arm, room, held=held)
        back = home(leave.joints()[0], arm, room, open_mm=wide)
        took.append((perf_counter() - t) / 3)
        looks_right(reach, arm.home, down.joints()[0], arm)
        looks_right(carry, held.grip.joints()[0], leave.joints()[0], arm)
        looks_right(back, leave.joints()[0], arm.home, arm)
        for way, load in ((reach, None), (carry, held), (back, None)):
            fine = np.vstack([a + (b - a) * np.linspace(0, 1, 4)[:3, None] for a, b in zip(way.q, way.q[1:])])      # between the rows as well
            air = room.gaps(fine, held.grip.width if load else wide, load)
            assert air[:, :-1].min() > -1.0 and air[:, -1].min() > -0.1        # 1 mm is the room round every block
            assert way.air > 0.0 and way.seconds < 3.0
    assert np.median(took[5:]) < 0.05                                          # 50 ms a way, once everything is warm


def test_a_quick_way_is_no_nearer_to_anything_than_the_careful_one(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    careful: list[np.ndarray] = []
    real = routes._made_quick
    monkeypatch.setattr(routes, "_made_quick", lambda q, *rest: (careful.append(q), real(q, *rest))[1])
    saved = []
    for arm, room, down, held, _ in jobs(config, 25, seed=2):
        wide = held.grip.width + 14
        way = route(arm.home, down, arm, room, open_mm=wide)
        slow = Way(careful[-1], fk(careful[-1]).P, (1, way.keep[1]), 0.0, 0.0)
        saved.append(len(timed(slow, arm)) / 100 - way.seconds)
        new, old = room.gaps(way.q, wide), room.gaps(slow.q, wide)
        assert (old.min(0) - new.min(0)).max() < 0.5
        away_new, away_old = (np.linalg.norm(w.hand - w.hand[-1], axis=1) for w in (way, slow))
        for far in (10.0, 20.0, 40.0):                                         # and not at any distance from the end either, beyond what is plenty there
            least = np.minimum(old[away_old >= far].min(0), routes.LEAST + routes.ROOMY * far)
            assert (least - new[away_new >= far + 2].min(0)).max() < 1.0
    assert np.median(saved) > 0.1


def test_the_wrist_does_not_whip_where_the_claw_passes_through_level(config: Config) -> None:
    """A block taken over in the air with the claw 103 degrees out, set down with it leaning 30: every pass does this. Asked to follow a
    heading, the wrist used to turn 420 degrees here where 109 are needed."""
    arm = config.arm("left")
    start = line(np.array([[200.0, 130.0, -160.0]]), np.radians([103.0]), np.array([1.5]), arm)[0]
    q1 = line(np.array([[-60.0, 30.0, -230.0]]), np.radians([30.0]), np.array([3.4]), arm)[0]
    claw = fk(q1)
    to = Grip(claw.P[0], claw.R[0], float(claw.lean[0]), float(claw.yaw[0]), 15.0, Hold(lean=float(claw.lean[0])))
    way = route(start, to, arm, Room([], arm.base))
    looks_right(way, start, q1, arm)
    assert np.abs(np.diff(way.q[:, 4])).max() < 0.06 and way.seconds < 2.0     # no row in which it turns by more than 3 degrees


def test_home_from_anywhere(config: Config) -> None:
    rng, n = np.random.default_rng(3), 0
    while n < 150:
        arm = config.arm(["left", "right"][n % 2])
        q = rng.uniform(arm.low + 0.05, arm.high - 0.05)
        room = Room([], arm.base)
        if room.gaps(q, 20.0)[0].min() < 1.0 or fk(q).P[0, 2] > AXLE:          # not from inside the desk, its own foot, or right through itself
            continue
        way = home(q, arm, room)
        assert np.abs(way.q[0] - q).max() < 1e-9 and np.abs(way.q[-1] - arm.home).max() < 1e-9
        assert room.gaps(way.q, 20.0).min() > 0.0 and way.seconds < 3.5
        assert inside(way.q, arm.low, arm.high, 0.0).all()
        n += 1


def test_home_from_close_to_its_own_foot(config: Config) -> None:
    """Where the claw can't go straight up for long, because no lean gets it there: the loop flies no way that leaves the joints' ranges."""
    rng, n = np.random.default_rng(11), 0
    while n < 80:
        arm = config.arm(["left", "right"][n % 2])
        away, side, high, lean = rng.uniform(70, 110), rng.uniform(-1.4, 1.4), rng.uniform(5, 60), rng.uniform(0, 0.3)
        P = np.array([[away * np.sin(side), high, AXLE - away * np.cos(side)]])
        q, short = ik(P, lean, roll=rng.uniform(arm.low[4] + 0.1, arm.high[4] - 0.1))
        room = Room([], arm.base)
        if short[0] > 0 or not inside(q, arm.low, arm.high, 0.006)[0] or room.gaps(q, 20.0)[0, -1] < 1.0:
            continue
        way = home(q[0], arm, room)
        assert inside(way.q, arm.low, arm.high, 0.0).all() and np.abs(way.q[-1] - arm.home).max() < 1e-9
        n += 1


def test_home_from_nearly_home(config: Config) -> None:
    """Limp arms sag by a few degrees, or somebody brushes one: a way of only a few rows is a way, too."""
    rng = np.random.default_rng(5)
    for n in range(60):
        arm = config.arm(["left", "right"][n % 2])
        q = np.clip(arm.home + np.radians(rng.uniform(-1, 1, 5) * rng.choice([0.0, 1.0, 4.0, 8.0])), arm.low, arm.high)
        flown = timed(home(q, arm, Room([], arm.base)), arm)
        assert np.abs(flown[0] - q).max() < 1e-9 and np.abs(flown[-1] - arm.home).max() < 1e-9


def test_a_hand_that_leans_on_its_own_shoulder_still_goes_home(config: Config) -> None:
    """It may have been pushed there by hand. To stay out because of that would be no better than to scrape along."""
    arm = config.arm("left")
    room, q = Room([], arm.base), grip(Thing("cube", "it", 30.0, -35.0, 0.3), KINDS[1], Hold(), arm.base).joints()[0]
    assert room.gaps(q, 40.0)[0, :-1].min() < 0
    assert np.abs(home(q, arm, room, open_mm=40.0).q[-1] - arm.home).max() < 1e-9


def test_past_something_tall_it_turns_before_it_unfolds(config: Config) -> None:
    """A bottle 25 cm high in front of an arm, and a log on either side of it. Unfolding and turning at once led right into the bottle, at
    every height; and with the log in its jaws the hand has to be drawn in a good deal to get past."""
    arm = config.arm("left")
    bottle = Solid("the bottle", -75.0, -164.0, 0.0, 60.0, 60.0, 0.0, 250.0, True)
    for x, z, yaw in ((-189.0, -60.0, 0.17), (-170.0, -90.0, 1.4)):
        log, to = Thing("log", "it", x, z, yaw), Place(60.0, -150.0, 0.35)
        room, ends = Room([bottle], arm.base, fixed=("the bottle",)), []
        for side in (1, -1):
            take = grip(log, LOG, Hold(side=side), arm.base)
            held = Held(take, log, LOG, arm.base)
            ends += [(take, held, leave) for leave in held.claw_for(to) if all(reached(g, arm) is not None for g in (take, beside(take, 5.0), leave))]
        take, held, leave = ends[0]
        ways = (route(arm.home, beside(take, 5.0), arm, room, open_mm=40.0), None), (route(reached(take, arm), leave, arm, room, held=held), held)
        for way, load in ways:
            assert room.gaps(way.q, 40.0 if load is None else 25.0, load)[:, 0].min() > 0.0 and way.seconds < 3.0


def test_straight_up_near_the_arm_bends_no_joint_too_far(config: Config) -> None:
    """Within 13 cm of the pan axle the wrist soon comes to the end of its range. Drawn in there, as it is far out, the hand jumped 5 cm
    toward the arm from one row to the next, and the wrist was told to go 30 degrees farther than it can."""
    rng, aside = np.random.default_rng(8), []
    for n in range(200):
        arm, far, way = config.arm(["left", "right"][n % 2]), rng.uniform(70, 135), rng.uniform(-1.2, 1.2)
        q, short = ik(np.array([[far * sin(way), rng.uniform(4, 90), AXLE - far * cos(way)]]), rng.choice([0.0, 0.2]), yaw=rng.uniform(-pi, pi))
        q[:, 4] = roll_inside(q[:, 4], arm)
        if short[0] or not inside(q, arm.low, arm.high)[0]:
            continue
        up = climb(q[0], 50.0, arm)
        P = fk(up).P
        assert np.abs(np.diff(up, axis=0)).max() < routes.JUMPS
        assert inside(up, arm.low, arm.high, 0.0).all() and P[-1, 1] - P[0, 1] == pytest.approx(50.0, abs=0.1)
        aside.append(np.linalg.norm(np.diff(P[:, [0, 2]], axis=0), axis=1).max())
    assert len(aside) > 50 and max(aside) < 8.0


def test_straight_up_ends_where_the_arm_gets_no_further(config: Config) -> None:
    """A claw behind its own foot stands there in a way that `ik` doesn't know. What came back was a leap of half a turn."""
    arm = config.arm("right")
    behind = np.radians([-23.0, -81.0, -65.0, -58.0, 301.0])
    up = climb(behind, 50.0, arm)
    assert len(up) >= 2 and np.array_equal(up[0], behind)
    assert inside(up, arm.low, arm.high, 0.0).all() and np.abs(np.diff(up, axis=0)).max() < routes.JUMPS


def test_a_way_that_leaves_a_joints_range_is_no_way(config: Config) -> None:
    """Nobody else looks before the loop, and the loop can only refuse the ride, with the arm already out."""
    arm = config.arm("left")
    there = arm.home + np.array([0.5, 1.2, -0.9, 0.6, 0.0])
    bent = np.linspace(arm.home, there, 30)
    bent[15, 3] = arm.high[3] + 0.1
    with pytest.raises(NoWay, match="inside its range"):
        routes._first_clear(iter([(bent, 1, 1)]), arm, Room([], arm.base), 20.0, None, (0.0, 0.0), None)
    hangs = np.linspace(there + [0, 0, 0, arm.high[3] + 0.1 - there[3], 0], arm.home, 60)
    assert len(routes._first_clear(iter([(hangs, 1, 1)]), arm, Room([], arm.base), 20.0, None, (0.0, 0.0), None).q)      # it may come in from there


def test_who_is_in_the_way_is_named(config: Config) -> None:
    arm = config.arm("left")
    it, wall = Thing("log", "it", 0, -190, 0.0, up="edge"), Thing("log", "wall", 0, -190 - 15 - 6, 0.0, up="edge")
    room = Room([solid(LOG, wall)], arm.base)
    with pytest.raises(NoWay) as no:
        route(arm.home, beside(grip(it, LOG, Hold(side=-1), arm.base), 6.0), arm, room, open_mm=30.0)
    assert no.value.blockers == {"wall"}
    with pytest.raises(OutOfReach) as far:
        route(arm.home, grip(Thing("log", "it", 0, -420, 0.0), LOG, Hold(), arm.base), arm, room)
    assert far.value.short > 20
    with pytest.raises(OutOfReach):
        line(np.array([[0.0, 30.0, -420.0]]), np.zeros(1), np.full(1, 3.2), arm)


def test_nothing_to_gain_gives_back_what_came_in(config: Config) -> None:
    speed = config.arm("left").speed
    q = np.linspace([0, -0.5, 0.5, 0.2, 2.0], [0.4, -0.2, 0.3, 0.6, 2.4], 60)
    never = smooth(q, lambda rows: np.zeros(len(rows), bool), speed, keep=(1, 1))
    assert np.abs(never - q).max() < 1e-6
    corner = np.vstack([q, np.linspace(q[-1], [0.4, 0.3, -0.3, 1.0, 2.9], 60)[1:]])
    short = smooth(corner, lambda rows: np.ones(len(rows), bool), speed)
    assert np.abs(short[[0, -1]] - corner[[0, -1]]).max() < 1e-9
    assert routes._length(short, speed)[-1] <= routes._length(corner, speed)[-1] + 1e-9


def test_a_way_with_nothing_at_either_end_goes_on_the_clock(config: Config) -> None:
    """Only a few rows, and nothing taken or left: so nothing says that it should be gentle anywhere."""
    arm = config.arm("left")
    q = np.linspace(arm.home + [0.3, 0.4, -0.3, 0.2, 0.0], arm.home, 10)
    flown = timed(Way(q, fk(q).P, (1, 1), 20.0, 0.0), arm)
    assert np.allclose(flown[0], q[0]) and np.allclose(flown[-1], q[-1]) and len(flown) * DT < 0.8
