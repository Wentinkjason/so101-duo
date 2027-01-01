"""One hand in the simulator: it takes things and puts them where they should go, and tells the truth when it doesn't."""
from __future__ import annotations

import re
from dataclasses import replace
from math import cos, hypot, pi, radians, sin

import numpy as np
import pytest

from duo.config import Config
from duo.errors import Bumped, Dropped, Missed, NotSeen, NoWay, OutOfReach
from duo.grip import Hold
from duo.kinematics import fk, ik
from duo.motion import Outcome, Ride
from duo.plan.routes import climb
from duo.shape import lowest_tips
from duo.world import Desk, Place, Solid, Thing, same_way_up, turned

from .conftest import is_free, some_things, somewhere

KINDS = ("log", "log", "log", "cube", "small", "tall", "slab", "round")


def moves(simulate, config: Config, n: int, seed: int) -> tuple[list[float], list[float]]:
    """n blocks picked up somewhere and put down somewhere else, by either hand. -> how far off each landed (mm), and by how much it is
    turned (rad). Whatever else goes wrong fails right here."""
    rng, off, turn = np.random.default_rng(seed), [], []
    while len(off) < n:
        sim = simulate(some_things(rng, config, 6, KINDS))
        for _ in range(8):
            desk = sim.see()
            thing, hand = desk.things[rng.integers(6)], sim.hand(["left", "right"][rng.integers(2)])
            kind = config.kinds[thing.kind]
            x, z = somewhere(rng, hand.arm)
            place = Place(x, z, rng.uniform(-pi, pi), up=thing.up, kind=thing.kind)
            if not is_free(place, desk.things, config, 14.0):
                continue
            sim.target = thing.name
            try:
                hand.pick(thing)
            except (NoWay, OutOfReach):                                       # this hand doesn't get there: nothing has moved
                continue
            try:
                landing = hand.place(place)
            except (NoWay, OutOfReach):
                hand.place(Place(thing.x, thing.z, thing.yaw, up=thing.up, kind=thing.kind))
                continue
            it = sim.world.desk().find(thing.name)
            assert same_way_up(it, place, kind) and hand.held is None
            assert hypot(landing.thing.x - place.x, landing.thing.z - place.z) < 0.01
            off.append(hypot(it.x - place.x, it.z - place.z))
            turn.append(turned(it, place, kind))
            assert not sim.touched
    return off, turn


def test_blocks_go_where_they_should(simulate, config: Config) -> None:
    off, turn = moves(simulate, config, 6, seed=1)
    assert max(off) < 2.0 and np.median(off) < 0.7
    assert max(turn) < radians(3.0)


def test_it_says_so_when_there_is_nothing_there(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", -60, -190, 0.3)])
    hand = sim.left
    with pytest.raises(Missed):
        hand.pick(Thing("log", "a ghost", 40, -200, 1.0))
    state = sim.body.state()
    assert hand.held is None and state.jaws["left"] > 25
    assert 25 < fk(state.q["left"]).P[0, 1] < 60                              # just above it, ready to look again
    sim.target = "log 1"
    hand.pick(sim.world.desk().find("log 1"))
    assert hand.held.name == "log 1" and not sim.touched
    with pytest.raises(NotSeen):
        sim.right.pick(Thing("log", "perhaps a log", 300, -200, 0, sure=0.3))


def test_it_builds_up_close_to_its_foot_and_gets_home(simulate, config: Config) -> None:
    """A cube onto a cube 11 cm from the pan axle. Over it the wrist comes to the end of its range before the hand is clear of it, and the
    ride up, or the one home, used to be refused with the arm standing there."""
    for it, below in ((Thing("small", "it", 181, -91, 1.62), Thing("cube", "below", 376, -26, -1.18)),
                      (Thing("small", "it", 183, -104, -1.33), Thing("cube", "below", 386, -19, 1.38)),
                      (Thing("cube", "it", 229, -122, 2.36), Thing("cube", "below", 363, -54, -0.04))):
        sim = simulate([it, below])
        sim.target, to = "it", Place(below.x, below.z, below.yaw, 40.0, "flat", it.kind)
        sim.right.pick(it, to=to)
        sim.right.place(to)
        sim.right.home()
        now = sim.world.desk()
        assert hypot(now.find("it").x - to.x, now.find("it").z - to.z) < 2.5 and now.find("it").foot == pytest.approx(40.0, abs=1.0)
        assert hypot(now.find("below").x - below.x, now.find("below").z - below.z) < 1.0 and not sim.touched
        assert np.abs(sim.right.q - sim.right.arm.home).max() < radians(2.0)


def test_it_puts_a_block_back_after_a_bump(simulate, config: Config) -> None:
    """A shelf that nobody has told the hand about hangs over the way: the block would pass below it, the hand doesn't."""
    sim = simulate([Thing("log", "log 1", -130, -150, 0.3)], fixed=[Solid("a shelf", -30, -200, 0.0, 20, 120, 90, 60)])
    hand = sim.left
    hand.pick(hand.desk.find("log 1"))
    with pytest.raises(Bumped) as bump:
        hand.place(Place(80, -170, 0.5))
    assert bump.value.arm == "left" and hand.held is None
    sim.body.wait(sim.body.jaws("left", 40.0))
    it = sim.world.desk().find("log 1")
    assert hypot(it.x + 130, it.z + 150) < 8.0 and it.foot < 1.0 and it.up == "flat"
    assert hand.desk.find("log 1").x == pytest.approx(-130)


def test_touched_again_on_the_way_back_it_keeps_the_block(simulate) -> None:
    """Whoever touched it is still there: it stays where it is, its jaws shut, and doesn't say that the log is back."""
    for force, seconds in (((0, 20, 0), 0.25), ((-15, 0, 0), 1.5)):
        sim = simulate([Thing("log", "log 1", -130, -150, 0.3)])
        sim.left.pick(sim.left.desk.find("log 1"))
        sim.somebody_touches("left", "carry", 0.7, force, seconds, lets_go=False)
        with pytest.raises(Bumped) as bump:
            sim.left.place(Place(95, -165, 0.5))
        back = "took it back" in str(bump.value)
        it = sim.world.desk().find("log 1")
        assert back == (hypot(it.x + 130, it.z + 150) < 8.0 and it.foot < 1.0) == (sim.left.held is None), force
        assert back or sim.left.squeezes and not sim.left.desk.things


def test_it_takes_a_block_back_only_from_right_over_its_place(simulate) -> None:
    """From anywhere else nobody has looked up a way there, and a tower may stand in it."""
    sim = simulate([Thing("log", "log 1", -130, -150, 0.3)])
    sim.left.pick(sim.left.desk.find("log 1"))
    job = sim.left.plan_place(Place(-60, -210, 0.5))
    way = job.rides[0].q
    sim.left.follow(way[:len(way) // 2 + 1:8], job.held.grip.width, squeeze=0.5)
    sim.somebody_touches("left", "carry", 0.5, (0, 20, 0))
    with pytest.raises(Bumped, match="and holds it"):
        sim.left.place(Place(95, -165, 0.5))
    assert sim.left.held.name == "log 1" and sim.left.squeezes


def test_an_arm_that_was_pushed_while_it_stood_is_no_mistake(simulate) -> None:
    """Between the thought and the ride somebody has moved it. Nobody flies on then, and it is said. Putting things right begins wherever it is."""
    sim = simulate([Thing("log", "log 1", -130, -150, 0.3)])
    sim.left.follow(np.array([sim.left.q, sim.left.q + [0.5, 0.3, -0.3, 0.0, 0.0]]))
    job = sim.left.plan_pick(sim.left.desk.find("log 1"))
    p = sim.body.loop.pilots["left"]
    sim.world.data.qpos[sim.world.motors["left"].at[2]] += 0.2
    sim.body.loop.tick()
    p.stand()
    with pytest.raises(Bumped, match="somebody has pushed the left arm while it stood"):
        sim.left.fly(job)
    assert not any(sim.body.state().flying.values())
    sim.left.follow(np.array([job.rides[0].q[0], sim.left.arm.home]))
    assert np.abs(sim.left.q - sim.left.arm.home).max() < radians(3)


def test_it_says_so_when_a_bump_knocked_the_block_out_of_its_jaws(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", -130, -150, 0.3)], fixed=[Solid("a wall", -30, -200, 0.0, 20, 120, 0, 150)])
    sim.left.pick(sim.left.desk.find("log 1"))
    with pytest.raises((Dropped, Bumped)) as what:
        sim.left.place(Place(80, -170, 0.5))
    lost = sim.world.desk().find("log 1").foot < -10 or hypot(sim.world.desk().find("log 1").x + 130, sim.world.desk().find("log 1").z + 150) > 15
    assert isinstance(what.value, Dropped) == lost and sim.left.held is None


def test_it_notices_when_a_block_is_gone_on_the_way(simulate, config: Config) -> None:
    sim = simulate([Thing("small", "small 1", -100, -170, 0.3)])
    hand = sim.left
    hand.pick(hand.desk.find("small 1"))
    job = hand.plan_place(Place(70, -190, 0.0, kind="small"))
    tickets = hand.fly(job)
    for _ in range(40):
        sim.body.loop.tick()
    joint = sim.world.model.joint(int(sim.world.model.body("small 1").jntadr[0]))
    sim.world.data.qpos[joint.qposadr[0]] += 0.5                              # somebody takes it out of the jaws
    with pytest.raises(Dropped):
        hand.done(job, sim.body.wait(*tickets))
    assert hand.held is None


def test_the_next_job_is_thought_out_while_this_one_flies(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", -60, -190, 0.3), Thing("log", "log 2", 30, -210, 1.2)])
    hand, desk = sim.left, sim.left.desk
    first = hand.plan_pick(desk.find("log 1"))
    later = desk.without("log 1")
    second = hand.plan_place(Place(-120, -120, 0.0), held=first.held, desk=later, start=first.ends)
    later = later.__class__((*later.things, Thing("log", "log 1", -120, -120, 0.0)), later.fixed, kinds=later.kinds)
    third = hand.plan_pick(desk.find("log 2"), desk=later, start=second.ends)
    began = sim.world.t
    tickets = [hand.fly(job) for job in (first, second, third)]
    for job, some in zip((first, second, third), tickets):
        hand.done(job, sim.body.wait(*some))
    assert hand.held.name == "log 2"
    assert sim.world.t - began < first.seconds + second.seconds + third.seconds + 0.6
    it = sim.world.desk().find("log 1")
    assert hypot(it.x + 120, it.z + 120) < 2.0


def test_it_goes_home_and_refuses_to_with_something_in_the_jaws(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", -60, -190, 0.3)])
    sim.target = "log 1"
    sim.left.pick(sim.left.desk.find("log 1"))
    with pytest.raises(ValueError):
        sim.left.home()
    with pytest.raises(OutOfReach):
        sim.left.place(Place(-220, -120, 0.0))                                # over the edge of the desk
    sim.left.place(Place(-60, -150, 0.3))
    sim.left.home()
    assert np.abs(sim.left.q - config.arm("left").home).max() < radians(1.0) and not sim.touched


def test_both_know_the_same_desk_and_where_the_other_one_is(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", -60, -190, 0.3)])
    sim.left.pick(sim.left.desk.find("log 1"))
    assert not sim.right.desk.things
    boxes = sim.left.shape()
    claw = config.arm("left").base.to_desk(fk(sim.left.q).P[0])
    assert any(hypot(b.x - claw[0], b.z - claw[2]) < 40 and b.foot < claw[1] + 10 for b in boxes)
    assert any("left arm's hand" in name for name in sim.right.room().names)


def test_what_one_hand_holds_is_in_the_other_ones_way(simulate) -> None:
    """A log held by its end sticks out 60 mm, 20 mm over the desk: the other hand doesn't come down on it. Lying there it is gone round."""
    logs = [Thing("log", "log 1", 120, -200, 0.0, up="edge"), Thing("log", "log 2", 176, -200, pi / 2, up="edge")]
    sim = simulate(logs)
    sim.left.pick(logs[0], hold=Hold(along=-23.5))
    with pytest.raises(NoWay) as no:
        sim.right.pick(logs[1])
    assert "what the left arm holds" in no.value.blockers


def test_nothing_is_pushed_over_the_edge_of_the_desk(simulate) -> None:
    log = Thing("log", "log 1", -205, -50, 0.0)
    sim = simulate([log])
    with pytest.raises(OutOfReach, match="over the edge"):
        sim.left.shove(log, Place(-255, -50, 0.0))
    assert sim.duo.desk.find("log 1") == log and np.abs(sim.left.q - sim.left.arm.home).max() < radians(1.0)


def test_a_log_is_drawn_out_of_a_row(simulate, config: Config) -> None:
    """Three logs on edge, side by side without a gap: no finger fits between them. One behind its far end draws the middle one out."""
    logs = [Thing("log", f"log {k}", -60 + 15.3 * k, -200, pi / 2, up="edge") for k in range(3)]
    sim = simulate(logs)
    with pytest.raises(NoWay):
        sim.left.pick(logs[1])
    believed = sim.left.hook(logs[1], 45.0)
    row = sim.world.desk().things
    assert believed.z == pytest.approx(-155) and believed.x == pytest.approx(logs[1].x)
    assert abs(row[1].z + 155) < 6.0 and abs(row[1].x - logs[1].x) < 4.0 and row[1].up == "edge"
    assert all(hypot(row[k].x - logs[k].x, row[k].z - logs[k].z) < 4.0 for k in (0, 2))
    assert {b for _, b in sim.touched} <= {"log 1", "log 0", "log 2"} and sim.duo.desk.find("log 1").z == pytest.approx(-155)


def test_a_log_is_shoved_aside(simulate, config: Config) -> None:
    for what, way in (("by its side", 0.0), ("by its end", pi / 2)):
        log = Thing("log", "log 1", -60, -190, pi / 2)
        sim = simulate([log])
        to = Place(log.x + 40 * cos(way), log.z + 40 * sin(way), log.yaw)
        sim.left.shove(log, to)
        it = sim.world.desk().find("log 1")
        assert hypot(it.x - to.x, it.z - to.z) < 8.0, what
        assert sim.left.held is None and 25 < fk(sim.left.q).P[0, 1] < 80       # off it, and up


def beside_a_tower(simulate, config: Config, z: float, tower_z: float, high: float):
    """The left hand low over the desk at this z, and behind it a tower `high` mm high that the eyes take for one of 30."""
    tower, arm = Solid("tower", -4.0, tower_z, 0.0, 30.0, 30.0, 0.0, high), config.arm("left")
    low = ik(arm.base.to_arm(np.array([[-3.0, 24.0, z]])), 0.0, roll=arm.home[4] - pi / 2)[0][0]
    sim = simulate([], fixed=[tower])
    sim.duo.desk = replace(sim.duo.desk, fixed=(*config.desk.fixed, replace(tower, high=30.0)))
    sim.left.follow(np.vstack([sim.left.q, climb(low, 130.0, arm)[::-1]]))
    assert np.abs(sim.left.q - low).max() < radians(2) and not sim.touched
    return sim


def test_home_past_a_tower_that_nobody_knows_is_so_tall(simulate, config: Config) -> None:
    """Folding would swing the hand right into it: so it goes up first."""
    sim = beside_a_tower(simulate, config, -110.0, -172.0, 95.0)
    sim.left.home()
    assert not sim.touched and np.abs(sim.left.q - sim.left.arm.home).max() < radians(3)


def test_after_a_bump_it_backs_off_a_little_and_says_where_it_was(simulate, config: Config) -> None:
    """This one is so tall that no way home helps: the hand ends a few cm from it, however fast it came; and the words say where it was."""
    sim = beside_a_tower(simulate, config, -97.0, -197.0, 180.0)
    with pytest.raises(Bumped) as bump:
        sim.left.home()
    assert {b for _, b in sim.touched} == {"tower"} and "on the way home. The hand was at x" in str(bump.value)
    x, z, high = (float(n) for n in re.findall(r"x (-?\d+), z (-?\d+), (-?\d+) mm", str(bump.value))[0])
    assert 15 < np.linalg.norm(sim.left.arm.base.to_desk(fk(sim.left.q).P[0]) - (x, high, z)) < 75


OTHERS_LAG = np.array([[0.000397, 0.021967, 0.00664, 0, 0, 0, 0.001368, 0.012901],
                       [0.001614, 0.012142, 0.007002, -0.010889, -0.011194, -0.004505, 0.000846, 0.01276],
                       [0.00121, 0.013293, 0.007878, -0.00325, -0.010298, -0.00709, 0.000948, 0.012497],
                       [0.001207, 0.022009, 0.002636, -0.000454, -0.000891, -0.004591, 0.001138, 0.012824],
                       [0.000615, 0.029598, 0.0043, 0, 0, 0, 0.001571, 0.012921]])
"""how a real right arm trails, measured after it had flown with the left one's numbers"""


def test_home_with_the_other_arms_numbers_is_no_bump(simulate, config: Config, monkeypatch) -> None:
    """Three ways home in one night ended with "met something with its wrist", and nothing was there: with numbers that weren't its own, the wrist
    was up to four degrees ahead of its plan at full speed. That is no touch (pilot.RUNS_ON)."""
    right = config.arm("right")
    really = replace(config, arms={**config.arms, "right": replace(right, lag=OTHERS_LAG)})
    over = ik(right.base.to_arm(np.array([[230.0, 60.0, -170.0]])), 0.2, roll=right.home[4])[0][0]
    for rule in (True, False):
        sim = simulate([], really=really)
        sim.right.follow(np.array([sim.right.q, over]))
        if rule:
            sim.right.home()
            assert np.abs(sim.right.q - right.home).max() < radians(3)
        else:
            monkeypatch.setattr("duo.pilot.RUNS_ON", 0.0)
            with pytest.raises(Bumped, match="ahead of its plan"):
                sim.right.home()


def test_a_joint_that_ran_ahead_of_its_plan_has_met_nothing(simulate, config: Config) -> None:
    """What a real arm did at the end of a fast way home: its wrist was two degrees further than it should have been."""
    hand = simulate([]).left
    way = np.array([hand.arm.home - [0, 0, 0, radians(1.5 * k), 0] for k in range(-20, 1)])      # the wrist goes on closing
    for off, words in ((-2.2, "2.2 degrees ahead of its plan"), (2.2, "met something with its wrist")):
        o = Outcome("bump", 20, 21, "wrist", way[-1] + [0, 0, 0, radians(off), 0], 0.0, np.zeros(5), 1.0, 0.0, 0)
        assert words in str(hand.bumped(o, "on the way home", Ride(way)))


def test_the_jaws_open_only_where_there_is_room(simulate) -> None:
    """A log is set down close beside a tall block, and that is taken next. The jaws have to open wider for it, but not while the hand is still down
    between the two: the thumb would swing into it."""
    log, tall = Thing("log", "log 5", 330, -170, 0.3, up="edge"), Thing("tall", "tall 1", 390.35, -63.8, -0.092, up="end")
    sim = simulate([log, tall])
    sim.target = "log 5"
    sim.right.pick(log)
    sim.right.place(Place(438.6, -72.6, 1.4, up="edge"))
    sim.target = ""
    job = sim.right.plan_pick(tall)
    jaws = np.broadcast_to(job.rides[0].jaws, len(job.rides[0].q))
    assert jaws[0] == pytest.approx(25.0, abs=2.0) and jaws[-1] > 40.0
    sim.body.wait(*sim.right.fly(replace(job, rides=job.rides[:1])))
    assert not sim.touched


def test_out_of_the_wheel_and_back_into_it(simulate, config: Config) -> None:
    """A cube in a pocket of the wheel lies inside what the wheel is to everybody else: 30 mm high all round. A hand that takes it, or brings it
    back, may go in there, down to the pocket's floor and no lower. One that wants a log right beside the wheel may not."""
    wheel = Solid("wheel", 142.0, -171.0, 0.0, 205.0, 205.0, 0.0, 29.8, round=True, holds=True)
    cube, log = Thing("cube", "cube 1", 180.4, -114.8, -0.47, 13.0), Thing("log", "log 1", 142.0, -60.0, 0.0)
    hand = simulate([]).right
    hand.desk = Desk((cube, log), (*config.desk.fixed, wheel), kinds=tuple(config.kinds.values()))
    pick = hand.plan_pick(cube)
    back = hand.plan_place(Place(180.4, -114.8, -0.47, 13.0), held=pick.held, start=pick.ends, desk=hand.desk.without("cube 1"))
    for job in (pick, back):
        for ride in job.rides:
            claw = fk(ride.q)
            tips = hand.arm.base.to_desk((claw.R @ lowest_tips(30.0).T).transpose(0, 2, 1) + claw.P[:, None])
            over_it = np.hypot(tips[..., 0] - 142.0, tips[..., 2] + 171.0) < 102.5
            assert tips[..., 1][over_it].min() > 13.0
    with pytest.raises((NoWay, OutOfReach)):
        hand.plan_pick(log, hold=Hold(0.0, -1))                               # its finger would have to come down in the wheel


def test_nobody_reaches_into_what_is_fenced_off(simulate, config: Config) -> None:
    """Somebody's tower, fenced off in duo.toml. The log on top of it is inside the fence, and a hand that is told to take it doesn't."""
    top, fence = Thing("log", "log 1", 300.0, -180.0, 0.3, 60.0), Solid("her tower", 300.0, -180.0, 0.0, 100.0, 100.0, 0.0, 90.0)
    fenced = replace(config, desk=replace(config.desk, fixed=(*config.desk.fixed, fence)))
    desk = Desk((top,), kinds=tuple(config.kinds.values()))
    assert simulate(config=config).right.plan_pick(top, desk=replace(desk, fixed=config.desk.fixed))
    with pytest.raises((NoWay, OutOfReach)):
        simulate(config=fenced).right.plan_pick(top, desk=replace(desk, fixed=fenced.desk.fixed))
