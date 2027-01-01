"""The safety behaviour that has to survive, one test for each line of docs/DESIGN.md, 4.5 and 4.6, that the loop is answerable for."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from duo import kinematics
from duo.bus import Bus
from duo.config import COUNTS_PER_RAD, MARGIN, Config
from duo.errors import NotSafe, Stopped
from duo.guard import StopFlag
from duo.motion import DT, Gate, LocalBody, Loop, Ride, Until
from duo.sim.arms import Truth
from duo.world import Desk, Solid

from .conftest import Arms, block, claw
from .test_bus import IDS, PretendLine

POST = Desk(fixed=(Solid("post", 30, -150, 0, 30, 30, 0, 200),))


# ------------------------------------------------------------------ the reflex
@pytest.mark.parametrize("share", [0.25, 0.5, 1.0])
def test_it_stops_on_touch(config: Config, arms, share: float) -> None:
    """Sideways into a post: it stops within a few ticks, holds right there, and doesn't push on."""
    a, arm = arms(POST), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, -90, 60, -160)))
    touched = []
    a.world.every(DT, lambda w: touched.append(any("post" in pair for pair in w.touching())))
    outcome = a.body.wait(a.fly("left", claw(arm, 120, 60, -160), share=share))[0]
    assert outcome.why == "bump" and outcome.joint == "pan"
    assert sum(touched) < 14                      # felt and answered within a seventh of a second of the first contact
    a.ticks(50)
    still = a.loop.state().q["left"]
    a.ticks(50)
    assert np.degrees(np.abs(a.loop.state().q["left"] - still)).max() < 0.1 and np.degrees(np.abs(still - outcome.q)).max() < 3


@pytest.mark.parametrize("share", [0.0, 0.3, 1.0])
def test_somebody_who_pulls_the_arm_along_is_felt(config: Config, arms, share: float) -> None:
    """A joint may run ahead of its plan for a moment when it is fast (pilot.RUNS_ON). But a hand that takes the arm by its claw and pulls it
    the way it is going anyway, or away from where it stands, gets it stopped as well."""
    a, arm = arms(), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, -110, 90, -170)))
    hand, pulled = a.world.model.body("left hand").id, []

    def pull(world) -> None:
        if a.loop.state().q["left"][0] > np.radians(-25) or share == 0.0:
            world.data.xfrc_applied[hand, 0] = 18.0                            # newtons to the right, as it flies
            pulled.append(world.t)

    a.world.every(0.001, pull)
    there = claw(arm, 130, 90, -170) if share else claw(arm, -110, 90.5, -170)
    outcome = a.body.wait(a.fly("left", there, share=share or 1.0))[0]
    assert outcome.why == "bump" and outcome.joint == "pan" and a.world.t - pulled[0] < 0.4


def test_two_hands_of_one_group_stop_together(config: Config, arms) -> None:
    for group, why in (("pass", "stopped"), ("", "done")):
        a = arms(POST)
        a.body.wait(a.fly("left", claw(config.arm("left"), -90, 60, -160)))
        bumps = a.fly("left", claw(config.arm("left"), 120, 60, -160), share=0.5, group=group)
        other = a.fly("right", claw(config.arm("right"), 400, 90, -150), config.arm("right").home, share=0.5, group=group)
        later = a.fly("right", claw(config.arm("right"), 340, 90, -150), share=0.5, group=group)
        outcomes = a.body.wait(bumps, other, later)
        assert [o.why for o in outcomes] == ["bump", why, why]


def test_no_false_alarm_over_the_whole_desk(config: Config, arms) -> None:
    """Honest motion at full speed, here and there with nothing in the way: the reflex stays quiet on every leg."""
    rng = np.random.default_rng(5)
    for name in ("left", "right"):
        a, arm = arms(), config.arm(name)
        spots = [claw(arm, arm.base.x + reach * np.sin(to), high, 30 - reach * np.cos(to), lean=lean)
                 for reach, to, high, lean in zip(rng.uniform(150, 250, 12), rng.uniform(-1.1, 1.1, 12), rng.uniform(60, 120, 12), rng.uniform(0.15, 0.5, 12))]
        outcomes = a.body.wait(*[a.fly(name, spot) for spot in spots], a.fly(name, arm.home))
        assert {o.why for o in outcomes} == {"done"}
        assert np.degrees(max(o.worst.max() for o in outcomes)) < 2.0


def test_late_ticks_are_not_touches(config: Config, arms) -> None:
    """One tick in thirty comes 20 ms late and the joints run on without us. Nobody flinches."""
    a, arm = arms(truth=Truth(gap=1 / 30), seed=3), config.arm("left")
    outcomes = a.body.wait(*[a.fly("left", q) for q in (claw(arm, -90, 60, -160), arm.home) * 3])
    assert {o.why for o in outcomes} == {"done"} and sum(o.late for o in outcomes) > 10


@pytest.mark.parametrize(("late", "every"), [(0.012, 25), (0.012, 2), (0.02, 1), (0.04, 10)])
def test_late_ticks_dont_dull_the_reflex(config: Config, arms, late: float, every: int) -> None:
    """An arm is pushed against a post while answers get lost on the wire, now and then or all the time. It lets go of the post
    about as fast as with none lost, which takes 0.09 s: there is no moment in which it doesn't feel."""
    a, arm = arms(POST), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, -90, 60, -160)))
    pushed = []
    a.world.every(0.001, lambda w: pushed.append(any("post" in pair for pair in w.touching())))
    ticket = a.fly("left", claw(arm, 120, 60, -160), share=0.5)
    for n in range(300):
        if a.loop.outcome(ticket) is not None:
            break
        a.loop.tick()
        if n % every == 0:
            a.world.step(late)
    assert a.loop.outcome(ticket).why == "bump" and 0.05 < sum(pushed) * 0.001 < 0.14


@pytest.mark.parametrize("stall", [0.06, 0.2])
def test_after_a_stall_it_sets_off_from_standing(config: Config, arms, stall: float) -> None:
    """The computer looks away at full speed. The joints have come to a stand by the time it looks again, so the ride goes on from
    there and comes back up to speed as at a start: no joint is thrown after a plan that has run ahead."""
    a, arm = arms(), config.arm("left")
    ticket = a.fly("left", claw(arm, -150, 80, -130), claw(arm, 150, 80, -130))
    a.ticks(150)
    flight, motors, speeds = a.loop.pilots["left"].flight, a.world.motors["left"], []
    row = flight.row
    a.world.step(stall)
    a.world.every(0.001, lambda w: speeds.append(np.abs(w.data.qvel[motors.speed[:5]])))
    a.loop.tick()
    assert flight.row - row < 5 and flight.rate < 0.1
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "done" and outcome.late == 1 and np.degrees(outcome.worst).max() < 3.5
    assert (np.max(speeds, 0) / arm.speed).max() < 1.05


def test_a_sleeping_wrist_is_waited_for_and_woken(config: Config, arms) -> None:
    """The wrist servo doesn't wake up when the others set off: that isn't a touch. Time stands still for this arm until it does."""
    a, arm = arms(), config.arm("left")
    motors = a.world.motors["left"]
    motors.on[3] = False                          # folded up, the friction in its gears holds it where it is
    ticket = a.fly("left", claw(arm, 40, 70, -190))
    a.ticks(295)
    assert a.loop.outcome(ticket) is None
    asked = np.array(a.goals[-180:])[:, 3]
    assert np.ptp(asked) > 80                     # it has been asked both ways
    row = a.loop.pilots["left"].flight.row
    a.ticks(20)
    assert a.loop.pilots["left"].flight.row - row < 1.5
    motors.on[3] = True
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "done" and outcome.waited > 2 and not a.loop.pilots["left"].slept


def test_a_wrist_that_has_woken_up_feels_again(config: Config, arms) -> None:
    """It slept at the start, woke up, and is caught a moment later by something that gives way slowly."""
    a, arm = arms(), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, 40, 90, -190, lean=0.1)))
    motors = a.world.motors["left"]
    motors.on[3] = False
    ticket = a.fly("left", claw(arm, 40, 90, -190, lean=0.9), share=0.2)
    a.ticks(60)
    motors.on[3] = True
    a.ticks(35)
    assert a.loop.outcome(ticket) is None and abs(a.loop.pilots["left"].plan[3] - a.loop.state().q["left"][3]) < 0.03
    a.world.model.dof_damping[motors.speed[3]] = 12.0      # from now on it turns at a tenth of its speed, however hard it pushes
    began = a.world.t
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "bump" and outcome.joint == "wrist" and a.world.t - began < 0.3


def test_an_arm_nobody_has_calibrated_doesnt_sink(config: Config, arms) -> None:
    """Its lag weights know nothing of its own weight, so it sags a little. That alone never makes a goal follow it down."""
    bare = replace(config, arms={n: replace(a, lag=a.lag * [0, 1, 1, 0, 0, 0, 1, 1]) for n, a in config.arms.items()})
    a = Arms(bare, truth=Truth())
    a.world.motors["left"].weights[:] += 2.2 * config.arm("left").lag * [0, 0, 0, 1, 1, 1, 0, 0]
    a.body.wait(a.fly("left", claw(config.arm("left"), 0, 80, -240), share=0.5))
    a.loop.pilots["left"].stand()
    a.loop.pilots["left"].loose[:] = True         # as after somebody has pushed it
    a.ticks(60)
    was, meant = a.loop.state().q["left"], a.loop.pilots["left"].rest.copy()
    assert 1 < np.degrees(np.abs(was - meant)).max() < 2
    a.ticks(200)
    assert np.degrees(np.abs(a.loop.state().q["left"] - was)).max() < 0.2


def test_an_arm_pushed_past_its_end_flies_on_from_there(config: Config, arms) -> None:
    """The pan is pushed 5 degrees farther than its range goes. What comes next begins where the arm is to stand, and the arm is still on its way
    there: that is no reason to refuse it, over and over."""
    a, arm = arms(), config.arm("left")
    over = claw(arm, 0, 120, -170)
    a.body.wait(a.fly("left", np.r_[arm.low[0] + 0.1, over[1:]]))
    a.world.data.qpos[a.world.motors["left"].at[0]] = arm.low[0] - np.radians(5)
    a.ticks(1)
    a.loop.pilots["left"].stand()                 # as at the end of a ride on which it was touched
    rest = a.loop.state().rest["left"]
    a.body.wait(a.body.ride("left", Ride(np.repeat(rest[None], 2, 0), feel=None, tol=np.full(5, 1.0))))
    outcome, = a.body.wait(a.fly("left", over))
    assert outcome.why == "done", outcome


def test_waking_one_arm_doesnt_trouble_the_other(config: Config, arms) -> None:
    """Switching six motors on takes 15 ms on a real wire, in the middle of the other arm's ride."""
    a, arm = arms(awake=False), config.arm("left")
    a.body.wake("left")
    a.ticks(40)
    ticket = a.fly("left", claw(arm, -150, 80, -130), claw(arm, 150, 80, -130))
    a.ticks(150)
    switch = a.bus.torque
    a.bus.torque = lambda *how: (a.world.step(0.015), switch(*how))[1]
    a.body.wake("right")
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "done" and outcome.late == 1 and np.degrees(outcome.worst).max() < 2


@pytest.mark.parametrize("name", ["left", "right"])
def test_a_wrist_that_is_held_fast_is_a_touch(config: Config, arms, name: str) -> None:
    """It doesn't turn at all either, like one that sleeps. But it pushes."""
    a, arm = arms(), config.arm(name)
    a.body.wait(a.fly(name, claw(arm, arm.base.x + 40, 90, -190, lean=0.2)))
    ticket = a.fly(name, claw(arm, arm.base.x + 40, 90, -190, lean=0.9), share=0.5)
    a.ticks(25)
    world, wrist = a.world, a.world.motors[name].speed[3]
    world.model.dof_damping[wrist] = 1000         # somebody has it in a firm grip
    began = world.t
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "bump" and outcome.joint == "wrist" and world.t - began < 0.25


def test_it_gives_up_on_a_joint_that_never_comes(config: Config, arms) -> None:
    a, arm = arms(), config.arm("left")
    ticket = a.fly("left", claw(arm, 40, 70, -190), feel=None)
    a.ticks(30)
    a.world.motors["left"].on[1] = False
    outcome = a.body.wait(ticket)[0]
    assert outcome.why == "stuck" and outcome.joint == "lift" and 25 < outcome.waited < 27


def test_without_the_reflex_a_falling_joint_still_ends_the_ride(config: Config, arms) -> None:
    """Pushing on purpose, a joint may be a good way off its plan, but never this far: time stands still before that."""
    a, arm = arms(), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, 0, 90, -230)))
    a.ticks(40)
    a.world.motors["left"].on[1] = False
    outcome = a.body.wait(a.fly("left", arm.home, feel=None, share=0.5))[0]
    assert outcome.why == "bump" and outcome.joint == "lift" and outcome.seconds < 1.5


def test_time_slows_down_for_a_slow_joint(config: Config, arms) -> None:
    """The pan follows at a third of its speed. The hand gets there late, but on its way, and not by a short cut."""
    a, arm = arms(), config.arm("left")
    slow = a.world.motors["left"]
    slow.weights[0, 1] += 0.35
    off = []
    a.world.every(DT, lambda w: off.append(np.abs(a.loop.pilots["left"].plan - a.loop.pilots["left"].at)))
    path = (claw(arm, -150, 80, -130), claw(arm, 150, 80, -130))
    outcome = a.body.wait(*[a.fly("left", q, feel=None) for q in path])[1]
    assert outcome.why == "done" and outcome.waited > 0.5
    assert np.degrees(np.max(off)) < 11.4


# ------------------------------------------------------------------ what the servos are told
def test_no_goal_ever_leaves_a_range(config: Config, arms) -> None:
    """Whatever the lag model, the slow correction or a nudge would add."""
    a, left = arms(truth=Truth(zero_off={"left": (0.02, -0.03, 0.04, 0.05, -0.05)})), config.arm("left")
    edge = np.array([left.low[0] + 0.01, left.high[1] - 0.3, left.low[2] + 0.5, 0.5, left.high[4] - 0.01])
    a.body.wait(a.fly("left", edge, feel=3.0), a.body.jaws("left", 200.0), a.body.jaws("left", 0.0, squeeze=1.0), a.fly("left", left.home, feel=3.0))
    goals = np.array(a.goals)
    for arm, k in ((left, 0), (config.arm("right"), 6)):
        joints = (goals[:, k:k + 5] - arm.zero) / COUNTS_PER_RAD
        sent = ~np.isnan(goals[:, k])
        assert (joints[sent] >= arm.low - 1e-9).all() and (joints[sent] <= arm.high + 1e-9).all()
        assert (goals[sent, k + 5] >= arm.jaws.low).all() and (goals[sent, k + 5] <= arm.jaws.high).all()


def test_nothing_jumps_at_a_start(config: Config, arms) -> None:
    a = arms(awake=False)
    a.ticks(20)
    assert np.isnan(np.array(a.goals)).all()      # a limp arm is told nothing
    before = a.bus.read()
    a.body.wake("left")
    a.ticks(40)
    first = next(goal for goal in a.goals if not np.isnan(goal).any(where=np.r_[True] .repeat(12)) or np.isfinite(goal[:6]).all())
    assert np.abs(first[:6] - before[:6]).max() < 20 and np.isnan(first[6:]).all()      # where it is, plus what it will hang by
    assert np.abs(a.bus.read() - before)[:6].max() <= 3
    assert a.bus.powered().tolist() == [True] * 6 + [False] * 6


def test_a_joint_outside_its_range_stays_there_until_it_has_a_ride(config: Config, arms, tmp_path) -> None:
    """A limp arm lies on its stops, a little outside its range. Waking up, or waiting under a stop, is no reason to move: only a ride
    takes the joint back in, and gently."""
    flag = StopFlag(tmp_path)
    flag.up("a test")
    a, arm = arms(awake=False, stop=flag), config.arm("left")
    a.world.put("left", arm.home + [0, 0, arm.high[2] - arm.home[2] + 0.05, 0, 0])
    a.body.wake("left")
    places = []
    a.world.every(DT, lambda w: places.append(w.joints("left")[0][2]))
    a.ticks(100)
    flag.down()
    a.ticks(50)
    assert min(places) > arm.high[2] + 0.04
    here = a.loop.state().q["left"] + [0, 0, 0.0045, 0, 0]      # (the reading flickers by a count or two)
    a.body.wait(a.body.ride("left", Ride(np.linspace(here, arm.home, 60))))
    a.ticks(40)
    assert places[-1] < arm.high[2] and np.abs(np.diff(places)).max() < 0.006      # a third of a degree a tick at most


def test_a_ride_may_begin_where_a_joint_hangs(config: Config, arms) -> None:
    """Five degrees outside its range, and a ride asked for at once, from where the arm is."""
    a, arm = arms(awake=False), config.arm("left")
    hangs = arm.home + [0, 0, arm.high[2] - arm.home[2] + np.radians(5), 0, 0]
    a.world.put("left", hangs)
    a.body.wake("left")
    a.loop.tick()
    assert a.body.wait(a.fly("left", claw(arm, 40, 80, -190), share=0.6))[0].why == "done"


# ------------------------------------------------------------------ how it ends, and what the next start finds
def test_motors_go_off_only_when_folded(config: Config, arms) -> None:
    a = arms()
    a.body.wait(a.fly("left", claw(config.arm("left"), 40, 70, -190)))
    with pytest.raises(NotSafe, match="isn't folded up"):
        a.body.limp("left")
    assert a.bus.powered().all()
    a.body.wait(a.fly("left", config.arm("left").home, tol=np.full(5, 0.01)))
    a.loop.pilots["left"].held_at = config.arm("left").jaws.to_counts(15.0)
    with pytest.raises(NotSafe, match="left jaws hold something"):
        a.body.limp("left")
    a.loop.pilots["left"].held_at = None
    a.body.limp("left")
    assert a.bus.powered().tolist() == [False] * 6 + [True] * 6 and not a.loop.state().awake["left"]


def test_a_block_is_still_held_after_a_restart(config: Config, arms) -> None:
    """The program dies with a log in the jaws, out over the desk. The next one goes on squeezing and holding, and can go on flying."""
    a, arm = arms(block(config, "log", -60, -190, up="edge")), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, -60, 75, -198), claw(arm, -60, 20, -198), jaws=40.0, share=0.5))
    a.body.wait(a.body.jaws("left", 5.0, squeeze=1.0, until=Until("held", 8.0)))
    a.body.wait(a.fly("left", claw(arm, -60, 75, -198), share=0.5))
    told, was = a.bus.goals()[5], a.loop.state().q["left"]
    a.world.step(0.5)                             # nobody flies any more; the servos hold what they were told last
    again = LocalBody(Loop(a.bus, config))
    assert again.state().awake == {"left": True, "right": True}
    for _ in range(100):
        again.loop.tick()
    assert a.bus.goals()[5] == told and 13 < again.state().jaws["left"] < 17 and again.state().jaws_goal["left"] < 5
    assert np.degrees(np.abs(again.state().q["left"] - was)).max() < 0.5
    there = np.linspace(again.state().q["left"], claw(arm, 40, 90, -190), 200)
    assert again.wait(again.ride("left", Ride(there, until=Until("lost", 10.0))))[0].why == "done"
    assert a.world.desk().find("it").foot > 50


def test_limp_arms_hold_nothing(config: Config, arms) -> None:
    """After the power was off nothing is assumed about the jaws: what the servo was told once doesn't count."""
    a = arms(awake=False)
    a.bus.write(np.r_[[np.nan] * 5, 1450, [np.nan] * 6])
    a.world.step(0.3)
    a.body.wake("left")
    assert a.loop.state().jaws_goal["left"] == pytest.approx(a.loop.state().jaws["left"], abs=0.5)


def test_one_dead_servo_stops_both_arms_and_is_named(config: Config, arms, tmp_path) -> None:
    """One servo switches off for overload in mid air, and says so with every answer. The arm comes down on that joint; all the others
    hold, of both arms. Nothing begins again until a person has taken the flag down, and not then either if it still complains."""
    flag = StopFlag(tmp_path)
    a, left = arms(stop=flag), config.arm("left")
    tickets = [a.fly("left", claw(left, 0, 60, -230), share=0.6), a.fly("right", claw(config.arm("right"), 340, 90, -190), share=0.3)]
    a.ticks(170)                                  # by now it is well out over the desk
    above = a.loop.state().q["left"][1]
    assert above > -0.1 and a.loop.outcome(tickets[0]) is None
    a.bus.faults[2] = "overload"
    with pytest.raises(Stopped, match=r"servo 2 \(the left arm's lift\) reports: overload"):
        a.body.wait(*tickets)
    a.ticks(30)
    held = a.loop.state().q
    a.ticks(150)
    state = a.loop.state()
    assert state.q["left"][1] - above > 0.1       # down it went
    assert np.degrees(np.abs(state.q["left"] - held["left"]))[[0, 2, 3, 4]].max() < 1 > np.degrees(np.abs(state.q["right"] - held["right"])).max()
    assert state.health[2].fault == "overload" and {h.fault for id, h in state.health.items() if id != 2} == {""}
    for _ in range(2):
        assert "servo 2 (the left arm's lift)" in flag.why()
        with pytest.raises(Stopped, match="servo 2"):
            a.fly("right", config.arm("right").home)
        flag.down()
        a.ticks(6)


def test_a_standing_arm_notices_a_joint_that_falls(config: Config, arms, tmp_path) -> None:
    """It stands out over the desk and flies nothing, and a servo lets go without a word. Somebody is told which; the joint's goal
    goes down with it; and when the servo comes back the joint isn't thrown up again through whatever is over it by then."""
    flag = StopFlag(tmp_path)
    a, arm = arms(stop=flag), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, 40, 90, -200)))
    a.ticks(50)
    motors, before, gaps, speeds = a.world.motors["left"], a.loop.state().q["left"], [], []
    a.world.every(DT, lambda w: gaps.append(abs(motors.goal[1] - motors.q[1])))
    motors.on[1] = False
    a.ticks(60)
    assert a.loop.stopped == flag.why() and "servo 2 (the left arm's lift) has left its place" in flag.why()
    a.ticks(60)
    fallen = a.loop.state().q["left"]
    assert fallen[1] - before[1] > 0.3 and np.degrees(np.abs(fallen - before))[[0, 2, 3, 4]].max() < 1
    assert np.degrees(max(gaps[40:])) < 3.5
    a.world.every(0.001, lambda w: speeds.append(abs(w.data.qvel[motors.speed[1]])))
    motors.on[1] = True
    a.ticks(60)
    assert np.degrees(max(speeds)) < 30 and a.loop.state().q["left"][1] - fallen[1] > -0.05
    with pytest.raises(Stopped, match="has left its place"):
        a.fly("left", a.loop.state().q["left"])


def test_complaints_in_the_answers_count(config: Config, tmp_path) -> None:
    """Over the real bus and a pretend line: every position comes with the servo's complaints. One bad answer is nothing; a servo that
    goes on is believed after five. Jaws that push too hard only hold something, and a limp arm's servo stops nobody."""
    line, flag = PretendLine(), StopFlag(tmp_path)
    loop = Loop(Bus(IDS, line=line), config, stop=flag)
    loop.bus.nap = lambda seconds: None
    loop.wake("left")
    line.status.update({6: 1 << 5 | 1 << 3, 9: 1 << 2, 3: 1 << 1})      # jaws that squeeze; a limp arm's; a goal past the servo's own limit
    line.status[2] = 1 << 5
    for _ in range(4):
        loop.round()
    line.status[2] = 0
    for _ in range(80):
        loop.round()
    assert not loop.stopped and not flag.is_up()
    assert loop.health[6].fault == "too much current, overload" and loop.health[9].fault == "overheated" and not loop.health[3].fault
    line.status[2] = 1 << 5
    for _ in range(5):
        loop.round()
    assert loop.stopped == "servo 2 (the left arm's lift) reports: overload" and flag.is_up()


# ------------------------------------------------------------------ stop
@pytest.mark.parametrize("phase", range(5))
def test_the_stop_flag_holds_both_arms(config: Config, arms, tmp_path, phase: int) -> None:
    """Put up at full speed, at every moment between two looks at it. Within 50 ms nothing is flown any more, no hand goes further than
    6 cm, and half a second later both stand still, motors on. Nothing new begins while it is up."""
    flag = StopFlag(tmp_path)
    a, left, right = arms(stop=flag), config.arm("left"), config.arm("right")
    tickets = [a.fly("left", claw(left, -150, 80, -130), claw(left, 150, 80, -130)), a.fly("right", claw(right, 340, 90, -190), right.home)]
    a.ticks(150 + phase)
    hands, since = [], a.world.t
    a.world.every(0.005, lambda w: hands.append([kinematics.fk(w.joints(arm)[0]).P[0] for arm in ("left", "right")]))
    flag.up("a test")
    while a.loop.state().flying != {"left": "", "right": ""}:
        a.loop.tick()
    assert a.world.t - since < 0.055
    a.ticks(60)
    way = np.linalg.norm(np.array(hands) - hands[0], axis=2)
    assert 15 < way[:, 0].max() < 60 and way[:, 1].max() < 60
    assert np.linalg.norm(np.ptp(np.array(hands)[-20:], axis=0), axis=1).max() < 1
    assert a.bus.powered().all()                  # holding, not limp
    for ask in (lambda: a.body.wait(*tickets), lambda: a.fly("left", left.home)):
        with pytest.raises(Stopped, match="a test"):
            ask()
    flag.down()
    a.ticks(6)
    assert a.body.wait(a.fly("left", left.home, share=0.5))[0].why == "done"


def test_when_nobody_flies_on_the_hand_goes_no_further_than_6_cm(config: Config, arms) -> None:
    """The process that flies the arms is gone at full speed. What its servos were told last is all that still moves them."""
    a, arm = arms(), config.arm("left")
    a.fly("left", claw(arm, -150, 80, -130), claw(arm, 150, 80, -130))
    a.ticks(150)
    hand = []
    a.world.every(0.005, lambda w: hand.append(kinematics.fk(w.joints("left")[0]).P[0]))
    a.world.step(0.6)
    assert 20 < np.linalg.norm(np.array(hand) - hand[0], axis=1).max() < 60
    assert np.linalg.norm(np.ptp(hand[-20:], axis=0)) < 1 and a.bus.powered().all()


@pytest.mark.parametrize("moment", [8, 12, 20])
def test_jaws_on_their_way_shut_stop_with_the_arm(config: Config, arms, moment: int) -> None:
    """A stop comes while the jaws close at full squeeze on nothing yet. Whatever is between them, they don't get to it."""
    a = arms()
    a.body.wait(a.body.jaws("left", 50.0))
    a.body.jaws("left", 0.0, squeeze=1.0)
    a.ticks(moment)
    width = a.loop.state().jaws["left"]
    a.body.hold()
    a.ticks(80)
    assert a.loop.state().jaws["left"] > width - 1 and a.loop.state().jaws_goal["left"] > width - 1
    assert abs(a.bus.health(6).load) < 0.05


def test_jaws_stop_even_when_their_ride_is_over(config: Config, arms) -> None:
    """The ride ends on its last row, where the jaws were told to shut; they are still on their way when the stop comes."""
    a, arm = arms(), config.arm("left")
    a.body.wait(a.body.jaws("left", 50.0))
    outcome = a.body.wait(a.body.ride("left", Ride(np.tile(arm.home, (10, 1)), jaws=0.0, squeeze=1.0)))[0]
    assert outcome.why == "done" and a.loop.state().flying["left"] == ""
    a.body.hold()
    a.ticks(80)
    assert a.loop.state().jaws["left"] > 30


def test_a_stop_drops_nothing(config: Config, arms) -> None:
    """A log in the jaws, out over the desk, and a reading that flickers by a count or two as real ones do. At whatever moment the
    stop comes, they go on squeezing."""
    a, arm, rng = arms(block(config, "log", -60, -190, up="edge")), config.arm("left"), np.random.default_rng(2)
    read = a.bus.read
    a.bus.read = lambda: read() + np.r_[np.zeros(5), rng.integers(-1, 2), np.zeros(6)]
    a.body.wait(a.fly("left", claw(arm, -60, 75, -198), claw(arm, -60, 20, -198), jaws=40.0, share=0.5))
    a.body.wait(a.body.jaws("left", 5.0, squeeze=1.0, until=Until("held", 8.0)))
    told = a.bus.goals()[5]
    for n in range(8):
        a.fly("left", claw(arm, -60, 75 if n % 2 == 0 else 60, -198), share=0.4)
        a.ticks(23 + n)
        a.body.hold()
        assert a.goals[-1][5] == told
    a.ticks(50)
    assert a.world.desk().find("it").foot > 30 and 13 < a.loop.state().jaws["left"] < 17


# ------------------------------------------------------------------ all of it at once
@pytest.mark.parametrize("seed", range(3))
def test_whatever_it_is_asked_in_whatever_order(config: Config, arms, seed: int) -> None:
    """Rides, jaws, gates that open and gates that never do, holds, motors on and off, a post in the way, late ticks: every ride
    comes to an end, the arms stay awake or folded, and no goal is ever out of range or a jump."""
    rng = np.random.default_rng(seed)
    a = arms(POST, Truth(gap=0.02), seed=seed)
    given, places, sent = [], [], a.bus.write
    a.goals.clear()
    a.bus.write = lambda goal: (places.append([a.world.t, *a.bus.read()]), sent(goal))[1]
    for n in range(32):
        name = ("left", "right")[rng.integers(2)]
        arm, what = config.arm(name), rng.random()
        try:
            if what < 0.55:
                to = arm.home if rng.random() < 0.3 else claw(arm, arm.base.x + rng.uniform(-120, 120), rng.uniform(60, 110), rng.uniform(-200, -150), lean=0.3)
                gates = (Gate(int(rng.integers(0, 15)), f"ride of {rng.integers(32)}", held=bool(rng.random() < 0.3)),) if rng.random() < 0.15 else ()
                given.append(a.fly(name, to, share=rng.uniform(0.4, 1), gates=gates, name=f"ride of {n}", group="g" if rng.random() < 0.5 else ""))
            elif what < 0.75:
                given.append(a.body.jaws(name, rng.uniform(0, 60), squeeze=rng.uniform(0, 1), until=Until("held", 5.0) if rng.random() < 0.5 else None))
            elif what < 0.8:
                a.body.hold()
            elif what < 0.9:
                a.body.limp(name)
            else:
                a.body.wake(name)
        except (NotSafe, ValueError, AssertionError):
            pass                                  # asked for something it may refuse, or for a place out of reach
        a.ticks(int(rng.integers(1, 90)))
    for _ in range(4000):
        if all(a.loop.outcome(ticket) is not None for ticket in given):
            break
        a.loop.tick()
    assert len(given) > 12 and all(a.loop.outcome(ticket) is not None for ticket in given)
    goals, places = np.array(a.goals), np.array(places)
    took = np.maximum(np.diff(places[:, 0], prepend=0), DT)[:, None]
    for arm, k in ((config.arm("left"), 0), (config.arm("right"), 6)):
        joints, at = ((x[:, k:k + 5] - arm.zero) / COUNTS_PER_RAD for x in (goals, places[:, 1:]))
        told = ~np.isnan(joints[:, 0])
        spare = (MARGIN + 1) / COUNTS_PER_RAD      # an arm that was limp lies on its stops, and holds there when it wakes up
        assert (joints[told] >= arm.low - spare).all() and (joints[told] <= arm.high + spare).all()
        first = told & ~np.r_[False, told[:-1]]
        assert np.degrees(np.abs(joints - at)[first]).max(initial=0) < 2      # an arm that wakes up is told to be where it is
        step, ahead = np.abs(np.diff(joints, axis=0, prepend=np.nan)), np.abs(joints - at)
        jumps = told[:, None] & (step > 1.5 * took * arm.speed + np.radians(1.0))
        assert np.degrees(ahead[jumps]).max(initial=0) < 2.5      # a goal only ever leaps back to where the joint is: that is a stop
