"""motion.Loop over simulated servos: rides, gates, jaws, and the order in which things happen."""
from __future__ import annotations

import numpy as np
import pytest

from duo import kinematics
from duo.config import COUNTS_PER_RAD, Config
from duo.errors import NotSafe, Stopped
from duo.motion import DT, Gate, Ride, Until, pace

from .conftest import block, claw


# ------------------------------------------------------------------ flying
def test_a_ride_ends_where_it_should_and_stays_on_its_path(config: Config, arms) -> None:
    for name in ("left", "right"):
        a, arm = arms(), config.arm(name)
        x = arm.base.x
        there, back = claw(arm, x + 60, 60, -190), arm.home
        out, home = a.body.wait(a.fly(name, there), a.fly(name, back))
        for outcome in (out, home):
            assert outcome.why == "done" and outcome.row == outcome.rows - 1 and outcome.waited == 0 and outcome.late == 0
            assert np.degrees(outcome.worst).max() < 1.5
        a.ticks(40)
        assert np.degrees(np.abs(a.loop.state().q[name] - back)).max() < 0.2


def test_twelve_servos_fly_two_rides_with_gates(config: Config, arms) -> None:
    """One message that reads all twelve and one that writes them in every tick, with both hands in the air and one waiting for the
    other at two gates. (Time only passes here when the loop naps. That it keeps up 100 a second on a real clock: test_driver.)"""
    a, left, right = arms(), config.arm("left"), config.arm("right")
    reads, rows = [], []
    read = a.bus.read
    a.bus.read = lambda: (reads.append(a.world.t), read())[1]
    a.goals.clear()
    a.world.every(DT, lambda w: rows.append([p.flight.row if p.flight else np.nan for p in a.loop.pilots.values()]))
    near = claw(left, 110, 80, -190)
    one = a.fly("left", near, left.home, name="give")
    two = a.fly("right", claw(right, 180, 80, -190), name="take", gates=(Gate(0, "give", 20), Gate(60, "give", 200)))
    first, second = a.body.wait(one, two)
    assert first.why == second.why == "done"
    rows = np.array(rows)
    held = rows[rows[:, 0] <= 200, 1]
    assert np.nanmax(held) <= 60                  # not past its gate while the other one wasn't past its own
    assert np.isnan(rows[rows[:, 0] <= 20][:, 1]).all()      # and not even begun while its first one was shut
    assert np.degrees(second.worst).max() < 1.5
    assert len(a.goals) == len(reads) == round((reads[-1] - reads[0]) / DT) + 1
    assert all(np.isfinite(goal).all() and goal.shape == (12,) for goal in a.goals)


def test_it_slows_down_for_a_gate_and_stands_on_its_row(config: Config, arms) -> None:
    """Without asking a joint for more push than it has: a hand at full speed can't stop at once."""
    a, arm = arms(), config.arm("left")
    ticket = a.fly("left", claw(arm, -80, 70, -180), name="comes", gates=(Gate(70, "never given"),))
    plans, rows = [], []
    for _ in range(200):
        a.loop.tick()
        pilot = a.loop.pilots["left"]
        plans.append(pilot.plan.copy())
        rows.append(pilot.flight.row)
    assert a.loop.outcome(ticket) is None and rows[-1] == pytest.approx(70, abs=0.01) and max(rows) <= 70
    pushed = np.abs(np.diff(plans, 2, axis=0)) / DT**2 / arm.push
    assert pushed.max() < 1.3
    a.fly("right", config.arm("right").home + [0.1, 0.1, 0, 0, 0], name="never given")      # now somebody is
    assert a.body.wait(ticket)[0].why == "done"


def test_the_giver_opens_only_when_the_taker_has_it(config: Config, arms) -> None:
    held, missed = (block(config, "log", x, -190, up="edge") for x in (-60, -200))
    for desk, why in ((held, "done"), (missed, "stopped")):
        a = arms(desk)
        down = claw(config.arm("left"), -60, 20, -198)
        a.body.wait(a.fly("left", claw(config.arm("left"), -60, 75, -198), down, jaws=40.0, share=0.5))
        close = a.body.jaws("left", 5.0, squeeze=1.0, until=Until("held", 8.0), name="close")
        opens = a.body.jaws("right", 45.0, gates=(Gate(0, "close", held=True),), name="open")
        outcome = a.body.wait(opens)[0]
        assert outcome.why == why, a.body.wait(close)
        assert (a.loop.state().jaws["right"] > 40) is (why == "done")


def test_one_ride_flows_into_the_next(config: Config, arms) -> None:
    """A path cut in two is flown like the whole one: no stop, no extra tick between the halves."""
    arm = config.arm("left")
    path = pace(np.linspace(arm.home, claw(arm, 70, 70, -190), 150), arm.speed, arm.push)
    plans = []
    for cut in (None, len(path) // 2):
        a = arms()
        rides = [Ride(path)] if cut is None else [Ride(path[:cut + 1]), Ride(path[cut:])]
        tickets = [a.body.ride("left", ride) for ride in rides]
        seen = []
        while a.loop.outcome(tickets[-1]) is None:
            a.loop.tick()
            seen.append(a.loop.pilots["left"].plan.copy())
        plans.append(np.array(seen))
    assert plans[0].shape == plans[1].shape and np.abs(plans[0] - plans[1]).max() < 1e-9


def test_a_ride_from_a_little_beside_fades_in(config: Config, arms) -> None:
    a, arm = arms(), config.arm("left")
    path = pace(np.linspace(arm.home + 0.05, arm.home + 0.25, 50) * [1, 1, 0, 1, 1] + arm.home * [0, 0, 1, 0, 0], arm.speed, arm.push)
    ticket = a.body.ride("left", Ride(path))
    goals = len(a.goals)
    a.body.wait(ticket)
    steps = np.abs(np.diff(np.array(a.goals[goals:])[:, :5], axis=0)) / COUNTS_PER_RAD
    assert np.degrees(steps).max() < 2.5          # the 3 degrees between them never come in one tick


def test_a_short_ride_from_beside_ends_where_it_says(config: Config, arms) -> None:
    """A ride of a single row, 3 degrees from where the arm is: it goes there gently, though the ride is long over by then."""
    a, arm = arms(), config.arm("left")
    there = arm.home + [0.05, 0.05, 0, 0, 0]
    places = []
    a.world.every(DT, lambda w: places.append(w.joints("left")[0]))
    assert a.body.wait(a.body.ride("left", Ride(there[None])))[0].seconds < 0.03
    a.ticks(60)
    assert np.degrees(np.abs(a.loop.state().q["left"] - there)).max() < 0.2
    assert np.degrees(np.abs(np.diff(places, axis=0))).max() < 0.35


def test_letting_go_doesnt_drop_the_hand(config: Config, arms) -> None:
    """A cube was set down 2.5 mm too deep by the plan, and the arm has leaned on it for a second. When the jaws open, the hand stays
    about where it is and so does the cube. (If the arm went on leaning, the hand would drop by 10 mm and drag the cube 12 along.)"""
    a, arm = arms(block(config, "cube", -60, -190)), config.arm("left")
    over, down = (claw(arm, -60, high, -211, lean=0.15) for high in (80, 18))
    a.body.wait(a.fly("left", over, down, jaws=58.0, share=0.5), a.body.jaws("left", 36, squeeze=1.0, until=Until("held", 30)), a.fly("left", over, share=0.5))
    deeper = claw(arm, -60, 15.5, -211, lean=0.15)
    a.body.wait(a.fly("left", deeper, share=0.4, feel=None))
    a.ticks(100)
    leaning = a.loop.pilots["left"].pull.copy()
    before, height = a.world.desk().find("it"), []
    a.world.every(DT, lambda w: height.append(kinematics.fk(w.joints("left")[0]).P[0, 1]))
    start = len(height)
    a.body.wait(a.body.jaws("left", 58.0))
    a.ticks(15)
    after = a.world.desk().find("it")
    assert np.degrees(np.abs(leaning)).max() > 0.3      # it did lean
    assert np.hypot(after.x - before.x, after.z - before.z) < 2.5 and after.tilt < 0.01
    assert height[start] - min(height[start:]) < 3


def test_what_it_refuses(config: Config, arms) -> None:
    a, arm = arms(), config.arm("left")
    far, out = np.tile(arm.home + [0.3, 0, 0, 0, 0], (5, 1)), np.linspace(arm.home, arm.home - [0, 0.2, 0, 0, 0], 50)
    with pytest.raises(ValueError, match="17 degrees from where the left arm will be .pan."):
        a.body.ride("left", Ride(far))
    with pytest.raises(ValueError, match="lift out of its range"):
        a.body.ride("left", Ride(out))
    with pytest.raises(ValueError, match="five joint angles"):
        a.body.ride("left", Ride(np.zeros((3, 4))))
    with pytest.raises(ValueError, match="gate on a row"):
        a.body.ride("left", Ride(np.tile(arm.home, (5, 1)), gates=(Gate(5, "x"),)))
    with pytest.raises(ValueError, match="only have gates on row 0"):
        a.body.jaws("left", 20, gates=(Gate(5, "x"),))
    with pytest.raises(ValueError, match='no arm called "blue"'):
        a.body.wake("blue")
    with pytest.raises(ValueError, match="ticket 99"):
        a.body.wait(99)
    asleep = arms(awake=False)
    with pytest.raises(NotSafe, match="limp"):
        asleep.body.jaws("left", 10)


def test_it_looks_at_every_row_before_it_flies(config: Config, arms) -> None:
    """Whoever made a ride may have made a mistake. None of these gets to a motor, and each is refused with what is wrong."""
    a, arm = arms(), config.arm("left")
    path = np.linspace(arm.home, claw(arm, 40, 70, -190), 120)
    good = pace(path, arm.speed, arm.push)
    jump = np.delete(good, slice(60, 70), 0)      # ten rows are missing in the middle
    hangs = np.vstack([good, np.linspace(good[-1], good[-1] + [0, 0, 0, 0, arm.high[4] - good[-1][4] + 0.02], 60)])
    for ride, what in (
            (Ride(np.vstack([arm.home, arm.home + [0.7, 0.5, -0.4, 0, 0]])), "pan at 4011 degrees a second, and it can do 165"),
            (Ride(path[::4]), "degrees a second"), (Ride(path[::4], faster=9), "9 times its speed"), (Ride(jump), "degrees a second"), (Ride(hangs), "roll out of its range"),
            (Ride(good, jaws=np.nan), "jaws can't be nan mm wide"), (Ride(good, jaws=-3.0), "jaws can't be -3.0"),
            (Ride(good, jaws=1800), "can't be 1800"), (Ride(good, jaws=np.r_[np.full(50, 20.0), np.nan]), "jaws can't be"),
            (Ride(good, jaws=20, squeeze=45), "from 0 to 1, not 45"), (Ride(good, squeeze=np.nan), "from 0 to 1"),
            (Ride(good, feel=np.nan), "nan times its room"), (Ride(good, feel=0), "0 times its room"), (Ride(good, settle=np.inf), "wait for its joints"),
            (Ride(good, until=Until("hold", 8.0)), "no ride can end on"), (Ride(good, until=Until("held", np.nan)), "no ride can end on")):
        with pytest.raises(ValueError, match=what):
            a.body.ride("left", ride)
    for how in ({"mm": np.nan}, {"mm": 20, "squeeze": 3.0}, {"mm": 20, "seconds": 0.0}, {"mm": 20, "until": Until("lost", np.inf)}):
        with pytest.raises(ValueError):
            a.body.jaws("left", **how)
    assert a.loop.state().flying["left"] == "" and not a.loop.pilots["left"].queue
    assert a.body.wait(a.body.ride("left", Ride(good, jaws=30.0)))[0].why == "done"


def test_rows_with_corners_dont_kick(config: Config, arms) -> None:
    """A ride nobody has paced, slow enough to be taken: it stands, then goes at 100 degrees a second from one row to the next, and
    stops as suddenly. No joint can do that. The goal doesn't make it worse."""
    a, arm = arms(), config.arm("left")
    there, start = arm.home + [0.8, 0.8, -0.8, 0.8, 0], len(a.goals)
    a.body.wait(a.body.ride("left", Ride(np.vstack([np.tile(arm.home, (9, 1)), np.linspace(arm.home, there, 47), np.tile(there, (9, 1))]))))
    steps = np.abs(np.diff(np.array(a.goals[start:])[:, :5], axis=0)) / COUNTS_PER_RAD
    assert np.degrees(steps).max() < 6            # (8.3 if the lag model were fed the push that these rows ask for)


def test_tol_waits_for_the_joints(config: Config, arms) -> None:
    arm = config.arm("left")
    there = claw(arm, 40, 70, -190)
    off = []
    for tol in (None, np.full(5, 0.002)):
        a = arms()
        off.append(np.abs(a.body.wait(a.fly("left", there, tol=tol))[0].q - there).max())
    assert off[1] < 0.002 <= off[0] + 0.002


# ------------------------------------------------------------------ jaws
def test_jaws_close_until_they_hold_and_open_from_where_they_are(config: Config, arms) -> None:
    a, arm = arms(block(config, "log", -60, -190, up="edge")), config.arm("left")
    a.body.wait(a.fly("left", claw(arm, -60, 75, -198), claw(arm, -60, 20, -198), jaws=40.0, share=0.5))
    closed = a.body.wait(a.body.jaws("left", 5.0, squeeze=1.0, until=Until("held", 8.0)))[0]
    assert closed.why == "until" and 13 < closed.jaws < 17 and closed.seconds < 0.4
    assert a.loop.state().jaws_goal["left"] == 0 and ("left finger", "it") in a.world.touching()
    opened = a.body.wait(a.body.jaws("left", 30.0))[0]
    assert opened.why == "done" and opened.jaws == pytest.approx(30, abs=1.5) and opened.seconds < 0.5


def test_jaws_on_nothing_say_so(arms) -> None:
    a = arms()
    empty = a.body.wait(a.body.jaws("right", 5.0, squeeze=1.0, until=Until("held", 8.0)))[0]
    assert empty.why == "done" and empty.jaws < 3 and empty.seconds < 0.7


def test_a_lost_block_ends_the_ride(config: Config, arms) -> None:
    a, arm = arms(block(config, "log", -60, -190, up="edge")), config.arm("left")
    up, down = claw(arm, -60, 75, -198), claw(arm, -60, 20, -198)
    a.body.wait(a.fly("left", up, down, jaws=40.0, share=0.5))
    a.body.wait(a.body.jaws("left", 5.0, squeeze=1.0, until=Until("held", 8.0)))
    carry = a.fly("left", up, claw(arm, 60, 90, -190), share=0.5, until=Until("lost", 10.0))
    a.ticks(60)
    it = a.world.model.body("it")
    a.world.data.qpos[a.world.model.jnt_qposadr[it.jntadr[0]]] += 1.0      # somebody takes it away
    outcome = a.body.wait(carry)[0]
    assert outcome.why == "until" and outcome.jaws < 10 and outcome.row < outcome.rows - 20


# ------------------------------------------------------------------ stopping
def test_hold_stops_both_and_wait_says_so(config: Config, arms) -> None:
    a = arms()
    tickets = [a.fly("left", claw(config.arm("left"), -60, 70, -190)), a.fly("right", claw(config.arm("right"), 340, 70, -190)),
               a.body.jaws("left", 30.0)]
    a.ticks(60)
    before = a.loop.state().q
    a.body.hold()
    with pytest.raises(Stopped):
        a.body.wait(*tickets)
    assert [a.loop.outcomes[t].why for t in tickets] == ["stopped"] * 3
    a.ticks(100)
    after = a.loop.state()
    for arm in ("left", "right"):
        assert after.flying[arm] == "" and after.awake[arm]
        assert np.degrees(np.abs(after.q[arm] - before[arm])).max() < 1.0
    assert a.body.wait(a.fly("left", config.arm("left").home))[0].why == "done"      # and it may be asked for something again


def test_old_rides_are_forgotten(config: Config, arms) -> None:
    a = arms()
    tickets = [a.body.ride("left", Ride(config.arm("left").home[None])) for _ in range(700)]
    a.body.wait(tickets[-1])
    a.body.wait(a.body.ride("left", Ride(config.arm("left").home[None])))
    assert len(a.loop.outcomes) <= 502 and len(a.loop._flights) <= 502
