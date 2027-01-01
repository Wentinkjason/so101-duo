"""The simulator: does it behave like the thing it stands for, and does it tell the truth about it?"""
from __future__ import annotations

from pathlib import Path

import cv2
import mujoco
import numpy as np
import pytest

from duo import kinematics
from duo.config import COUNTS_PER_RAD, Config
from duo.motion import DT, Until
from duo.sim.arms import TO_MUJOCO, Truth
from duo.sim.eyes import SimEyes
from duo.sim.world import World
from duo.world import Desk, Solid, Thing, near

from .conftest import Arms, block, claw

FLIGHT = np.load(Path(__file__).parent / "desk" / "flight.npy").astype(float)
"""seven seconds of a real arm: plan, goals and places of its five joints, rad, one row every 10 ms"""


def test_both_arms_stand_where_the_kinematics_has_them(config: Config) -> None:
    """Tool point and claw axes of the model, in 40 poses, against fk through each arm's own base."""
    world, rng = World(config, Desk()), np.random.default_rng(6)
    for name in ("left", "right"):
        arm = config.arm(name)
        for q in rng.uniform(arm.low, arm.high, (20, 5)):
            world.put(name, q)
            hand = world.data.body(f"{name} hand")
            tool = TO_MUJOCO.T @ (hand.xpos + hand.xmat.reshape(3, 3) @ [-0.0079, -0.000218, -0.0981274]) * 1000
            claw_at = kinematics.fk(q)
            assert np.linalg.norm(arm.base.to_desk(claw_at.P)[0] - tool) < 0.02
            out = TO_MUJOCO.T @ hand.xmat.reshape(3, 3) @ [0, 0, -1]
            assert np.allclose(arm.base.axes @ claw_at.R[0][:, 2], out, atol=1e-4)


def test_the_servos_follow_a_real_flight(config: Config) -> None:
    """Given the goals that a real arm was given, the simulated one goes where the real one went: within 5 counts (half a degree),
    0.8 s at a time, from where the real arm was."""
    world = World(config, Desk())
    motors = world.motors["left"]
    motors.on[:] = True
    _, goals, places = np.split(FLIGHT, 3, axis=1)
    off = []
    for start in range(5, len(FLIGHT) - 80, 60):
        world.put("left", places[start])
        world.data.qvel[motors.speed[:5]] = (places[start + 2] - places[start - 3]) / (5 * DT)
        for n in range(start, start + 80):
            off.append(world.joints("left")[0] - places[n])
            motors.goal[:5] = goals[n]
            world.step(DT)
    rms = np.sqrt((np.array(off) ** 2).mean(0)) * COUNTS_PER_RAD
    assert rms.max() < 5 and rms.mean() < 3.5


def test_the_same_run_twice_is_the_same_to_the_last_digit(config: Config) -> None:
    ends = []
    for _ in range(2):
        a = Arms(config, block(config, "cube", -60, -190, 0.3), Truth(gap=0.05), seed=11)
        a.body.wait(a.fly("left", claw(config.arm("left"), -60, 60, -185)), a.fly("right", claw(config.arm("right"), 300, 60, -185)))
        ends.append((a.world.t, *a.world.data.qpos))
    assert ends[0] == ends[1]


def test_it_runs_faster_than_life(config: Config, arms) -> None:
    import time

    a = arms(block(config, "log", -60, -190))
    a.ticks(10)
    began, t = time.perf_counter(), a.world.t
    a.ticks(300)
    assert (a.world.t - t) / (time.perf_counter() - began) > 3


@pytest.mark.parametrize("kind", ["log", "cube", "small", "tall", "slab", "round"])
def test_a_block_lies_as_it_was_put(config: Config, kind: str) -> None:
    for up in ("flat", "edge", "end") if not config.kinds[kind].round else ("flat",):
        put = Thing(kind, "it", -50.0, -180.0, 0.7, up=up)
        world = World(config, Desk((put,), kinds=tuple(config.kinds.values())))
        world.step(0.5)
        it = world.desk().find("it")
        assert near(it, put, mm=0.5, deg=0.5, kind=config.kinds[kind]), it
        assert it.tilt < 0.01 and abs(it.foot) < 0.1


def test_it_notices_what_falls_over(config: Config) -> None:
    """A log on its end stands when it leans by 8 degrees, and not any more at 14: then it lies there, the way it leaned."""
    for tilt, up in ((0.14, "end"), (0.25, "flat")):
        world = World(config, Desk((Thing("log", "it", 0.0, -180.0, 0.0, up="end", tilt=tilt, tilt_to=np.pi / 2),), kinds=tuple(config.kinds.values())))
        world.step(1.5)
        it = world.desk().find("it")
        assert it.up == up and it.tilt < 0.02 and abs(it.foot) < 0.2
        assert (it.z > -160) is (up == "flat")


def test_one_log_on_two_others(config: Config) -> None:
    stack = Desk((Thing("log", "a", -70, -160, np.pi / 2, up="edge"), Thing("log", "b", -20, -160, np.pi / 2, up="edge"),
                  Thing("log", "c", -45, -160, 0.0, foot=25, up="edge"), Thing("log", "leans", 60, -160, 0.0, up="flat", tilt=0.15, tilt_to=np.pi / 2)),
                 kinds=tuple(config.kinds.values()))
    world = World(config, stack)
    world.step(1.0)
    desk = world.desk()
    assert [t.name for t in desk.on_top_of("a")] == ["c"] and desk.find("c").foot == pytest.approx(25, abs=0.2)
    assert desk.find("leans").tilt < 0.01         # it comes down flat again
    assert {("c", "a"), ("c", "b")} & set(world.touching()) or {("a", "c"), ("b", "c")} <= set(world.touching())


def test_it_says_who_touches_whom(config: Config, arms) -> None:
    a, arm = arms(Desk(fixed=(Solid("post", 30, -150, 0, 30, 30, 0, 200),))), config.arm("left")
    seen: set[tuple[str, str]] = set()
    a.world.every(DT, lambda w: seen.update(w.touching()))
    a.body.wait(a.fly("left", claw(arm, -90, 60, -160)))
    assert not seen                               # nothing touches anything on an honest way, the folded arms and their own bases included
    a.body.wait(a.fly("left", claw(arm, 120, 60, -160), share=0.5))
    assert seen and all(pair[0].startswith("left ") and pair[1] == "post" for pair in seen)
    b = arms()
    b.body.wait(b.fly("right", claw(config.arm("right"), 190, 60, -150)))
    b.world.every(DT, lambda w: seen.update(w.touching()))
    b.body.wait(b.fly("left", claw(arm, 165, 60, -150, lean=0.4), feel=None, share=0.4))
    assert any(pair[0].startswith("left ") and pair[1].startswith("right ") for pair in seen)


@pytest.mark.parametrize(("kind", "up", "width"), [("log", "edge", 15), ("log", "flat", 25), ("cube", "flat", 40), ("slab", "flat", 50), ("round", "flat", 40)])
def test_both_hands_can_take_and_lift_every_kind(config: Config, arms, kind: str, up: str, width: float) -> None:
    for name in ("left", "right"):
        arm = config.arm(name)
        x = arm.base.x + 10
        a = arms(block(config, kind, x, -190, 0.0, up))
        low = 11 if up == "flat" and config.kinds[kind].size[2] < 20 else 18
        over, down = (claw(arm, x, high, -190 - width / 2 - 1, lean=0.15) for high in (80, low))
        a.body.wait(a.fly(name, over, down, jaws=width + 18, share=0.5))
        held = a.body.wait(a.body.jaws(name, width - 4, squeeze=config.kinds[kind].squeeze, until=Until("held", arm.jaws.empty + 2)))[0]
        assert held.why == "until" and held.jaws == pytest.approx(width, abs=3)
        assert a.body.wait(a.fly(name, over, share=0.5, until=Until("lost", width - 7)))[0].why == "done"
        assert a.world.desk().find("it").foot > 50


def test_an_arm_that_isnt_what_the_config_thinks(config: Config, arms) -> None:
    """Zeros that are off: the servos say all is well, and the hand is somewhere else."""
    off = (0.0, 0.03, 0.0, 0.0, 0.0)
    a, arm = arms(truth=Truth(zero_off={"left": off})), config.arm("left")
    there = claw(arm, 0, 80, -190)
    a.body.wait(a.fly("left", there, tol=np.full(5, 0.003)))
    a.ticks(30)
    assert np.abs(a.loop.state().q["left"] - there).max() < 0.005
    assert np.allclose(a.world.joints("left")[0] - a.loop.state().q["left"], off, atol=0.001)
    assert 3 < np.linalg.norm(kinematics.fk(a.world.joints("left")[0]).P - kinematics.fk(there).P) < 10


def test_the_picture_shows_the_desk_as_the_real_camera_would(config: Config) -> None:
    """Every marker is where the camera's own map says it should be, at the height of its block, and turned as its block is. The
    arms are in the picture too, each in its colour, and the rest of the desk is bare."""
    from duo.eyes.camera import CameraMap

    things = (Thing("cube", "cube", 60, -200, 0.5), Thing("slab", "slab", 130, -150, -0.4), Thing("small", "small", -130, -210, 0.2),
              Thing("tall", "tall", 200, -210, 0.3, up="end"), Thing("round", "round", 10, -260, 0.9), Thing("log", "log", -60, -190, 0.3))
    world = World(config, Desk(things, kinds=tuple(config.kinds.values())))
    try:
        picture = world.picture()
    except Exception as why:                      # no graphics on this machine
        pytest.skip(f"nothing can be drawn here: {why}")
    assert picture.shape == (1080, 1920, 3) and picture.dtype == np.uint8 and world.picture(960, 540).shape == (540, 960, 3)
    how = cv2.aruco.DetectorParameters()
    how.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    finder = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), how)
    corners, ids, _ = finder.detectMarkers(cv2.resize(picture, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    found, where = dict(zip(ids.ravel().tolist(), corners)), CameraMap(config.camera.map)
    for thing in things[:5]:
        kind = config.kinds[thing.kind]
        top = kind.size[0] if thing.up == "end" else kind.size[2]
        xz = where.to_desk((found[kind.tag].reshape(4, 2) + 0.5) / 2 - 0.5, top)
        assert np.hypot(*(xz.mean(0) - [thing.x, thing.z])) < 1.2, thing.name
        turn = np.arctan2(*(xz[1] - xz[0])[::-1]) - thing.yaw - kind.tag_turn
        assert abs(np.degrees(np.angle(np.exp(1j * turn)))) < 2, thing.name
    for name, blue in (("left", 1), ("right", -1)):
        u, v = where.to_pixel(config.arm(name).base.to_desk(np.array([[0.0, 150, 60]]))[:, [0, 2]], 150)[0].astype(int)
        b, _, r = np.moveaxis(picture[v - 60:v + 60, u - 40:u + 40].astype(int), 2, 0)
        assert (blue * (b - r) > 60).mean() > 0.3


def test_eyes_that_tell_the_truth_with_a_little_error(config: Config) -> None:
    desk = Desk(tuple(Thing("log", f"log {n}", -100.0 + 40 * n, -180.0, 1.5, up="edge") for n in range(5)), kinds=tuple(config.kinds.values()))
    world = World(config, desk)
    eyes = SimEyes(world, config, mm=1.0, deg=1.0, seed=2)
    off = np.array([(t.x - desk.find(t.name).x, t.z - desk.find(t.name).z, np.degrees(t.yaw - 1.5)) for _ in range(60) for t in eyes.look().desk.things])
    assert len(off) == 300 and 0.5 < off.std(0).min() and off.std(0).max() < 0.9 and np.abs(off.mean(0)).max() < 0.15
    assert eyes.check(desk.find("log 2")).name == "log 2"
    before = eyes.look()
    world.put("left", config.arm("left").home)
    world.data.qpos[world.model.jnt_qposadr[world.model.body("log 3").jntadr[0]]] += 0.02
    mujoco.mj_forward(world.model, world.data)
    shades = eyes.still(["log 1", "log 3"], before, eyes.look())
    assert shades["log 1"] < 3 < 9 < shades["log 3"]
    blind = SimEyes(world, config, blind=0.5, seed=1)
    assert 1 < np.mean([len(blind.look().desk.things) for _ in range(40)]) < 4
