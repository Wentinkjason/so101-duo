"""How much air is there: the quick answers against slow, obvious ones."""
from __future__ import annotations

from math import cos, hypot, pi, sin

import mujoco
import numpy as np
import pytest

from duo.config import Config
from duo.grip import Held, Hold, beside, fingers, grip
from duo.kinematics import ALONG, Base, fk, ik
from duo.kinematics import inside as in_range
from duo.plan.claws import TAKING, WAYS, Memory, Spot, members
from duo.plan.room import CLEAR, DESK, WITH_THE_HAND, Arms, Room
from duo.shape import MODEL, MODEL_NAMES, PARTS, bodies, frames, skin, thumb_turned
from duo.world import Kind, Solid, Thing, solid

from .conftest import somewhere

LOG = Kind("log", (75, 25, 15))


def clutter(rng: np.random.Generator, n: int, x: float = 0.0) -> list[Solid]:
    """Blocks all over the middle of one arm's desk, some of them on top of others, one of them round."""
    found = [solid(LOG, Thing("log", f"log {i}", x + rng.uniform(-90, 90), rng.uniform(-240, -130), rng.uniform(-pi, pi),
                              float(rng.choice([0, 0, 15, 25])), str(rng.choice(["flat", "edge", "end"])))) for i in range(n - 1)]
    return found + [Solid("a can", x + 40, -210, 0.0, 50, 50, 0, 90, round=True)]


def inside(p: np.ndarray, s: Solid, pad: float) -> np.ndarray:
    """(n,) is this point of the desk inside that solid, grown by `pad`?"""
    dx, dy, dz = p[:, 0] - s.x, p[:, 1], p[:, 2] - s.z
    if s.round:
        flat = np.hypot(dx, dz) < s.long / 2 + pad
    else:
        flat = ((np.abs(dx * cos(s.yaw) + dz * sin(s.yaw)) < s.long / 2 + pad) & (np.abs(dz * cos(s.yaw) - dx * sin(s.yaw)) < s.wide / 2 + pad))
    return flat & (dy < s.foot + s.high + pad)


def test_coming_straight_down_meets_what_a_whole_path_would_meet(config: Config) -> None:
    rng, seen = np.random.default_rng(4), set()
    for name in ("left", "right"):
        base = config.arm(name).base
        for _ in range(60):
            solids = clutter(rng, 9, base.x)
            room = Room(solids, base, pad=1.0, pad_fixed=4.0, fixed=("a can",))
            thing = Thing("log", "it", base.x + rng.uniform(-90, 90), rng.uniform(-240, -130), rng.uniform(-pi, pi))
            at = beside(grip(thing, LOG, Hold(side=int(rng.choice([1, -1])), lean=rng.uniform(0, 0.3)), base), 5.0)
            wide = float(rng.choice([27.0, 35.0, 50.0]))
            got = int(room.below(at.P, at.R, wide)[0])
            claw = base.to_desk(at.P + fingers(wide) @ at.R.T)
            met = {s.name for s in solids if any(inside(claw + (0, up, 0), s, 4.0 if s.name == "a can" else 1.0).any() for up in range(0, 120, 2))}
            assert (got == CLEAR) == (not met) or got == DESK
            assert got in (CLEAR, DESK) or room.names[got] in met
            seen.add(got)
    assert CLEAR in seen and len(seen) > 5                                    # the test has tried both answers


def test_too_deep_is_the_desk() -> None:
    at = grip(Thing("log", "it", 0, -190, 0.0), LOG, Hold(low=0.5), Base(y=2.4))
    assert Room([], Base(y=2.4)).below(at.P, at.R, 25.0)[0] == DESK
    at = grip(Thing("log", "it", 0, -190, 0.0), LOG, Hold(), Base(y=2.4))
    assert Room([], Base(y=2.4)).below(at.P, at.R, 25.0)[0] == CLEAR


def apart(p: np.ndarray, s: Solid) -> float:
    """One point, one solid, the obvious way, mm; below 0 = inside."""
    dx, dy, dz = p[0] - s.x, abs(p[1] - s.foot - s.high / 2) - s.high / 2, p[2] - s.z
    if s.round:
        sides = [hypot(dx, dz) - s.long / 2, dy]
    else:
        sides = [abs(dx * cos(s.yaw) + dz * sin(s.yaw)) - s.long / 2, abs(dz * cos(s.yaw) - dx * sin(s.yaw)) - s.wide / 2, dy]
    return hypot(*(max(v, 0.0) for v in sides)) + min(max(sides), 0.0)


def test_the_air_is_the_obvious_distance(config: Config) -> None:
    rng = np.random.default_rng(6)
    arm = config.arm("right")
    solids = clutter(rng, 7, arm.base.x)
    room = Room(solids, arm.base, pad=1.0, pad_fixed=4.0, fixed=("a can",))
    thing = Thing("log", "it", arm.base.x - 20, -190, 0.4)
    at = grip(thing, LOG, Hold(), arm.base)
    held = Held(at, thing, LOG, arm.base)
    q = arm.home + (at.joints()[0] - arm.home) * np.linspace(0, 1, 9)[:, None]
    wide = np.linspace(20, 45, 9)
    for load in (None, held):
        got = room.gaps(q, wide, load, far=40.0)
        R, T = frames(q, wide)
        for n in range(len(q)):
            points = [skin(part) @ R[n, PARTS.index(part)].T + T[n, PARTS.index(part)] for part in WITH_THE_HAND]
            if load:
                points.append(load.shape(200) @ R[n, 5].T + T[n, 5])
            P = arm.base.to_desk(np.concatenate(points))
            slow = [min(apart(p, s) for p in P) - (4.0 if s.name == "a can" else 1.0) for s in solids] + [P[:, 1].min()]
            assert got[n][[*range(len(solids)), -1]] == pytest.approx(np.minimum(slow, 40.0), abs=1e-6)
        assert (room.clear(q, wide, load, least=3.0) == (got >= 3.0).all(1)).all()


def into_itself(q: np.ndarray, open_mm: float) -> float:
    """mm that the hand or the thumb of the published model is inside its own foot or shoulder in this pose (5,), every printed part as its
    hull; 0 = it isn't."""
    model = mujoco.MjModel.from_xml_path(str(MODEL / "so101_new_calib.xml"))
    data = mujoco.MjData(model)
    data.qpos[:6] = [*q, thumb_turned(open_mm)]
    mujoco.mj_kinematics(model, data)
    of = {part: [g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name == name and model.geom_contype[g]] for name, part in zip(MODEL_NAMES, PARTS)}
    return -min(0.0, *(mujoco.mj_geomDistance(model, data, a, b, 0.1, None) * 1000 for a in of["hand"] + of["thumb"] for b in of["base"] + of["shoulder"]))


def test_a_hand_keeps_off_its_own_foot_and_shoulder(config: Config) -> None:
    """A block may lie that close to an arm that the thumb or the housing would be inside the arm's own shoulder when it takes it. A hold with
    which they aren't is found wherever there is one."""
    rng, taken, deep = np.random.default_rng(11), 0, []
    for name in ("left", "right"):
        arm = config.arm(name)
        for n in range(60):
            x, z = somewhere(rng, arm, 65, 105)
            cube = Thing("cube", "it", x, z, rng.uniform(-pi, pi))
            claws = Memory(config).claws(Spot(0, solid(config.kinds["cube"], cube), cube, config.kinds["cube"]), name)
            ways = list(members(claws.open[TAKING]))
            taken += bool(ways) and hypot(x - arm.base.x, z - 30.4) > 90
            for way in ways[:2]:
                g = grip(cube, config.kinds["cube"], WAYS[way], arm.base)
                deep.append(into_itself(g.joints(arm)[0], g.width))
    assert max(deep) < 3.0 and taken > 15
    assert all(Room([], arm.base).off_itself(arm.home, 20.0)[0] for arm in config.arms.values()), "folded up it is well clear"
    log = Thing("log", "it", 0, 30.4 - 70, 0.0)
    g = beside(grip(log, LOG, Hold(), config.arm("left").base), 5.0)
    assert into_itself(g.joints()[0], 40.0) > 3.0
    room = Room([], config.arm("left").base)
    assert room.gaps(g.joints()[0], 40.0)[0, :-1].min() < 0 and {"its own foot", "its own shoulder"} == set(room.names)


def test_the_arms_are_as_near_as_a_slow_ruler_says(config: Config) -> None:
    rng, arms = np.random.default_rng(7), Arms(config)
    left, right = (config.arm(n).home + (np.array(to) - config.arm(n).home) * rng.uniform(0.3, 1, 6)[:, None]
                   for n, to in (("left", [0.9, 0.5, 0.2, 0.2, 2.0]), ("right", [-0.9, 0.5, 0.1, 0.3, 2.0])))
    both = [(part, name) for name in ("left", "right") for part in PARTS for _ in bodies(part)]
    half = len(both) // 2
    slow = np.empty((6, 6))
    for i in range(6):
        for j in range(6):
            corners = []
            for q, name in ((left[i], "left"), (right[j], "right")):
                R, T = frames(q, 20.0)
                corners += [config.arm(name).base.to_desk(b @ R[0, k].T + T[0, k]) for k, part in enumerate(PARTS) for b in bodies(part)]
            meshes = "".join(f'<mesh name="{k}" vertex="{" ".join(f"{v / 1000:.7f}" for v in P.ravel())}"/>' for k, P in enumerate(corners))
            geoms = "".join(f'<geom type="mesh" mesh="{k}"/>' for k in range(len(corners)))
            model = mujoco.MjModel.from_xml_string(f"<mujoco><asset>{meshes}</asset><worldbody>{geoms}</worldbody></mujoco>")
            data = mujoco.MjData(model)
            mujoco.mj_kinematics(model, data)
            slow[i, j] = min(mujoco.mj_geomDistance(model, data, a, b, 1.0, None) for a in range(half) for b in range(half, 2 * half)) * 1000
    assert slow.min() < 10 < slow.max()
    near = slow < 10
    sure = np.abs(slow - 10) > 0.05                                           # on the line either answer is right
    assert (arms.too_near(left, right, least=10.0) == near)[sure].all()
    apart_ones = [i for i in range(6) if slow[i].min() > 1]                     # two bodies inside each other have no one true distance
    mm, who, i, j = arms.between(left[apart_ones], right)
    assert mm == pytest.approx(slow[apart_ones].min(), abs=0.05) and slow[apart_ones][i, j] == pytest.approx(mm, abs=0.05)
    assert who.startswith("the left arm's ") and " and the right arm's " in who


def test_what_an_arm_carries_counts_as_well(config: Config) -> None:
    """The other arm beside a log in the claw: as near as the nearest of many points on the log's surface."""
    arms, left, right = Arms(config), config.arm("left"), config.arm("right")
    log = Thing("log", "log 1", 60, -190, 0.4)
    held = Held(grip(log, config.kinds["log"], Hold(along=-16), left.base), log, config.kinds["log"], left.base)
    q = held.grip.joints(left)[0]
    rng, compared = np.random.default_rng(2), 0
    for _ in range(30):
        other, short = ik(right.base.to_arm(np.array([rng.uniform(60, 180), rng.uniform(10, 60), rng.uniform(-250, -150)])), 0.3, roll=ALONG)
        if short[0] or not in_range(other, right.low, right.high)[0]:
            continue
        without, _, _, _ = arms.between(q, other)
        with_, who, _, _ = arms.between(q, other, held_left=held)
        R, T = frames(other, 20.0)
        there = np.concatenate([right.base.to_desk(skin(part) @ R[0, PARTS.index(part)].T + T[0, PARTS.index(part)]) for part in ("hand", "thumb")])
        claw = fk(q)
        its = left.base.to_desk(held.shape(2000) @ claw.R[0].T + claw.P[0])
        mm = np.linalg.norm(there[:, None] - its[None], axis=2).min()
        assert with_ <= without + 1e-6
        if with_ > 0.5 and with_ < without - 0.5:
            assert who.startswith("what the left arm holds")
            assert with_ - 0.1 <= mm < with_ + 4.0                                # the points on the hand are up to 8 mm apart
            compared += 1
    assert compared >= 5


def test_two_claws_without_their_arms(config: Config) -> None:
    arms, left, right = Arms(config), config.arm("left"), config.arm("right")
    a, b = ik(left.base.to_arm(np.array([120.0, 60, -210])), 0.5, roll=ALONG)[0], ik(right.base.to_arm(np.array([180.0, 70, -200])), 0.7, roll=ALONG + 1)[0]
    one, other = fk(a), fk(b)
    R1, R2 = left.base.axes @ one.R[0], right.base.axes @ other.R[0]
    K, c = R1.T @ R2, R1.T @ (right.base.to_desk(other.P[0]) - left.base.to_desk(one.P[0]))
    mm, who, _, _ = arms.between(a, b, open_left=30.0, open_right=15.0)
    assert "hand" in who or "thumb" in who
    for least in (mm - 0.1, mm + 0.1):
        assert arms.claws_apart(K, c[None], least, open_one=30.0, open_other=15.0) == (mm >= least)
