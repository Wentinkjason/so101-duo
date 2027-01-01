"""The closed form against the published URDF, link by link."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from duo import kinematics as K

URDF = Path(K.__file__).parent / "models" / "so101" / "so101_new_calib.urdf"
CHAIN = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DIRECTIONS = np.array([[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]])      # the URDF's x, y, z in the arm's frame


def joint_frames() -> dict[str, np.ndarray]:
    """Joint name -> (4, 4), where its frame lies in the frame before it, mm."""
    found = {}
    for joint in ET.parse(URDF).getroot().findall("joint"):
        where = joint.find("origin")
        (cr, cp, cy), (sr, sp, sy) = (f([float(a) for a in where.get("rpy").split()]) for f in (np.cos, np.sin))
        frame = np.eye(4)
        frame[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                         [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]]
        frame[:3, 3] = [1000 * float(v) for v in where.get("xyz").split()]
        found[joint.get("name")] = frame
    return found


def urdf_claw(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tool points and claw axes for joints (n, 5), by walking the URDF."""
    frames = joint_frames()
    at = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    for k, name in enumerate(CHAIN):
        turn = np.zeros((len(q), 4, 4))
        turn[:, 0, 0] = turn[:, 1, 1] = np.cos(q[:, k])
        turn[:, 1, 0] = np.sin(q[:, k])
        turn[:, 0, 1] = -turn[:, 1, 0]
        turn[:, 2, 2] = turn[:, 3, 3] = 1
        at = at @ frames[name] @ turn
    at = at @ frames["gripper_frame_joint"]
    axle = frames["shoulder_pan"][:3, 3]
    return (at[:, :3, 3] - [axle[0], axle[1], 0]) @ DIRECTIONS.T + [0, 0, K.AXLE], DIRECTIONS @ at[:, :3, :3]


@pytest.fixture(scope="module")
def q() -> np.ndarray:
    """20 000 poses from all over the joints' ranges, the roll over its whole turn."""
    low, high = K.LOW.copy(), K.HIGH.copy()
    low[4], high[4] = 0.06, 6.3
    return np.random.default_rng(1).uniform(low, high, (20_000, 5))


def in_front(q: np.ndarray, claw: K.Claw) -> np.ndarray:
    """Is the tool point on the side of the pan axle that the arm looks to, and more than 2 cm from it?"""
    return claw.P[:, 0] * np.sin(q[:, 0]) - (claw.P[:, 2] - K.AXLE) * np.cos(q[:, 0]) > 20


def turned(a: np.ndarray, b: np.ndarray) -> float:
    """The largest difference between two lists of angles, rad."""
    return float(np.abs(np.angle(np.exp(1j * (a - b)))).max())


def test_forward_agrees_with_the_urdf(q: np.ndarray) -> None:
    P, R = urdf_claw(q)
    claw = K.fk(q)
    assert np.linalg.norm(claw.P - P, axis=1).max() < 0.01
    assert np.abs(claw.R - R).max() < 1e-4
    level = np.hypot(R[:, 0, 2], R[:, 2, 2])
    assert np.allclose(np.sin(np.abs(claw.lean)), level, atol=1e-4)


def test_backward_by_roll_finds_the_same_claw(q: np.ndarray) -> None:
    claw = K.fk(q)
    k = in_front(q, claw)
    back, short = K.ik(claw.P[k], claw.lean[k], roll=q[k, 4])
    again = K.fk(back)
    assert np.linalg.norm(again.P - claw.P[k], axis=1).max() < 1e-6 and short.max() == 0
    assert np.abs(again.R - claw.R[k]).max() < 1e-9


def test_backward_by_heading_finds_the_same_claw(q: np.ndarray) -> None:
    claw = K.fk(q)
    k = in_front(q, claw) & (np.abs(claw.lean) < np.radians(87))
    back, short = K.ik(claw.P[k], claw.lean[k], yaw=claw.yaw[k])
    again = K.fk(back)
    assert np.linalg.norm(again.P - claw.P[k], axis=1).max() < 1e-6 and short.max() == 0
    assert turned(again.yaw, claw.yaw[k]) < 1e-6
    assert np.allclose(K.roll_for(claw.P[k], claw.lean[k], claw.yaw[k]), back[:, 4])


def test_the_roll_comes_out_on_the_side_the_hand_was_mounted() -> None:
    P, yaw = np.array([[20.0, 60, -180]] * 40), np.linspace(-3, 3, 40)
    for near in (K.ALONG, 0.05):
        q, _ = K.ik(P, 0.2, yaw=yaw, near=near)
        assert np.abs(q[:, 4] - near).max() <= np.pi + 1e-9 and turned(K.fk(q).yaw, yaw) < 1e-9


def test_the_joints_come_back_too() -> None:
    """Elbow up, in front of the arm, as it works: then there is one answer, and it is the pose we came from."""
    q = np.random.default_rng(2).uniform([-1.2, -0.6, -0.4, 0.3, 2.3], [1.2, 0.9, 1.2, 1.5, 3.9], (2000, 5))
    q = q[in_front(q, K.fk(q))]
    claw = K.fk(q)
    assert len(q) > 1500
    assert np.abs(K.ik(claw.P, claw.lean, roll=q[:, 4])[0] - q).max() < 1e-6


def test_folded_up_has_its_way_back() -> None:
    claw = K.fk(K.HOME)
    assert claw.P.shape == (1, 3) and np.allclose(K.ik(claw.P, claw.lean, roll=K.HOME[4])[0], K.HOME)


def test_out_of_reach_says_by_how_much() -> None:
    straight = K.UPPER + K.FORE
    P = np.array([[0.0, K.HEIGHT - K.TOOL[2], K.AXLE - K.OUT - straight - 30]])
    q, short = K.ik(P, 0.0, roll=K.ALONG)
    missing = np.linalg.norm(K.fk(q).P - P)
    assert 20 < short[0] < 40 and missing == pytest.approx(short[0], abs=0.01)


def test_either_a_roll_or_a_heading() -> None:
    for wrong in ({}, {"roll": 3.0, "yaw": 0.0}):
        with pytest.raises(ValueError, match="roll joint or the heading"):
            K.ik(np.zeros((1, 3)), 0.0, **wrong)


def test_directions_are_the_ones_in_the_picture() -> None:
    """x to the right, z toward the arm, lean outward, yaw from +x toward +z."""
    down = K.ik(np.array([[0.0, 60, -170]]), 0.0, yaw=0.0)[0]
    claw = K.fk(down)
    assert np.allclose(claw.R[0][:, 2], [0, -1, 0], atol=1e-9) and np.allclose(claw.R[0][:, 0], [1, 0, 0], atol=1e-9)
    assert K.fk(down + [0.1, 0, 0, 0, 0]).P[0, 0] > claw.P[0, 0]                          # pan turns to the right
    leaning = K.fk(K.ik(np.array([[0.0, 60, -170]]), 0.3, yaw=0.0)[0]).R[0][:, 2]
    assert leaning[2] < -0.2                                                               # points away from the arm
    assert K.heading(10.0, K.AXLE - 10.0) == pytest.approx(np.pi / 4) and K.reach(30.0, K.AXLE - 40.0) == pytest.approx(50)


def test_links_lie_along_the_arm(q: np.ndarray) -> None:
    at = K.links(q)
    side = np.linalg.norm(np.diff(at, axis=1), axis=2)
    assert np.allclose(side[:, 0], 116, atol=0.01) and np.allclose(side[:, 1], 135, atol=0.01)
    assert np.allclose(side[:, 2], K.TO_ROLL) and np.allclose(at[:, 4], K.fk(q).P)
    frames = joint_frames()
    hinge = np.linalg.norm(frames["gripper"][:3, 3] - frames["gripper_frame_joint"][:3, 3])
    assert abs(hinge - np.hypot(side[0, 4], 18.9)) < 0.5      # the URDF has it 18.9 mm to the side, on the servo's horn


def test_base_goes_both_ways() -> None:
    base = K.Base(x=288.5, z=3, y=2.4, turn=0.3, tip_x=0.01, tip_z=-0.02)
    P = np.random.default_rng(3).normal(0, 200, (4, 7, 3))
    assert np.allclose(base.to_arm(base.to_desk(P)), P)
    assert np.allclose(np.linalg.norm(base.to_desk(P)[0, 0] - base.to_desk(P)[1, 1]), np.linalg.norm(P[0, 0] - P[1, 1]))
    assert np.allclose(K.Base(turn=0.3).to_desk(np.array([1.0, 0, 0])), [np.cos(0.3), 0, np.sin(0.3)])      # like a yaw
    assert np.allclose(K.Base(x=5, y=2).to_arm(np.array([5.0, 2, 0])), 0)


def test_inside_keeps_a_little_spare() -> None:
    low, high = -np.ones(5), np.ones(5)
    q = np.vstack([np.zeros(5), np.full(5, 0.99), np.full(5, 0.999), [0, 0, 0, 0, -1.5]])
    assert K.inside(q, low, high).tolist() == [True, True, False, False]
