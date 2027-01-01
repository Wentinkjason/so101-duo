"""What the arm is shaped like: our few points and bodies against the full published meshes."""
from __future__ import annotations

from math import cos, sin

import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from duo import shape
from duo.kinematics import AXLE, fk


def whole(part: str) -> np.ndarray:
    """Every corner of the published mesh of the hand or the thumb, in that part's own frame."""
    if part == "hand":
        return shape._mesh("wrist_roll_follower_so101_v1.stl").reshape(-1, 3) * (-1, -1, 1) + (-7.9, 0.0, -99.077)
    return shape._mesh("moving_jaw_so101_v1.stl").reshape(-1, 3)[:, [0, 2, 1]] * (-1, -1, -1) + (0.0, 0.118, 0.0)


@pytest.mark.parametrize("part", ["hand", "thumb"])
def test_the_bodies_hold_all_of_the_mesh(part: str) -> None:
    corners, faces = whole(part), [ConvexHull(b).equations for b in shape.bodies(part)]
    out = np.min([(corners @ F[:, :3].T + F[:, 3]).max(1) for F in faces], 0)
    assert out.max() < 1.0 and out[corners[:, 2] > (-20 if part == "hand" else 50)].max() < 0.3


@pytest.mark.parametrize("part", ["hand", "thumb"])
def test_no_hole_between_the_points_is_large(part: str) -> None:
    points, dense = shape.skin(part), shape._outside(shape.bodies(part))
    hole = np.array([np.linalg.norm(points - p, axis=1).min() for p in dense[::7]])
    tip = dense[::7, 2] > (-20 if part == "hand" else 50)
    assert hole[tip].max() < 3.0 and hole.max() < 7.0


def test_no_tip_reaches_lower_than_our_points() -> None:
    corners = whole("hand")
    for lean in np.radians(np.arange(0, 50, 7)):
        for way in np.radians(np.arange(0, 360, 40)):
            down = np.array([sin(lean) * cos(way), sin(lean) * sin(way), cos(lean)])
            assert (corners @ down).max() - (shape.skin("hand") @ down).max() < 0.3


def test_the_pads_are_as_far_apart_as_they_should_be() -> None:
    for mm in (8.0, 15.0, 25.0, 40.0, 51.0):
        thumb = shape.fingers(mm)[len(shape.skin("hand")):]
        assert -thumb[thumb[:, 2] > -12.0, 0].max() == pytest.approx(mm, abs=1.3)


def test_every_part_is_where_the_published_model_has_it() -> None:
    """Twenty poses of MuJoCo's own arm: each of its geoms lies inside the box round our part."""
    model = mujoco.MjModel.from_xml_path(str(shape.MODEL / "so101_new_calib.xml"))
    data, rng = mujoco.MjData(model), np.random.default_rng(5)
    part_of = dict(zip(shape.MODEL_NAMES, shape.PARTS))
    to_arm = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]) * 1000.0
    for _ in range(20):
        q, mm = rng.uniform(-1.5, 1.5, 5), rng.uniform(5, 50)
        data.qpos[:6] = [*q, shape.thumb_turned(mm)]
        mujoco.mj_kinematics(model, data)
        R, T = shape.frames(q, mm)
        for k, part in enumerate(shape.PARTS):
            ours = np.concatenate(shape.bodies(part)) @ R[0, k].T + T[0, k]
            theirs = []
            for g in range(model.ngeom):
                if part_of.get(model.body(model.geom_bodyid[g]).name) == part and model.geom_dataid[g] >= 0:
                    first, n = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
                    P = model.mesh_vert[first:first + n] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
                    theirs.append((P - (model.body("shoulder").pos[0], 0, 0)) @ to_arm.T + (0, 0, AXLE))
            theirs = np.concatenate(theirs)
            assert np.abs(ours.min(0) - theirs.min(0)).max() < 1.5 and np.abs(ours.max(0) - theirs.max(0)).max() < 1.5, part
        assert np.allclose(T[0, 5], fk(q).P[0])
