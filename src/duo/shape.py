"""What an arm is shaped like, read once from its published meshes.

Every part comes in two forms: as convex bodies, for whoever needs exact distances, and as points spread over its outside, for the
quick checks that are made by the thousand. `frames` says where each part is for given joints.

    base, shoulder, upper arm, forearm, wrist     the limbs
    hand                                          the fixed finger and the housing behind it
    thumb                                         the jaw that swings

Each part has a frame of its own: the claw's for the hand, the hinge for the thumb, and for a limb its joint, with the directions of
the arm's frame when all joints are 0.
"""
from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from math import cos, pi, sin, sqrt
from pathlib import Path

import mujoco
import numpy as np
from numba import njit
from scipy.spatial import ConvexHull

from duo.kinematics import ALONG, AXLE, FORE, FORE_AT, HEIGHT, HINGE, OUT, SIDE, TOOL, UPPER, UPPER_AT

LIMBS = ("base", "shoulder", "upper arm", "forearm", "wrist")
PARTS = (*LIMBS, "hand", "thumb")
MODEL = Path(__file__).parent / "models" / "so101"
MODEL_NAMES = ("base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper", "moving_jaw_so101_v1")
"""what the published model calls the PARTS"""
HAND_CUTS = (-99.2, -80.0, -60.0, -48.0, -32.6, -16.6, -4.6, 6.4)
"""where the fixed jaw is cut across, mm along the claw: at each of its steps, so that every piece is convex"""
THUMB_CUTS = (-12.0, 10.0, 20.0, 30.0, 50.0, 68.0, 83.0)
"""the same for the thumb, mm from its hinge"""
OPENS = (0.0, 12.0, 21.4, 30.3, 40.0, 51.0, 160.0), (-11.5, -2.7, 4.4, 11.4, 20.0, 28.9, 118.6)
"""mm between the pads, and by how many degrees the thumb is turned then. Read off the meshes up to 51 mm; from there on, where
"between the pads" says less and less, it only says how far the thumb has turned, evenly, and so does every jaw table (config.JAWS_OPEN)"""


def fingers(open_mm: float) -> np.ndarray:
    """(n, 3) points all over the finger, the thumb at this opening, and the housing behind them, in the claw's frame, mm. Thinned
    out to about 2.5 mm between points at the tips and 6 at the housing, the lowest corner at any lean always kept."""
    return _fingers(round(open_mm * 2) / 2)


def thumb_turned(open_mm: np.ndarray | float) -> np.ndarray | float:
    """By how much the thumb is turned about its hinge at this opening, rad; 0 where the URDF has its joint at 0."""
    return np.radians(np.interp(open_mm, *OPENS))


def frames(q: np.ndarray, open_mm: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Joints (n, 5) -> (n, 7, 3, 3) and (n, 7, 3): how each of the PARTS is turned and where its frame's origin is, in the arm's
    frame, mm."""
    q = np.ascontiguousarray(q, dtype=float).reshape(-1, 5)
    return _frames(q, np.ascontiguousarray(np.broadcast_to(np.asarray(thumb_turned(open_mm), float), (len(q),))))


@njit(cache=True, nogil=True)
def _frames(q: np.ndarray, thumb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The work of `frames`. Seen from the side the limbs turn about their joints, and the pan joint turns that picture."""
    R, T = np.empty((len(q), 7, 3, 3)), np.empty((len(q), 7, 3))
    for n in range(len(q)):
        cp, sp = cos(q[n, 0]), sin(q[n, 0])
        out, up, bent = 0.0, 0.0, 0.0
        for k in range(5):                        # base, shoulder, upper arm, forearm, wrist
            if k == 2:
                out, up, bent = OUT, HEIGHT, q[n, 1]
            elif k == 3:
                out, up, bent = out + UPPER * cos(UPPER_AT - bent), up + UPPER * sin(UPPER_AT - bent), bent + q[n, 2]
            elif k == 4:
                out, up, bent = out + FORE * cos(FORE_AT - bent), up + FORE * sin(FORE_AT - bent), bent + q[n, 3]
            c, s = cos(bent), sin(bent)
            R[n, k, 0, 0], R[n, k, 1, 0], R[n, k, 2, 0] = cp, 0.0, sp
            R[n, k, 0, 1], R[n, k, 1, 1], R[n, k, 2, 1] = s * sp, c, -s * cp
            R[n, k, 0, 2], R[n, k, 1, 2], R[n, k, 2, 2] = -c * sp, s, c * cp
            T[n, k, 0], T[n, k, 1], T[n, k, 2] = out * sp, up, AXLE - out * cp
        R[n, 0] = np.eye(3)
        lean, turn = pi / 2 - bent, ALONG - q[n, 4]
        cl, sl, ct, st = cos(lean), sin(lean), cos(turn), sin(turn)
        side = SIDE
        for i, (o, u, s) in enumerate(((ct * cl, ct * sl, st), (-st * cl, -st * sl, ct), (sl, -cl, 0.0))):
            out, up, side = out + TOOL[i] * o, up + TOOL[i] * u, side + TOOL[i] * s
            R[n, 5, 0, i], R[n, 5, 1, i], R[n, 5, 2, i] = o * sp + s * cp, u, s * sp - o * cp
        T[n, 5, 0], T[n, 5, 1], T[n, 5, 2] = out * sp + side * cp, up, AXLE - out * cp + side * sp
        c, s = cos(thumb[n]), sin(thumb[n])
        for i in range(3):
            x, z = R[n, 5, i, 0], R[n, 5, i, 2]
            R[n, 6, i, 0], R[n, 6, i, 1], R[n, 6, i, 2] = c * x + s * z, R[n, 5, i, 1], c * z - s * x
            T[n, 6, i] = T[n, 5, i] + HINGE[0] * x + HINGE[1] * R[n, 5, i, 1] + HINGE[2] * z
    return R, T


@lru_cache(maxsize=None)
def bodies(part: str) -> tuple[np.ndarray, ...]:
    """A part as convex bodies, each given by its corners (n, 3), mm, in the part's own frame."""
    if part == "hand":
        return _cut(_mesh("wrist_roll_follower_so101_v1.stl") * (-1, -1, 1) + (-7.9, 0.0, -99.077), HAND_CUTS) + _limbs()["hand"]
    if part == "thumb":
        return _cut(_mesh("moving_jaw_so101_v1.stl")[:, :, [0, 2, 1]] * (-1, -1, -1) + (0.0, 0.118, 0.0), THUMB_CUTS)
    return _limbs()[part]


@lru_cache(maxsize=None)
def skin(part: str) -> np.ndarray:
    """(n, 3) points spread over the outside of a part, in its own frame, mm."""
    if part == "hand":
        return _locked(_thin(_outside(bodies(part)), 380, lambda P: 1.0 + np.clip((-30.0 - P[:, 2]) / 30.0, 0.0, 1.5)))
    if part == "thumb":
        return _locked(_thin(_outside(bodies(part)), 330, lambda P: 1.0 + np.clip((40.0 - P[:, 2]) / 30.0, 0.0, 1.0)))
    return _locked(_thin(_outside(bodies(part), 4.0), 160, lambda P: np.ones(len(P))))


@lru_cache(maxsize=512)
def _fingers(open_mm: float) -> np.ndarray:
    a = float(thumb_turned(open_mm))
    turned = np.array([[cos(a), 0.0, -sin(a)], [0.0, 1.0, 0.0], [sin(a), 0.0, cos(a)]])
    return _locked(np.concatenate([skin("hand"), skin("thumb") @ turned.T + np.array(HINGE)]))


@lru_cache(maxsize=None)
def _limbs() -> dict[str, tuple[np.ndarray, ...]]:
    """The limbs from the published MuJoCo model with all joints at 0, every printed part and servo as its convex hull. Of the hand
    only the servo: its printed part is not convex, `bodies` cuts it up."""
    model = mujoco.MjModel.from_xml_path(str(MODEL / "so101_new_calib.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    to_arm = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]) * 1000.0      # the model's x, y, z (m) in the arm's frame (mm)
    axle = (model.body("shoulder").pos[0], 0.0, 0.0)
    turned, at = frames(np.zeros((1, 5)), 0.0)
    found: dict[str, list[np.ndarray]] = {part: [] for part in PARTS}
    for g in range(model.ngeom):
        part, mesh = dict(zip(MODEL_NAMES, PARTS)).get(model.body(model.geom_bodyid[g]).name), model.geom_dataid[g]
        if part in (None, "thumb") or mesh < 0 or part == "hand" and not model.mesh(mesh).name.startswith("sts"):
            continue
        k, first = PARTS.index(part), model.mesh_vertadr[mesh]
        P = model.mesh_vert[first:first + model.mesh_vertnum[mesh]] @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        P = ((P - axle) @ to_arm.T + (0.0, 0.0, AXLE) - at[0, k]) @ turned[0, k]
        P = _locked(P[_outermost(P, _directions(120))])
        if not any(len(P) == len(o) and np.allclose(P, o) for o in found[part]):   # every mesh is in there twice: to look at, and to touch
            found[part].append(P)
    return {part: tuple(pieces) for part, pieces in found.items()}


def _mesh(name: str) -> np.ndarray:
    """(n, 3, 3) the corners of every triangle of a binary STL file, mm."""
    triangle = np.dtype([("normal", "<3f4"), ("corners", "<9f4"), ("spare", "<u2")])
    return np.fromfile(MODEL / "assets" / name, triangle, offset=84)["corners"].reshape(-1, 3, 3).astype(float) * 1000.0


def _directions(n: int = 300) -> np.ndarray:
    """(n, 3) directions spread evenly over a ball."""
    k = np.arange(n) + 0.5
    up, around = 1 - 2 * k / n, pi * (1 + sqrt(5)) * k
    return np.stack([np.cos(around) * np.sqrt(1 - up * up), np.sin(around) * np.sqrt(1 - up * up), up], 1)


def _outermost(points: np.ndarray, ways: np.ndarray) -> np.ndarray:
    """Which of these points reach farthest in at least one of these directions."""
    return np.unique((ways @ points.T).argmax(1))


def lowest_tips(open_mm: float) -> np.ndarray:
    """(n, 3) the few points of the claw at this opening of which one is the lowest, however it leans."""
    claw, ways = fingers(open_mm), _directions()
    return _locked(claw[_outermost(claw, ways[ways[:, 2] > 0.3])])


def _cut(triangles: np.ndarray, cuts: tuple[float, ...]) -> tuple[np.ndarray, ...]:
    """A mesh cut across its z at these places: of each piece the corners of its convex hull."""
    a, b = triangles.reshape(-1, 3), np.roll(triangles, -1, 1).reshape(-1, 3)
    pieces = []
    for low, high in zip(cuts, cuts[1:]):
        points = [a[(a[:, 2] >= low) & (a[:, 2] <= high)]]
        for z in (low, high):
            m = (a[:, 2] - z) * (b[:, 2] - z) < 0
            points.append(a[m] + (b[m] - a[m]) * ((z - a[m, 2]) / (b[m, 2] - a[m, 2]))[:, None])
        P = np.concatenate(points)
        pieces.append(_locked(P[_outermost(P, _directions())]))
    return tuple(pieces)


def _outside(pieces: tuple[np.ndarray, ...], step: float = 2.0) -> np.ndarray:
    """Points on the outside of these bodies together: where straight lines `step` mm apart, along x, y and z, go into each and come
    out again, and its corners. What lies inside another body is left out."""
    faces = [ConvexHull(P).equations for P in pieces]
    points, outward = [], []
    for P, F in zip(pieces, faces):
        points.append(P)
        outward.append((P - P.mean(0)) / np.linalg.norm(P - P.mean(0), axis=1)[:, None])
        for k in range(3):
            i, j = (k + 1) % 3, (k + 2) % 3
            u, v = (g.ravel() for g in np.meshgrid(*(np.arange(P[:, m].min() + 0.3, P[:, m].max(), step) for m in (i, j))))
            slope = F[:, k]
            crosses = np.abs(slope) > 1e-9
            at = -(np.outer(u, F[:, i]) + np.outer(v, F[:, j]) + F[:, 3])[:, crosses] / slope[crosses]
            leaves, enters = np.where(slope[crosses] > 0, at, np.inf), np.where(slope[crosses] < 0, at, -np.inf)
            hit = enters.max(1) < leaves.min(1)
            for t, face in ((leaves.min(1), leaves.argmin(1)), (enters.max(1), enters.argmax(1))):
                Q = np.empty((len(u), 3))
                Q[:, i], Q[:, j], Q[:, k] = u, v, t
                points.append(Q[hit])
                outward.append(F[crosses][face[hit], :3])
    Q, n = np.concatenate(points), np.concatenate(outward)
    inside = np.zeros(len(Q), bool)
    for F in faces:
        inside |= ((Q + 0.2 * n) @ F[:, :3].T + F[:, 3]).max(1) < 0
    return Q[~inside]


def _thin(points: np.ndarray, n: int, spacing: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """`n` of these: first every one that can be the lowest when the part leans, then always the one farthest from all that were
    picked, in units of `spacing` (points -> one number each, 1 = fine)."""
    ways = _directions()
    picked = list(_outermost(points, ways[ways[:, 2] > 0.5]))
    fine = spacing(points)
    far = np.min([np.linalg.norm(points - points[i], axis=1) for i in picked], 0) / fine
    while len(picked) < n:
        picked.append(int(far.argmax()))
        far = np.minimum(far, np.linalg.norm(points - points[picked[-1]], axis=1) / fine)
    return points[picked]


def _locked(a: np.ndarray) -> np.ndarray:
    """An array that is handed out many times and that nobody may change."""
    a = np.ascontiguousarray(a)
    a.flags.writeable = False
    return a
