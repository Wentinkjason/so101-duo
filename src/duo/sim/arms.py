"""The arms and blocks as MuJoCo models, built from the published SO-101 files (models/so101) and duo.toml."""
from __future__ import annotations

import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from functools import lru_cache
from math import cos, sin
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from duo import kinematics
from duo.config import MARGIN, COUNTS_PER_RAD, ArmConfig, Config
from duo.sim import servos
from duo.world import Desk, Kind, Solid, Thing, height

MODEL = Path(__file__).parents[1] / "models" / "so101"
SERVOS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
"""the joints' names in the published model, in the order of our ids"""
PARTS = {"base": "base", "shoulder": "shoulder", "upper_arm": "upper arm", "lower_arm": "forearm", "wrist": "wrist",
         "gripper": "hand", "moving_jaw_so101_v1": "thumb"}
"""what its bodies are called in here"""
FROM_URDF = np.array([[0.0, -1, 0], [0, 0, 1], [-1, 0, 0]])
"""the URDF's x, y, z (columns) in the arm's own frame, and where its origin lies there"""
URDF_AT = np.array([0.0, 0.0, kinematics.AXLE + 38.8353])
TO_MUJOCO = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
"""a direction in the desk's frame -> the same one in MuJoCo's world, where up is z"""

# Where the jaws are cut, mm: the finger by height over the tool point, just above each step of its inner face and then twice
# through the housing; the thumb along its own length, at its steps and then evenly.
FINGER_CUTS = (-6.5, 3.75, 13.75, 33.45, 53.1, 61.5, 76.0, 99.2)
THUMB_CUTS = (-82.1, -70.9, -60.9, -45.0, -28.0, -12.0, 10.1)
FINGER_PIECES = 5
"""how many of the finger's pieces are finger; the rest is the housing behind it"""
PICTURE = (2400, 1400)
"""pixels: the largest picture that can be drawn"""
MARKERS, MARKER_SHARE = cv2.aruco.DICT_4X4_50, 0.75
"""which set the printed markers are from, and how much of a box's face one covers, its black border included; of a disc less"""
COLOURS = {"left": "0.16 0.36 0.75 1", "right": "0.95 0.75 0.10 1"}
LEFT, RIGHT, THING = 1, 2, 4
"""who may touch whom: an arm everything but itself"""


@dataclass(frozen=True)
class Truth:
    """How the simulated arms and blocks REALLY are, as against what the config believes. Tests set these to find out whether
    the code can live with an arm that isn't what it thinks it is."""

    zero_off: dict[str, tuple[float, float, float, float, float]] = field(default_factory=dict)
    """arm -> how far off each joint's zero is, rad: where the config says 0, the joint truly stands at this angle"""
    lag: tuple[float, ...] | None = None
    """seconds each joint trails, in proportion to its speed and nothing else. None = just as the config's own lag model has
    it"""
    friction_wood: float = 0.30
    friction_desk: float = 0.12
    friction_pads: float = 0.18
    gap: float = 0.0
    """the chance of a tick that comes 20 ms late"""


def model_xml(config: Config, desk: Desk, truth: Truth, *, looks: bool = False) -> str:
    """One MuJoCo model: both arms, every block on the desk, everything fixed.

    The arm is the published model with three changes: the two jaws touch with the pieces of `pads` instead of one hull each,
    the motors are driven by duo.sim.servos, and the joints stop where this arm's stops are. With `looks` the same world for
    pictures: the printed parts as they look, and the markers on the blocks. Without, only what can touch something."""
    root = ET.parse(MODEL / "so101_new_calib.xml").getroot()
    root.find("compiler").set("meshdir", str(MODEL / "assets"))
    _add(root, "option", timestep=0.001, integrator="implicitfast", cone="elliptic", impratio=10, noslip_iterations=5)
    _add(root, "size", memory="64M")
    visual = _add(root, "visual")
    _add(visual, "global", offwidth=PICTURE[0], offheight=PICTURE[1])
    _add(visual, "headlight", ambient="0.45 0.45 0.45", diffuse="0.1 0.1 0.1", specular="0 0 0")
    root.remove(root.find("actuator"))
    assets, world = root.find("asset"), root.find("worldbody")
    for jaw in ("finger", "thumb"):
        for n, piece in enumerate(pads(jaw)):
            _add(assets, "mesh", name=f"{jaw} {n}", vertex=piece)
    arm_model = world.find("body")
    world.remove(arm_model)
    for name, arm in config.arms.items():
        world.append(_arm(arm_model, name, arm, truth, looks))
    _desk_top(world, config, truth)
    fixed = {s.name: s for s in (*config.desk.fixed, *desk.fixed)}
    for s in fixed.values():
        _solid(world, s, truth)
    kinds = {**config.kinds, **{k.name: k for k in desk.kinds}}
    for thing in desk.things:
        _block(world, kinds[thing.kind], thing, truth, looks)
    _add(world, "light", pos="0.5 -0.2 2.5", dir="-0.25 0.1 -1", directional="true", diffuse="0.45 0.45 0.45",
         specular="0.1 0.1 0.1")
    used = {geom.get("mesh") for geom in root.iter("geom")}
    for mesh in list(assets.findall("mesh")):
        if (mesh.get("name") or Path(mesh.get("file")).stem) not in used:
            assets.remove(mesh)
    return ET.tostring(root, encoding="unicode")


@lru_cache
def pads(jaw: str) -> Sequence[tuple[float, ...]]:
    """The finger and the thumb cut into pieces along their length, so that they hold a block the way the real ones do: by the
    pad, leaning on the step above it. Each piece as its corner points one after the other (x, y, z, x, y, z, ..., m), in the
    frame of the body it belongs to. The finger's pieces go on into the housing behind it."""
    if jaw == "finger":
        # The printed part lies upside down in the hand's frame; the tool point is 98.13 mm below the frame's origin.
        corners = _stl("wrist_roll_follower_so101_v1.stl") * (1, -1, -1) + (0, -0.218214, 0.949706)
        axis, cuts = 2, [up - 98.1274 for up in FINGER_CUTS]
    elif jaw == "thumb":
        corners = _stl("moving_jaw_so101_v1.stl") + (0, 0, 18.9)
        axis, cuts = 1, list(THUMB_CUTS)
    else:
        raise ValueError('a jaw is "finger" or "thumb"')
    return [tuple((_between(corners, axis, a, b) / 1000).round(6).reshape(-1).tolist()) for a, b in zip(cuts, cuts[1:])]


def pose_in_mujoco(P: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A place (mm) and axes (columns) in the desk's frame -> position (m) and quaternion in MuJoCo's world."""
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, (TO_MUJOCO @ R).reshape(-1))
    return TO_MUJOCO @ np.asarray(P, float) / 1000, quat


def block_axes(thing: Thing) -> np.ndarray:
    """(3, 3) a block's long, wide and thick direction as columns in the desk's frame, from the way it lies."""
    c, s = cos(thing.yaw), sin(thing.yaw)
    along, across, up = np.array([c, 0.0, s]), np.array([-s, 0.0, c]), np.array([0.0, 1.0, 0.0])
    axes = {"flat": (along, -across, up), "edge": (along, up, across), "end": (up, along, -across)}[thing.up]
    R = np.stack(axes, 1)
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    if thing.tilt:
        # Its top leans toward tilt_to: turned about the level line across that.
        k = np.array([sin(thing.tilt_to), 0.0, -cos(thing.tilt_to)])
        K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        R = (np.eye(3) + sin(thing.tilt) * K + (1 - cos(thing.tilt)) * K @ K) @ R
    return R


# ------------------------------------------------------------------ the pieces of the model
def _arm(published: ET.Element, name: str, arm: ArmConfig, truth: Truth, looks: bool) -> ET.Element:
    """One arm where it stands, every name in it begun with "left " or "right "."""
    body = deepcopy(published)
    pos, quat = pose_in_mujoco(arm.base.to_desk(URDF_AT), arm.base.axes @ FROM_URDF)
    body.set("pos", _text(pos))
    body.set("quat", _text(quat))
    mine = {"contype": LEFT if name == "left" else RIGHT, "conaffinity": (RIGHT if name == "left" else LEFT) | THING}
    off = np.array(truth.zero_off.get(name, (0.0,) * 5))
    ends = np.stack([arm.low + off - MARGIN / COUNTS_PER_RAD, arm.high + off + MARGIN / COUNTS_PER_RAD], 1)
    motors = servos.inertia(arm.lag if truth.lag is None else np.zeros((5, 8)))
    for site in body.iter("site"):
        site.set("name", f"{name} {site.get('name')}")
    for part in body.iter("body"):
        what = PARTS[part.get("name")]
        part.set("name", f"{name} {what}")
        joint = part.find("joint")
        if joint is not None:
            k = SERVOS.index(joint.get("name"))
            joint.attrib.pop("class")
            own = {"armature": motors[k], "range": ends[k]} if k < 5 else {"armature": 0.005, "range": (-0.35, 1.745)}
            for key, value in {"name": f"{name} {SERVOS[k]}", "damping": 0, "frictionloss": 0, "limited": "true", **own}.items():
                joint.set(key, _text(value))
        n = 0
        for geom in list(part.findall("geom")):
            mesh = geom.get("mesh")
            if geom.get("class") == "visual":
                if not looks:
                    part.remove(geom)
                elif not mesh.startswith("sts3215"):
                    geom.attrib.pop("material", None)
                    geom.set("rgba", COLOURS.get(name, "0.7 0.7 0.7 1"))
            elif mesh.startswith(("wrist_roll_follower", "moving_jaw")):
                part.remove(geom)
            else:
                for key, value in {"name": f"{name} {what}/{n}", **mine}.items():
                    geom.set(key, _text(value))
                n += 1
        if what in ("hand", "thumb"):
            jaw = "finger" if what == "hand" else "thumb"
            for n in range(len(pads(jaw))):
                own = jaw if jaw == "thumb" or n < FINGER_PIECES else "hand"
                _add(part, "geom", name=f"{name} {own}/pad {n}", type="mesh", mesh=f"{jaw} {n}", group=3, condim=4, priority=1,
                     friction=(truth.friction_pads, 0.005, 0.0001), solref="0.005 1", solimp="0.95 0.99 0.001", **mine)
        elif what == "base":
            _add(part, "geom", name=f"{name} base/0", type="box", pos="0.0168 0 0.0336", size="0.048 0.036 0.036", group=3,
                 **mine)
    return body


def _desk_top(world: ET.Element, config: Config, truth: Truth) -> None:
    """The desk as a slab, its top at height 0. Slick: what is let go of askew slides."""
    low, high = np.min(config.desk.outline, 0) / 1000, np.max(config.desk.outline, 0) / 1000
    x, z = (low + high) / 2
    _add(world, "geom", name="desk", type="box", pos=(x, -z, -0.05), size=(*(high - low) / 2, 0.05), rgba="0.82 0.74 0.62 1",
         friction=(truth.friction_desk, 0.005, 0.0001), priority=2, condim=4, contype=THING, conaffinity=LEFT | RIGHT | THING,
         solref="0.005 1", solimp="0.95 0.99 0.001")


def _solid(world: ET.Element, s: Solid, truth: Truth) -> None:
    """Something that never moves."""
    pos, quat = pose_in_mujoco(np.array([s.x, s.foot + s.high / 2, s.z]), _turned(s.yaw))
    size = (s.long / 2000, s.high / 2000) if s.round else (s.long / 2000, s.wide / 2000, s.high / 2000)
    _add(world, "geom", name=s.name, type="cylinder" if s.round else "box", pos=pos, quat=quat, size=size,
         rgba="0.5 0.5 0.55 1", friction=(truth.friction_wood, 0.005, 0.0001), contype=THING, conaffinity=LEFT | RIGHT | THING)


def _block(world: ET.Element, kind: Kind, thing: Thing, truth: Truth, looks: bool) -> None:
    """Something that can be picked up. `foot` is the height of its lowest point."""
    R, half = block_axes(thing), np.array(kind.size) / 2
    lifted = height(kind, thing.up) / 2 if not thing.tilt else float(np.abs(R[1]) @ half)
    pos, quat = pose_in_mujoco(np.array([thing.x, thing.foot + lifted, thing.z]), R)
    body = _add(world, "body", name=thing.name, pos=pos, quat=quat)
    _add(body, "freejoint")
    size = (half[0] / 1000, half[2] / 1000) if kind.round else half / 1000
    colour = "0.80 0.62 0.42 1" if kind.tag is None else "0.93 0.93 0.91 1"
    _add(body, "geom", name=f"{thing.name}/0", type="cylinder" if kind.round else "box", size=size, mass=kind.grams / 1000,
         rgba=colour, friction=(truth.friction_wood, 0.005, 0.0001), condim=4, contype=THING, conaffinity=LEFT | RIGHT | THING,
         solref="0.005 1", solimp="0.95 0.99 0.001")
    if looks and kind.tag is not None:
        _marker(body, kind)


def _marker(body: ET.Element, kind: Kind) -> None:
    """The printed marker on a block's square face, drawn with thin black tiles: nothing that could touch anything. Turned on
    the block by kind.tag_turn, and otherwise the right way up when the block's yaw is 0 and one looks down on it."""
    cells = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(MARKERS), kind.tag, 6) == 0
    long, wide, thick = kind.size
    on_top = long == wide                         # else it stands on its end, and the marker is up there
    side = (0.6 if kind.round else MARKER_SHARE) * (wide if on_top else thick)
    along, across, up = np.eye(3) if on_top else np.eye(3)[[1, 2, 0]]      # of the face, in the block's own axes
    across = -across                              # the block's wide direction points away from the arms when it lies flat
    c, s = cos(kind.tag_turn), sin(kind.tag_turn)
    right, down = c * along + s * across, c * across - s * along
    for row, line in enumerate(cells):
        for column in np.flatnonzero(line):
            at = ((column - 2.5) * right + (row - 2.5) * down) * side / 6 + up * (thick if on_top else long) / 2
            size = np.where(up == 1, 0.05, 1.02 * side / 12)      # a hair larger than a cell: no white between two
            _add(body, "geom", type="box", pos=at / 1000, quat=_about(up, -kind.tag_turn), size=size / 1000, mass=0,
                 contype=0, conaffinity=0, rgba="0.05 0.05 0.05 1")


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    """The quaternion of a turn by this angle about a block's own axis."""
    return np.r_[cos(angle / 2), sin(angle / 2) * axis]


def _turned(yaw: float) -> np.ndarray:
    """Axes (columns) of a box that lies with this yaw: along, across, and up last, as MuJoCo's boxes and cylinders want it."""
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, s, 0.0], [0.0, 0.0, 1.0], [s, -c, 0.0]])


def _add(parent: ET.Element, tag: str, **attributes: object) -> ET.Element:
    return ET.SubElement(parent, tag, {key: _text(value) for key, value in attributes.items()})


def _text(value: object) -> str:
    """A value the way MuJoCo reads it."""
    if isinstance(value, str):
        return value
    return " ".join(f"{v:.7g}" for v in value) if isinstance(value, Iterable) else f"{value:.7g}"


def _stl(name: str) -> np.ndarray:
    """(triangles, 3 corners, xyz) of a part, mm."""
    data = (MODEL / "assets" / name).read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    layout = np.dtype([("normal", "<3f4"), ("corners", "<9f4"), ("spare", "<u2")])
    return np.frombuffer(data, layout, count, 84)["corners"].reshape(-1, 3, 3).astype(float) * 1000


def _between(corners: np.ndarray, axis: int, low: float, high: float) -> np.ndarray:
    """The corner points of the smallest convex shape round the part of a mesh between two planes across an axis."""
    points = corners.reshape(-1, 3)
    found = [points[(points[:, axis] >= low) & (points[:, axis] <= high)]]
    for cut in (low, high):                       # and where its edges go through the two planes
        for a, b in ((0, 1), (1, 2), (2, 0)):
            p, q = corners[:, a], corners[:, b]
            through = (p[:, axis] - cut) * (q[:, axis] - cut) < 0
            p, q = p[through], q[through]
            found.append(p + (q - p) * ((cut - p[:, axis]) / (q[:, axis] - p[:, axis]))[:, None])
    points = np.unique(np.vstack(found).round(1), axis=0)
    return points[ConvexHull(points).vertices]
