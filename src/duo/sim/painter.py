"""Pictures of the simulated desk, taken from where the real camera hangs."""
from __future__ import annotations

from math import atan, degrees

import cv2
import mujoco
import numpy as np

from duo.config import Config
from duo.sim.arms import PICTURE, Truth, model_xml
from duo.world import Desk

REAL = (1920, 1080)
"""pixels of the camera that the map in duo.measured.toml belongs to"""


class Painter:
    """One camera over one desk. It has a model of its own, with the printed parts as they look: the physics does without them.

    Two pictures from the same spot differ only by how the camera is turned and how far it zooms, and for that one flat
    mapping is enough, whatever stands on the desk. So the desk is drawn by a camera that hangs in the real one's place and
    looks straight down, and the picture is then pulled into the shape that the real one's map says."""

    def __init__(self, config: Config, desk: Desk, truth: Truth) -> None:
        self.model = mujoco.MjModel.from_xml_string(model_xml(config, desk, truth, looks=True))
        self.data = mujoco.MjData(self.model)
        to_desk, self.lens = _camera(config)
        """(3, 3) pixel of the real camera -> x, z on the desk, mm; and x, height, z of its lens"""
        around = _through(to_desk, np.array([[0, 0], [REAL[0], 0], [0, REAL[1]], REAL], float)) - self.lens[[0, 2]]
        self.zoom = min(PICTURE[k] / 2 / np.abs(around[:, k]).max() for k in (0, 1))
        """pixels a mm: as many as leave all of the real picture in this one"""
        straight = np.array([[1 / self.zoom, 0, self.lens[0] - PICTURE[0] / 2 / self.zoom],
                             [0, 1 / self.zoom, self.lens[2] - PICTURE[1] / 2 / self.zoom], [0, 0, 1]])
        self.pull = np.linalg.inv(to_desk) @ straight
        self.model.vis.global_.fovy = degrees(2 * atan(PICTURE[1] / 2 / self.zoom / self.lens[1]))
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.lookat[:] = np.array([self.lens[0], -self.lens[2], 0]) / 1000
        self.camera.distance, self.camera.azimuth, self.camera.elevation = self.lens[1] / 1000, 90, -90
        self.show = mujoco.MjvOption()
        self.show.geomgroup[:] = [1, 1, 1, 0, 0, 0]      # group 3 is what touches, and isn't seen
        self._renderer: mujoco.Renderer | None = None

    def paint(self, qpos: np.ndarray, width: int, height: int) -> np.ndarray:
        """The desk with every joint and every block where `qpos` has it. Blue green red."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, PICTURE[1], PICTURE[0])
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        self._renderer.update_scene(self.data, self.camera, self.show)
        drawn = cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)
        smaller = np.diag([width / REAL[0], height / REAL[1], 1.0])
        return cv2.warpPerspective(drawn, smaller @ self.pull, (width, height), flags=cv2.INTER_AREA)


def _camera(config: Config) -> tuple[np.ndarray, np.ndarray]:
    """The camera of the config; one that hangs over the middle of the desk, 1.2 m up, when nobody has measured it yet."""
    numbers = config.camera.map
    if all(key in numbers for key in ("h", "height", "below")):
        to_desk = np.append(np.ravel(numbers["h"]), 1.0).reshape(3, 3)
        x, z = _through(to_desk, np.array([numbers["below"]], float))[0]
        return to_desk, np.array([x, float(numbers["height"]), z])
    low, high = np.min(config.desk.outline, 0), np.max(config.desk.outline, 0)
    x, z = (low + high) / 2
    scale = 1.05 * max((high - low) / REAL)
    to_desk = np.array([[scale, 0, x - scale * REAL[0] / 2], [0, scale, z - scale * REAL[1] / 2], [0, 0, 1]])
    return to_desk, np.array([x, 1200.0, z])


def _through(m: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Points (n, 2) through a plane-to-plane map (3, 3)."""
    out = points @ m[:, :2].T + m[:, 2]
    return out[:, :2] / out[:, 2:]
