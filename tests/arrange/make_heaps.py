"""Makes heaps.json: random heaps of logs as physics lays them down. Logs dropped one after the other, or a little tower that somebody has
knocked over, mostly in front of the left arm, sometimes in front of the right one, often half on the turning holder.

    python tests/arrange/make_heaps.py [how many]

Only needed to make new ones: the file is part of the repository, so that everybody tests with the same two hundred."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

HALF = np.array([75.0, 25.0, 15.0]) / 2000.0
"""half a log, m: long, wide, thick"""
HOLDER = (147.6, -173.6, 102.5)
TOWER = [(-33, 0, 90, 0, "edge"), (33, 0, 90, 0, "edge"), (0, -32.5, 0, 25, "edge"), (0, -1.5, 0, 25, "edge"), (0, 32.5, 0, 25, "edge"), (-15, 0, 90, 50, "flat"),
         (15, 0, 90, 50, "flat"), (0, -20, 0, 65, "edge"), (0, 20, 0, 65, "edge"), (-14, 0, 90, 90, "flat"), (14, 0, 90, 90, "flat"), (0, 0, 0, 105, "flat")]
"""x, z, yaw, foot, up of what gets knocked over, from the bottom; a small heap only gets the first few"""


def scene(n: int, holder: bool) -> str:
    """The desk's x, -z and y are MuJoCo's x, y and z, in metres. The feet of the two arms are boxes."""
    logs = "".join(f'<body name="log{i}" pos="{3 + i} 0 1"><freejoint/><geom type="box" size="{HALF[0]} {HALF[1]} {HALF[2]}" mass="0.017" '
                   'friction="0.35 0.003 0.0001" solref="0.004 1" solimp="0.95 0.99 0.0005"/></body>' for i in range(n))
    there = "".join(f'<geom type="box" pos="{x} -0.05 0.1" size="0.05 0.065 0.1"/>' for x in (0.0, 0.2885))
    if holder:
        x, z, r = HOLDER
        there += f'<geom type="cylinder" pos="{x / 1000} {-z / 1000} 0.0065" size="{r / 1000} 0.0065"/>'
        for a in np.radians(30 + 60 * np.arange(6)):
            there += (f'<geom type="box" pos="{(x - 67 * math.sin(a)) / 1000} {-(z + 67 * math.cos(a)) / 1000} 0.0149" euler="0 0 {-math.degrees(a)}" '
                      'size="0.0265 0.0265 0.0149"/>')
    return ('<mujoco><option timestep="0.001" iterations="60"/><worldbody><geom type="plane" size="2 2 0.1" friction="0.25 0.003 0.0001"/>'
            f"{there}{logs}</worldbody></mujoco>")


def turned(yaw: float, up: str, tip: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """A quaternion: on this side, turned by this yaw (which runs the other way round here), tipped a little about x and y."""
    side = {"flat": np.eye(3), "edge": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float), "end": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)}[up]
    c, s, (ca, sa), (cb, sb) = math.cos(-yaw), math.sin(-yaw), *((math.cos(t), math.sin(t)) for t in tip)
    R = np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ side
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


class Heap:
    def __init__(self, n: int, holder: bool) -> None:
        self.model = mujoco.MjModel.from_xml_string(scene(n, holder))
        self.data, self.n, self.there = mujoco.MjData(self.model), n, []

    def put(self, i: int, x: float, z: float, high: float, q: np.ndarray, down: float = 0.0) -> None:
        self.data.qpos[7 * i:7 * i + 3], self.data.qpos[7 * i + 3:7 * i + 7] = (x / 1000, -z / 1000, high / 1000), q
        self.data.qvel[6 * i:6 * i + 6] = (0, 0, -down, 0, 0, 0)
        self.there.append(i)
        for j in range(self.n):                   # whoever isn't there yet waits far away
            if j not in self.there:
                self.data.qpos[7 * j:7 * j + 7], self.data.qvel[6 * j:6 * j + 6] = (3 + j, 0, 0.0075, 1, 0, 0, 0), 0

    def run(self, seconds: float) -> None:
        for _ in range(int(seconds * 1000)):
            mujoco.mj_step(self.model, self.data)

    def settle(self) -> None:
        for _ in range(3000):
            if np.abs(self.data.qvel).max() < 0.01:
                return
            mujoco.mj_step(self.model, self.data)

    def logs(self) -> list[list]:
        """x, z, yaw, up, foot, tilt, tilt_to of each; mm and degrees."""
        found = []
        for i in self.there:
            p, R = self.data.qpos[7 * i:7 * i + 3] * 1000, np.zeros(9)
            mujoco.mju_quat2Mat(R, self.data.qpos[7 * i + 3:7 * i + 7])
            R = R.reshape(3, 3)
            k = int(np.abs(R[2]).argmax())
            top, along = R[:, k] * np.sign(R[2, k]), R[:, 1 if k == 0 else 0]
            tilt, foot = math.degrees(math.acos(min(1.0, top[2]))), p[2] - np.abs(R[2]) @ HALF * 1000
            crooked = tilt > 2.5
            found.append([round(float(p[0]), 1), round(float(-p[1]), 1), round(math.degrees(math.atan2(-along[1], along[0])), 1), ("end", "edge", "flat")[k],
                          round(float(foot), 1) if foot > 1.2 else 0.0, round(tilt, 1) if crooked else 0.0, round(math.degrees(math.atan2(-top[1], top[0])), 1) if crooked else 0.0])
        return found


def make(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    right, x = rng.random() < 0.25, rng.uniform(-90, 40)
    x, z = 288.5 - x if right else x, rng.uniform(-185, -115)
    holder, n, knocked = bool(rng.random() < 0.7), int(rng.integers(6, 13)), rng.random() < 0.45
    heap = Heap(n, holder)
    if knocked:
        turn = rng.choice([0, math.pi / 2]) + rng.normal(0, 0.05)
        c, s = math.cos(turn), math.sin(turn)
        for i, (a, b, yaw, foot, up) in enumerate(TOWER[:n]):
            heap.put(i, x + c * a - s * b, z + s * a + c * b, foot + (7.5 if up == "flat" else 12.5) + 0.3, turned(math.radians(yaw) + turn, up))
        heap.run(0.3)
        hit, way, fast = int(rng.integers(0, n)), rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.3)
        for i in range(n):
            if i == hit or heap.data.qpos[7 * i + 2] > 0.02:
                heap.data.qvel[6 * i:6 * i + 2] += np.array([math.cos(way), math.sin(way)]) * fast * rng.uniform(0.3, 1)
        heap.run(2.0)
    else:
        wide = rng.uniform(28, 65)
        for i in range(n):
            up = rng.choice(["flat", "edge", "end"], p=[0.62, 0.33, 0.05])
            high = max([0.0, *(heap.data.qpos[7 * j + 2] * 1000 for j in heap.there)]) + 45
            heap.put(i, x + rng.normal(0, wide), z + rng.normal(0, 0.7 * wide), high, turned(rng.uniform(0, math.pi), up, tuple(rng.normal(0, 0.12, 2))), down=0.2)
            heap.run(0.45)
        heap.run(1.2)
    heap.settle()
    return {"seed": seed, "how": "knocked" if knocked else "dropped", "wheel": holder, "logs": heap.logs()}


if __name__ == "__main__":
    rows = [json.dumps(make(seed), separators=(",", ":")) for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 200)]
    (Path(__file__).parent / "heaps.json").write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8", newline="\n")
