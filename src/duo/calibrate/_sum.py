"""For calibrate.camera: the one camera for which everything in a picture fits best.

A camera is taken as what it is, a lens of some length that hangs somewhere and looks down, perhaps not quite straight. That are nine
numbers. To them come all those nobody knows either: where each block lies, how far off the desk was typed in, how much larger bright
things look than they are. They are chosen together, by least squares, and how far each may well be off goes in as well. What lies far
off all the same belongs to something else, a shadow or a cable, and loses its say.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import atan2, cos, exp, hypot, log, pi, sin

import numpy as np
from scipy.optimize import least_squares

from duo.calibrate._seen import Seen
from duo.config import Config
from duo.eyes import tags
from duo.eyes._box import PARTS
from duo.eyes._scene import like_a_log
from duo.eyes.camera import CameraMap, _through
from duo.world import Thing, outline

SIDE, FOOT, EDGE, MARK, RIM = 0.35, 0.6, 0.3, 0.3, 0.3
"""how exact one of these is seen, mm: a whole side of a block, the line of its foot, an edge of the desk, a marker's corner, the turning
holder's rim. Shadows do that; the camera's noise alone would be a tenth of it"""
TYPED, SQUARE, SIZES, GLOW = 5.0, 1.0, 0.3, 0.5
"""mm: how exact people measure a desk; how much out of line an edge of it can be from end to end; how exact people measure blocks; and by
how much a block may look larger than it is because it is bright, or smaller because its edges are round"""
LENS, SCALE, WEBCAM = 0.08, 2.5, (0.7, 0.12)
"""when there is a map already: how far the lens's length may be off, as a share, and how many mm longer or shorter half a metre may be than
it says. And for a first map: how long a webcam's lens is, as a share of the picture's width, and how much they differ"""
CENTRE = 25.0
"""pixels from the picture's middle to where the lens really looks straight ahead: cheap cameras are off by so much"""
STRIP, ALONE = 3.0, 25.0
"""a bright block of which more than so many pixels of a side show beside its top has no clear rim on that side; only where so many mm in
front of it are bare can its foot be seen, and then the two are told apart"""
HALF = 500.0
"""mm: turns and scales are counted as what they make so far from the middle"""


class Lens:
    """Nine numbers that make the eleven of a CameraMap, and can't make any that no camera has. All of them are 0 at the start, and 1 of
    each moves something by about a mm."""

    def __init__(self, start: CameraMap, size: tuple[int, int]) -> None:
        self.middle = np.array([(size[1] - 1) / 2, (size[0] - 1) / 2])
        at = start.to_desk(self.middle + np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]], float))
        right, down = (at[1] - at[3]) / 2, (at[2] - at[4]) / 2
        self.mirrored = float(np.sign(right[0] * down[1] - right[1] * down[0]))
        self.mm, self.high, self.turn, self.at = float(np.hypot(*right) + np.hypot(*down)) / 2, start.height, atan2(right[1], right[0]), at[0]
        tilt = start._down[2, :2] * self.high / self.mm
        self.tilt, self.centre = tilt / (1 + self.middle @ start._down[2, :2]), start.below - tilt * self.high / self.mm - self.middle

    def hangs(self, q: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, float, np.ndarray]:
        """-> pixel to desk top (3, 3); the lens's height, and its x and z; its length in pixels; and where it looks straight ahead, pixels
        from the picture's middle."""
        mm, high, turn = self.mm * exp(q[0] / HALF), self.high * exp(q[1] / 100), self.turn + q[2] / HALF
        a, b = self.tilt + q[3:5] / HALF
        centre, length, c, s = self.centre + q[7:9], high / mm, cos(turn), sin(turn)
        u, v = self.middle + centre
        ray = np.array([[1, 0, -a], [0, 1, -b], [a, b, 1]]) @ np.array([[1 / length, 0, -u / length], [0, 1 / length, -v / length], [0, 0, 1]])
        flat = np.array([[high * c, -high * s * self.mirrored, 0], [high * s, high * c * self.mirrored, 0], [0, 0, 1]]) @ ray
        lens = self.at + q[5:7] - _through(flat, self.middle)                # so that turning it doesn't move what is in the picture's middle
        return np.array([[1, 0, lens[0]], [0, 1, lens[1]], [0, 0, 1]]) @ flat, high, lens, length, centre

    def map(self, q: np.ndarray) -> CameraMap:
        down, high, lens, *_ = self.hangs(q)
        down = down / down[2, 2]
        return CameraMap({"h": down.ravel()[:8], "height": high, "below": _through(np.linalg.inv(down), lens)})


@dataclass(frozen=True)
class Solved:
    """What comes out."""

    map: CameraMap
    blocks: list[Thing]
    marks: dict[int, tuple[float, float, float, float]]
    """number -> x, z, yaw, size"""
    off: dict[str, np.ndarray]
    """mm that everything which counted is off, by what it is: block, edge, mark, rim"""
    unsure: dict[str, float]
    """how far off these may still be: height (mm), scale and crooked (mm at half a metre from the middle)"""
    desk: np.ndarray
    """by how many mm each edge of the desk lies farther out than it was typed in; nan where it wasn't seen"""


def solve(seen: Seen, start: CameraMap, config: Config, *, known: Mapping[int, Sequence[float]] | None = None, before: CameraMap | None = None) -> Solved:
    """`start`: where to begin; `known`: where markers on the desk were when they were measured last (x, z, yaw, size); `before`: the map
    from then."""
    return _Sum(seen, start, config, known or {}, before).solved()


class _Sum:
    """All unknowns in one list, `p`, in mm."""

    def __init__(self, seen: Seen, start: CameraMap, config: Config, known: Mapping[int, Sequence[float]], before: CameraMap | None) -> None:
        self.seen, self.start, self.config, self.before, self.lens = seen, start, config, before, Lens(start, seen.size)
        self.corners = np.array(config.desk.outline, float)
        self.kinds = sorted({t.kind for t in seen.blocks})
        self.known, self.fresh = [n for n in seen.marks if n in known], [n for n in seen.marks if n not in known]
        self.part, self.n = {}, 0
        for name, n in (("lens", 9), ("glow", 1), ("holder", 2), ("sizes", 3 * len(self.kinds)), ("edges", 2 * len(self.corners)),
                        ("marks", 4 * len(self.fresh)), ("blocks", 3 * len(seen.blocks))):
            self.part[name], self.n = slice(self.n, self.n + n), self.n + n
        self._blocks()
        self._desk()
        self._markers(known)

    # ---- what stays the same while it is solved
    def _blocks(self) -> None:
        """Every point seen on a side of a block: which block, which side, the pixel, how high it is, how far that side is from the block's
        middle, which of its sizes that is, and how exact it is."""
        rows, lens, scale = [], self.start._foot, self.start.scale()
        for b, t in enumerate(self.seen.blocks):
            kind, sizes = self.config.kinds[t.kind], {"flat": (0, 1, 2), "edge": (0, 2, 1), "end": (1, 2, 0)}[t.up]
            high, wood = kind.size[sizes[2]], like_a_log(kind)
            for side in range(4):
                way = np.array([cos(t.yaw + side * pi / 2), sin(t.yaw + side * pi / 2)])
                half, size = outline(kind, t.up)[side % 2] / 2, 3 * self.kinds.index(t.kind) + sizes[side % 2]
                at = np.array([t.x, t.z]) + way * half
                strip = (lens - at) @ way * high / (self.start.height - high - t.foot) * scale         # px of this side that show
                lines = self.seen.sides[b, side * PARTS:(side + 1) * PARTS]
                rim = lines[:, 2] > 0.3
                foot = rim & (lines[:, 5] > 0.3) & (not wood and t.foot == 0 and strip > 2 * STRIP and self._is_bare(at + way * ALONE, t))
                if not wood and strip > STRIP:
                    rim = foot
                for good, first, y, exact in ((rim, 0, t.foot + high, SIDE), (foot, 3, t.foot, FOOT)):
                    if good.sum() > PARTS / 2:      # one side is one thing seen, in however many places
                        rows += [(b, side, *lines[i, first:first + 2], y, half, size, exact * good.sum() ** 0.5) for i in np.flatnonzero(good)]
        r = np.array(rows, float).reshape(-1, 8)
        self.b, self.side, self.uv, self.y = r[:, 0].astype(int), r[:, 1], r[:, 2:4], r[:, 4:5]
        self.half, self.size, self.exact = r[:, 5], r[:, 6].astype(int), r[:, 7]
        self.boxes = np.array([(t.x, t.z, t.yaw) for t in self.seen.blocks], float).reshape(-1, 3)
        self.is_foot = self.y[:, 0] == np.array([t.foot for t in self.seen.blocks] or [0.0])[self.b]

    def _is_bare(self, spot: np.ndarray, t: Thing) -> bool:
        return all(hypot(o.x - spot[0], o.z - spot[1]) > ALONE + 0.4 * self.config.kinds[o.kind].size[0] for o in self.seen.blocks if o is not t)

    def _desk(self) -> None:
        """Every point seen on an edge of the desk: where the middle of that edge was typed in, which way is out, and along it."""
        a, b = self.corners, np.roll(self.corners, -1, 0)
        long = np.linalg.norm(b - a, axis=1, keepdims=True)
        way = (b - a) / long
        out = np.column_stack([way[:, 1], -way[:, 0]])
        out *= np.sign(((a - a.mean(0)) * out).sum(1))[:, None]
        self.k, self.edge_uv = self.seen.edges[:, 0].astype(int), self.seen.edges[:, 1:]
        self.edge_at, self.edge_out, self.edge_way = (a + b)[self.k] / 2, out[self.k], (way / long)[self.k]
        self.edge_exact = EDGE * (np.bincount(self.k, minlength=len(a))[self.k] / 2) ** 0.5

    def _markers(self, known: Mapping[int, Sequence[float]]) -> None:
        self.mark_uv = np.array([self.seen.marks[n] for n in (*self.known, *self.fresh)], float).reshape(-1, 2)
        guess = [known[n] for n in self.known]
        for n in self.fresh:
            square = self.start.to_desk(self.seen.marks[n])
            guess.append((*square.mean(0), tags.turn(square), np.linalg.norm(np.roll(square, -1, 0) - square, axis=1).mean()))
        self.mark_at = np.array(guess, float).reshape(-1, 4)

    # ---- the unknowns, as what they are
    def boxes_at(self, p: np.ndarray) -> np.ndarray:
        """(blocks, 3): x, z, yaw"""
        return self.boxes + p[self.part["blocks"]].reshape(-1, 3) * (1, 1, 1 / 30)

    def marks_at(self, p: np.ndarray) -> np.ndarray:
        """(n, 4): x, z, yaw, size; those whose places were known come first and stay there"""
        out = self.mark_at.copy()
        out[len(self.known):] += p[self.part["marks"]].reshape(-1, 4) * (1, 1, 1 / 30, 1)
        return out

    def errors(self, p: np.ndarray) -> dict[str, np.ndarray]:
        """How far everything that was seen lies from where it should, mm."""
        down, high, lens, *_ = self.lens.hangs(p[self.part["lens"]])
        flat, box = _through(down, self.uv), self.boxes_at(p)[self.b]
        at, angle = flat + (lens - flat) * (self.y / high) - box[:, :2], box[:, 2] + self.side * (pi / 2)
        larger = p[self.part["glow"]] + (p[self.part["sizes"]][self.size] if self.kinds else 0.0)
        block = at[:, 0] * np.cos(angle) + at[:, 1] * np.sin(angle) - self.half - larger / 2
        at, line = _through(down, self.edge_uv) - self.edge_at, p[self.part["edges"]].reshape(-1, 2)[self.k]
        edge = (at * self.edge_out).sum(1) - line[:, 0] - line[:, 1] * (at * self.edge_way).sum(1)
        x, z, yaw, size = self.marks_at(p).T[:, :, None]
        a, b = size * (-0.5, 0.5, 0.5, -0.5), size * (-0.5, -0.5, 0.5, 0.5)
        corner = np.stack([x + np.cos(yaw) * a - np.sin(yaw) * b, z + np.sin(yaw) * a + np.cos(yaw) * b], -1).reshape(-1, 2)
        return {"block": block, "edge": edge, "mark": (_through(down, self.mark_uv) - corner).ravel(),
                "rim": self._round(down, high, lens, p[self.part["holder"]])}

    def _round(self, down: np.ndarray, high: float, lens: np.ndarray, moved: np.ndarray) -> np.ndarray:
        """The holder's rim. On the side toward the lens it is its foot that shows farthest out, on the others the edge of its top."""
        if not len(self.seen.rim):
            return np.zeros(0)
        flat, disc = _through(down, self.seen.rim), self.seen.holder
        middle, radius = moved + (disc.x, disc.z), disc.long / 2
        way = (flat - middle) / np.linalg.norm(flat - middle, axis=1, keepdims=True)
        facing = ((lens - middle - way * radius) * way).sum(1) > 0
        y = np.where(facing, 0.0, float(self.config.desk.wheel["high"]))[:, None]
        return np.hypot(*(flat + (lens - flat) * (y / high) - middle).T) - radius

    def expected(self, p: np.ndarray) -> np.ndarray:
        """What is known without looking, each as a share of how far off it may well be."""
        *_, length, centre = self.lens.hangs(p[self.part["lens"]])
        edges, marks, was = p[self.part["edges"]].reshape(-1, 2), self.marks_at(p)[:, 3], self.before
        longer = [] if was is None else [HALF * log(self.lens.mm * exp(p[0] / HALF) * was.scale()) / SCALE]
        usual, give = (WEBCAM[0] * self.seen.size[1], WEBCAM[1]) if was is None else (was.height * was.scale(), LENS)
        return np.concatenate([centre / CENTRE, [log(length / usual) / give], longer, p[self.part["glow"]] / GLOW, p[self.part["holder"]] / 100,
                               p[self.part["sizes"]] / SIZES, edges[:, 0] / TYPED, edges[:, 1] / SQUARE, p[self.part["marks"]] / 100,
                               (marks - marks.mean()) / SIZES if len(marks) else [],                     # printed on one sheet, all alike
                               p[self.part["blocks"]] / 100])

    # ---- and solved
    def solved(self) -> Solved:
        exact = {"block": self.exact, "edge": self.edge_exact, "mark": MARK, "rim": RIM * (len(self.seen.rim) / 2) ** 0.5}
        strays = {"block": np.where(self.is_foot, 4 * FOOT, 2 * SIDE), "edge": 2 * EDGE, "mark": 2 * MARK, "rim": 2 * RIM}
        p, trust, fit = np.zeros(self.n), {}, None
        for turn in range(5):                       # first everything counts, then only what lies near to where it should
            trust = {k: 1 / (1 + (e / strays[k] / (1 if turn > 1 else 4)) ** 2) if turn else np.ones(len(e)) for k, e in self.errors(p).items()}
            weight = {k: trust[k] / exact[k] for k in trust}
            fit = least_squares(self._all, p, self._slopes, args=(weight,), max_nfev=12)
            p = fit.x
        self.p = p
        errors, unsure = self.errors(p), np.sqrt(np.diag(np.linalg.pinv(fit.jac.T @ fit.jac)))
        where, desk, there = self.lens.map(p), np.full(len(self.corners), np.nan), np.unique(self.k)
        desk[there] = p[self.part["edges"]].reshape(-1, 2)[there, 0]
        return Solved(where, [replace(t, x=float(x), z=float(z), yaw=float(yaw)) for t, (x, z, yaw) in zip(self.seen.blocks, self.boxes_at(p), strict=True)],
                      {n: tuple(map(float, row)) for n, row in zip((*self.known, *self.fresh), self.marks_at(p), strict=True)},
                      {k: e[trust[k] > 0.5] for k, e in errors.items()},
                      {"height": where.height * unsure[1] / 100, "scale": float(unsure[0]), "crooked": hypot(unsure[3], unsure[4])}, desk)

    def _all(self, p: np.ndarray, weight: Mapping[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([*(e * weight[k] for k, e in self.errors(p).items()), self.expected(p)])

    def _slopes(self, p: np.ndarray, weight: Mapping[str, np.ndarray]) -> np.ndarray:
        """(errors, unknowns) how each error changes with each unknown. The blocks' places are most of the unknowns, and each of them moves
        nothing but its own block: that is quickly said, and the others are tried one by one."""
        now, blocks, step = self._all(p, weight), self.part["blocks"], 1e-4
        out = np.zeros((len(now), self.n))
        for j in range(blocks.start):
            by = np.zeros(self.n)
            by[j] = step
            out[:, j] = (self._all(p + by, weight) - now) / step
        down, high, lens, *_ = self.lens.hangs(p[self.part["lens"]])
        flat, box, rows = _through(down, self.uv), self.boxes_at(p)[self.b], np.arange(len(self.b))
        at, angle = flat + (lens - flat) * (self.y / high) - box[:, :2], box[:, 2] + self.side * (pi / 2)
        c, s = np.cos(angle), np.sin(angle)
        for k, slope in enumerate((-c, -s, (at[:, 1] * c - at[:, 0] * s) / 30)):
            out[rows, blocks.start + 3 * self.b + k] = slope * weight["block"]
        out[len(now) - 3 * len(self.boxes):, blocks] = np.eye(3 * len(self.boxes)) / 100
        return out
