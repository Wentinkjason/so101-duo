"""How much air is there? The one place where shapes are compared, compiled, and without Python's global lock, so that it can run
beside anything.

Two questions, asked in two ways:

    Room    one hand against everything on the desk, and against the foot and the shoulder of its own arm. `below` is the quick one
            (a few microseconds a pose: may this open claw come straight down here?), `gaps` the thorough one (mm of air to every
            thing, for whole paths)
    Arms    one arm against the other, for every pose of one against every pose of the other

What makes it quick is the same everywhere: an arm is cut into small bunches of points (or convex bodies), each with a ball round
it, and only where a ball comes near is anything measured.
"""
from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from math import cos, sin, sqrt

import mujoco
import numpy as np
from numba import njit

from duo.config import Config
from duo.grip import Held
from duo.kinematics import Base
from duo.shape import PARTS, bodies, fingers, frames, skin
from duo.world import Desk, Kind, Place, Solid, Thing, overlap, solid

CLEAR = -1
DESK = -2
LOWEST = 1.0
"""a fingertip that comes straight down nearer to the desk than this, mm, counts as having met it"""
WITH_THE_HAND = ("upper arm", "forearm", "wrist", "hand", "thumb")
"""what of an arm moves about over the desk"""
FOOT, SHOULDER = "its own foot", "its own shoulder"
ITSELF = ((PARTS.index("base"), Solid(FOOT, 0.0, 17.5, 0.0, 111.0, 87.0, -2.5, 18.5)),
          (PARTS.index("shoulder"), Solid(SHOULDER, 0.0, -18.0, 0.0, 40.0, 61.0, 16.0, 54.0)),
          (PARTS.index("shoulder"), Solid(SHOULDER, -1.5, -32.0, 0.0, 55.0, 38.0, 70.0, 57.0)))
"""what of its own arm a hand can run into: which part, and a box round it in that part's frame (shape.frames), mm, read off the published
meshes. The foot's plate stands still, the shoulder turns with the pan joint. The servo that stands on the plate is behind them"""
ITS_OWN = slice(-1 - len(ITSELF), -1)
"""the columns of `Room.gaps` that are about them"""
INSIDE = 5.0
"""mm that a block has to reach into a holder's outline to be standing in it"""
BUNCH = 20
"""so many points, at most, share a ball"""


class Room:
    """One hand against one desk, and against its own arm's foot and shoulder. Make a new one when something on the desk has moved: that
    costs about 0.1 ms."""

    def __init__(self, solids: Sequence[Solid], base: Base, *, pad: float = 1.0, pad_fixed: float = 4.0,
                 fixed: Collection[str] = ()) -> None:
        """`pad` mm is added round every block, `pad_fixed` round what never moves: a Solid doesn't say which of the two it is, so
        `fixed` names the second kind. Solids come in the desk's frame, poses in the arm's: `base` ties them."""
        self._names = [s.name for s in (*solids, *(box for _, box in ITSELF))]
        self._axes, self._origin = np.ascontiguousarray(base.axes), np.array([base.x, base.y, base.z])
        self._solids = np.array([_row(s, pad_fixed if s.name in fixed else pad) for s in solids], dtype=float).reshape(-1, 11)
        self._itself = np.array([_row(box, pad, part) for part, box in ITSELF], dtype=float)

    @property
    def names(self) -> list[str]:
        """Names of the solids, in the order of the columns; last its own foot and shoulder."""
        return list(self._names)

    def below(self, P: np.ndarray, R: np.ndarray, open_mm: float) -> np.ndarray:
        """Claws (k, 3), (k, 3, 3), open by `open_mm`, coming straight down to there from above everything: who is in the way?
        -> (k,) index into `names`, CLEAR or DESK. Its own arm isn't looked at: that takes joints, see `gaps`.

        One test instead of a path: a point that ends up lower than a thing's top, inside its outline, met it on the way."""
        P = np.ascontiguousarray(P, dtype=float).reshape(-1, 3)
        R = np.ascontiguousarray(R, dtype=float).reshape(-1, 3, 3)
        return _below(P, R, *_open_claw(round(open_mm * 2) / 2), self._axes, self._origin, self._solids)

    def gaps(self, q: np.ndarray, open_mm: np.ndarray | float, held: Held | None = None, *, far: float = 25.0) -> np.ndarray:
        """Joints (n, 5) -> (n, things + 1) mm of air between the hand, the arm behind it and its load, and each thing in `names`; the last
        column is the desk. Of its own foot and shoulder only the hand and its load have to keep clear. Below 0 = inside. More than `far` is
        given as `far`."""
        return self._measure(q, open_mm, held, far, False)

    def off_itself(self, q: np.ndarray, open_mm: np.ndarray | float, held: Held | None = None) -> np.ndarray:
        """(n,) yes or no: does the hand keep clear of its own foot and shoulder in these poses?"""
        return (self.gaps(q, open_mm, held, far=1.0)[:, ITS_OWN] >= 0.0).all(1)

    def clear(self, q: np.ndarray, open_mm: np.ndarray | float, held: Held | None = None, *,
              least: np.ndarray | float = 2.0) -> np.ndarray:
        """(n,) yes or no: at least `least` mm to everything. It may also be a number for every thing and the desk (things + 1,), or
        such a row for every pose (n, things + 1)."""
        return (self._measure(q, open_mm, held, least, True) >= least).all(1)

    def _measure(self, q: np.ndarray, open_mm: np.ndarray | float, held: Held | None, far: np.ndarray | float, stop: bool) -> np.ndarray:
        """`gaps`, looking no farther than `far`, which may be a number for each of them. With `stop` a pose isn't looked at any
        further once something has come nearer than that."""
        points, bunches, whole = _arm_in_bunches(held)
        R, T = frames(q, open_mm)
        far = np.ascontiguousarray(np.broadcast_to(np.asarray(far, float), (len(R), len(self._names) + 1)))
        return _gaps(np.ascontiguousarray(self._axes @ R), np.ascontiguousarray(T @ self._axes.T + self._origin), points, bunches, whole,
                     self._solids, self._itself, far, stop)


def desk_for(base: Base, desk: Desk, kinds: Mapping[str, Kind], *, without: Collection[str] = (), at: Thing | Place | None = None,
             more: Sequence[Solid] = ()) -> Room:
    """The desk as the arm on this base has to avoid it: everything but what is named in `without`, and `more` besides.

    `at` = the block that is being taken or set down. When it stands in a holder, as in a pocket of the wheel, that counts only as high
    as the floor under it: or no hand could ever reach in. What duo.toml has fenced off is none: what stands in there isn't touched."""
    holders = [s for s in desk.fixed if at is not None and _stands_in(at, kinds[at.kind], s)]
    floors = [replace(s, high=at.foot - s.foot) for s in holders]      # with no more room round it than round a block: that one stands on it
    others = [*(s for s in desk.fixed if s not in holders), *more]
    blocks = replace(desk, fixed=()).solids(tuple(kinds.values()), skip=without)
    return Room([*blocks, *floors, *others], base, fixed=[s.name for s in others])


def from_the_edge(P: np.ndarray, outline: Sequence[tuple[float, float]]) -> np.ndarray:
    """Spots (..., 2) on the desk, x and z -> (...,) mm from each to the nearest edge of the desk; below 0 = over it. The outline goes round
    once, its corners in order, and has no dents."""
    edge = np.array(outline, float)
    along = np.roll(edge, -1, 0) - edge
    along /= np.linalg.norm(along, axis=1)[:, None]
    off = np.asarray(P, float)[..., None, :] - edge
    after = np.roll(along, -1, 0)
    inward = np.sign((along[:, 0] * after[:, 1] - along[:, 1] * after[:, 0]).sum())      # +1 or -1: which way round it goes
    return (inward * (along[:, 0] * off[..., 1] - along[:, 1] * off[..., 0])).min(-1)


def _stands_in(it: Thing | Place, kind: Kind, holder: Solid) -> bool:
    return holder.holds and holder.foot < it.foot < holder.foot + holder.high and overlap(solid(kind, it), holder, -INSIDE)


class Arms:
    """Both arms against each other, and whatever they carry."""

    def __init__(self, config: Config) -> None:
        self._base = [config.arm(name).base for name in ("left", "right")]
        self._ruler = _ruler()

    def between(self, left: np.ndarray, right: np.ndarray, *, open_left: float = 20.0, open_right: float = 20.0,
                held_left: Held | None = None, held_right: Held | None = None) -> tuple[float, str, int, int]:
        """Every pose (n, 5) of one against every pose (m, 5) of the other: the least room, mm, between what and what, and at
        which two poses. Exact shapes, but measured only where balls round them come near: thousands of pairs in milliseconds."""
        a, b = self._stand(left, open_left, held_left, 0), self._stand(right, open_right, held_right, 1)
        best, (i, j, s, t) = self._ruler.nearest(a, b)
        return best, f"{self._ruler.name(s, 'left')} and {self._ruler.name(t, 'right')}", i, j

    def too_near(self, left: np.ndarray, right: np.ndarray, *, least: float = 10.0, open_left: float = 20.0, open_right: float = 20.0,
                 held_left: Held | None = None, held_right: Held | None = None) -> np.ndarray:
        """(n, m) yes or no: is this pair of poses nearer than `least` mm?"""
        a, b = self._stand(left, open_left, held_left, 0), self._stand(right, open_right, held_right, 1)
        return self._ruler.nearer_than(a, b, least)

    def claws_apart(self, R: np.ndarray, P: np.ndarray, least: float, *, open_one: float = 20.0, open_other: float = 20.0) -> bool:
        """Two claws without their arms, the other one with the axes R (3, 3) and its tool point at each of P (n, 3) in the first one's
        frame: do they always keep `least` mm between them? How two hands hold one block is the same wherever in the air they do it."""
        one, other = self._ruler.claw(round(open_one, 1)), self._ruler.claw(round(open_other, 1))
        turned = np.broadcast_to(R @ other.turned, (len(P), *other.turned.shape[1:]))
        there = replace(other, middle=other.middle @ R.T + P[:, None], turned=turned)
        return not self._ruler.ever_nearer(one, there, least)

    def _stand(self, q: np.ndarray, open_mm: float, held: Held | None, which: int) -> Stand:
        return self._ruler.stand(np.ascontiguousarray(np.atleast_2d(q), dtype=float), open_mm, self._base[which], held)


# ------------------------------------------------------------------ one hand against the desk
X, Z, COS, SIN, LONG, WIDE, LOW, TOP, ROUND, PAD, MOVES_WITH = range(11)
"""the columns of a solid: half its length and width, its underside and its top, how much room to leave round it, and which part of the
arm it is, -1 = none"""
HAND = PARTS.index("hand")
"""this part of the arm and those after it are the hand"""
PART, FIRST, LAST, CX, CY, CZ, BALL = range(7)
"""the columns of a bunch: which part of the arm it is on, its points, and the ball round them in that part's frame"""


def _row(s: Solid, pad: float, moves_with: int = -1) -> tuple[float, ...]:
    return s.x, s.z, cos(s.yaw), sin(s.yaw), s.long / 2, s.wide / 2, s.foot, s.foot + s.high, float(s.round), pad, moves_with


def _bunched(parts: Sequence[tuple[int, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """Points of several parts, sorted so that neighbours lie together, and the bunches they make: see PART."""
    points, bunches, count = [], [], 0
    for part, P in parts:
        todo = [P]
        while todo:
            some = todo.pop()
            if len(some) > BUNCH:                 # halve it across its longest side
                by = some[:, np.argmax(np.ptp(some, axis=0))].argsort(kind="stable")
                todo += [some[by[:len(by) // 2]], some[by[len(by) // 2:]]]
                continue
            middle = (some.min(0) + some.max(0)) / 2
            bunches.append((part, count, count + len(some), *middle, np.linalg.norm(some - middle, axis=1).max()))
            points.append(some)
            count += len(some)
    return np.concatenate(points), np.array(bunches)


def _wholes(bunches: np.ndarray) -> np.ndarray:
    """One ball round each part's bunches: same columns, but FIRST and LAST count bunches."""
    rows = []
    for part in dict.fromkeys(bunches[:, PART]):
        k = np.flatnonzero(bunches[:, PART] == part)
        middle = (bunches[k, CX:BALL].min(0) + bunches[k, CX:BALL].max(0)) / 2
        rows.append((part, k[0], k[-1] + 1, *middle, (np.linalg.norm(bunches[k, CX:BALL] - middle, axis=1) + bunches[k, BALL]).max()))
    return np.array(rows)


@lru_cache(maxsize=8)
def _arm_in_bunches(held: Held | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The arm, and with it what is in its claw: one more part, which moves as the hand does."""
    if held is None:
        points, bunches = _bunched([(PARTS.index(part), skin(part)) for part in WITH_THE_HAND])
        return points, bunches, _wholes(bunches)
    points, bunches, whole = _arm_in_bunches(None)
    load, its = _bunched([(PARTS.index("hand"), held.shape(200))])
    its_whole = _wholes(its)
    its[:, [FIRST, LAST]] += len(points)
    its_whole[:, [FIRST, LAST]] += len(bunches)
    return np.concatenate([points, load]), np.concatenate([bunches, its]), np.concatenate([whole, its_whole])


@lru_cache(maxsize=512)
def _open_claw(open_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """The claw at this opening in bunches, those with the lowest points first: they are the likeliest to be in somebody's way."""
    points, bunches = _bunched([(0, fingers(open_mm))])
    return points, np.ascontiguousarray(bunches[np.argsort(-bunches[:, CZ])])


@njit(cache=True, nogil=True)
def _off(s: np.ndarray, x: float, z: float) -> tuple[float, float]:
    """How far outside a solid's outline a place lies, along it and across it, mm; below 0 = within. For a round one the same number
    twice."""
    dx, dz = x - s[X], z - s[Z]
    if s[ROUND] > 0:
        out = sqrt(dx * dx + dz * dz) - s[LONG]
        return out, out
    return abs(dx * s[COS] + dz * s[SIN]) - s[LONG], abs(dz * s[COS] - dx * s[SIN]) - s[WIDE]


@njit(cache=True, nogil=True)
def _apart(s: np.ndarray, x: float, y: float, z: float) -> float:
    """From a point to a solid, mm; below 0 = inside it."""
    a, b = _off(s, x, z)
    h = max(s[LOW] - y, y - s[TOP])
    deepest = max(a, b, h)
    if deepest <= 0:
        return deepest
    a, h = max(a, 0.0), max(h, 0.0)
    b = 0.0 if s[ROUND] > 0 else max(b, 0.0)
    return sqrt(a * a + b * b + h * h)


@njit(cache=True, nogil=True)
def _below(P: np.ndarray, R: np.ndarray, claw: np.ndarray, bunches: np.ndarray, axes: np.ndarray, origin: np.ndarray,
           solids: np.ndarray) -> np.ndarray:
    """The work of `Room.below`. Everything is turned into the desk's frame, where solids stand upright."""
    found = np.full(len(P), CLEAR, np.int64)
    at = np.empty((len(bunches), 3))
    for k in range(len(P)):
        here, turn = origin + axes @ P[k], axes @ R[k]
        for b in range(len(bunches)):
            for i in range(3):
                at[b, i] = here[i] + turn[i, 0] * bunches[b, CX] + turn[i, 1] * bunches[b, CY] + turn[i, 2] * bunches[b, CZ]
        for b in range(len(bunches)):
            if at[b, 1] - bunches[b, BALL] < LOWEST and found[k] == CLEAR:
                for p in claw[int(bunches[b, FIRST]):int(bunches[b, LAST])]:
                    if here[1] + turn[1, 0] * p[0] + turn[1, 1] * p[1] + turn[1, 2] * p[2] < LOWEST:
                        found[k] = DESK
        for j in range(len(solids)):
            if found[k] != CLEAR:
                break
            s = solids[j]
            top, pad = s[TOP] + s[PAD], s[PAD]
            for b in range(len(bunches)):
                ball = bunches[b, BALL]
                if at[b, 1] - ball > top or max(*_off(s, at[b, 0], at[b, 2])) > ball + pad:
                    continue
                for p in claw[int(bunches[b, FIRST]):int(bunches[b, LAST])]:
                    if here[1] + turn[1, 0] * p[0] + turn[1, 1] * p[1] + turn[1, 2] * p[2] > top:
                        continue
                    x = here[0] + turn[0, 0] * p[0] + turn[0, 1] * p[1] + turn[0, 2] * p[2]
                    z = here[2] + turn[2, 0] * p[0] + turn[2, 1] * p[1] + turn[2, 2] * p[2]
                    if max(*_off(s, x, z)) < pad:
                        found[k] = j
                        break
                if found[k] != CLEAR:
                    break
    return found


@njit(cache=True, nogil=True)
def _gaps(R: np.ndarray, T: np.ndarray, points: np.ndarray, bunches: np.ndarray, whole: np.ndarray, things: np.ndarray, itself: np.ndarray,
          far: np.ndarray, stop: bool) -> np.ndarray:
    """The work of `Room.gaps`, in the desk's frame: R (n, parts, 3, 3) and T (n, parts, 3)."""
    solids, own = np.concatenate((things, itself)), len(things)
    desk = len(solids)                            # its column
    out = np.empty((len(R), desk + 1))
    for n in range(len(R)):
        out[n] = far[n]
        for j in range(own, desk):                # its own foot and shoulder, where this pose has them
            box = itself[j - own]
            turn, here = R[n, int(box[MOVES_WITH])], T[n, int(box[MOVES_WITH])]
            solids[j, X], _, solids[j, Z] = _at(turn, here, box[X], 0.0, box[Z])
            solids[j, COS], solids[j, SIN] = turn[0, 0], turn[2, 0]
            solids[j, LOW], solids[j, TOP] = here[1] + box[LOW], here[1] + box[TOP]
        going = True
        for w in whole:
            turn, here = R[n, int(w[PART])], T[n, int(w[PART])]
            x, y, z = _at(turn, here, w[CX], w[CY], w[CZ])
            for j in range(desk + 1):
                if own <= j < desk and w[PART] < HAND or _from(solids, j, x, y, z) - w[BALL] >= out[n, j]:
                    continue
                for b in range(int(w[FIRST]), int(w[LAST])):
                    if not going:
                        break
                    bx, by, bz = _at(turn, here, bunches[b, CX], bunches[b, CY], bunches[b, CZ])
                    if _from(solids, j, bx, by, bz) - bunches[b, BALL] >= out[n, j]:
                        continue
                    for i in range(int(bunches[b, FIRST]), int(bunches[b, LAST])):
                        px, py, pz = _at(turn, here, points[i, 0], points[i, 1], points[i, 2])
                        out[n, j] = min(out[n, j], _from(solids, j, px, py, pz))
                    going = not (stop and out[n, j] < far[n, j])
    return out


@njit(cache=True, nogil=True)
def _at(turn: np.ndarray, here: np.ndarray, x: float, y: float, z: float) -> tuple[float, float, float]:
    """A point of a part, in the desk's frame."""
    return (here[0] + turn[0, 0] * x + turn[0, 1] * y + turn[0, 2] * z, here[1] + turn[1, 0] * x + turn[1, 1] * y + turn[1, 2] * z,
            here[2] + turn[2, 0] * x + turn[2, 1] * y + turn[2, 2] * z)


@njit(cache=True, nogil=True)
def _from(solids: np.ndarray, j: int, x: float, y: float, z: float) -> float:
    """From a point to solid j with the room round it taken off, or, past the last one, to the desk; mm."""
    return y if j == len(solids) else _apart(solids[j], x, y, z) - solids[j, PAD]


# ------------------------------------------------------------------ one arm against the other
@dataclass(frozen=True)
class Stand:
    """One arm in some poses."""

    middle: np.ndarray
    """(n, bodies, 3) mm: of each of its bodies, and last of what it carries"""
    turned: np.ndarray
    """(n, bodies, 3, 3)"""
    ball: np.ndarray
    """(bodies,) mm: round each of them"""
    load: np.ndarray | None
    """(3,) mm: half of each side of what it carries"""


class _Ruler:
    """Exact distances between the bodies of two arms. MuJoCo does the measuring; where the bodies are comes from `shape.frames`."""

    def __init__(self) -> None:
        self.part = [part for part in PARTS for _ in bodies(part)]
        corners = [P for part in PARTS for P in bodies(part)]
        meshes = "".join(f'<mesh name="{i}" vertex="{" ".join(f"{v / 1000:.6f}" for v in P.ravel())}"/>' for i, P in enumerate(corners))
        geoms = "".join(f'<geom type="mesh" mesh="{i}"/>' for i in range(len(corners))) + '<geom type="box" size="1 1 1"/>'
        self._model = mujoco.MjModel.from_xml_string(f"<mujoco><asset>{meshes}</asset><worldbody>{geoms}{geoms}</worldbody></mujoco>")
        self._data = mujoco.MjData(self._model)
        mujoco.mj_kinematics(self._model, self._data)
        n = len(corners)
        self._middle, self._turned = self._data.geom_xpos[:n] * 1000.0, self._data.geom_xmat[:n].reshape(n, 3, 3).copy()
        self._ball = np.array([np.linalg.norm(P - m, axis=1).max() for P, m in zip(corners, self._middle)])
        self._of = np.array([PARTS.index(part) for part in self.part])

    def name(self, body: int, arm: str) -> str:
        return f"the {arm} arm's {self.part[body]}" if body < len(self.part) else f"what the {arm} arm holds"

    def stand(self, q: np.ndarray, open_mm: float, base: Base, held: Held | None) -> Stand:
        R, T = frames(q, open_mm)
        R, T = base.axes @ R, T @ base.axes.T + (base.x, base.y, base.z)
        middle = T[:, self._of] + np.einsum("nbij,bj->nbi", R[:, self._of], self._middle)
        turned = R[:, self._of] @ self._turned
        if held is None:
            return Stand(middle, turned, self._ball, None)
        hand = PARTS.index("hand")
        half, (axes, at) = np.array(held.kind.size) / 2, held.sits
        return Stand(np.concatenate([middle, (T[:, hand] + R[:, hand] @ at)[:, None]], 1), np.concatenate([turned, (R[:, hand] @ axes)[:, None]], 1),
                     np.r_[self._ball, np.linalg.norm(half)], half)

    @lru_cache(maxsize=64)
    def claw(self, open_mm: float) -> Stand:
        """Only the hand and its thumb, in the claw's own frame."""
        arm = self.stand(np.zeros((1, 5)), open_mm, Base(), None)
        R, T = (a[0, PARTS.index("hand")] for a in frames(np.zeros((1, 5)), open_mm))
        alone = np.where(np.isin(self.part, ("hand", "thumb")), arm.ball, -1e9)      # no ball round the others: they are never near
        return replace(arm, middle=(arm.middle - T) @ R, turned=R.T @ arm.turned, ball=alone)

    def ever_nearer(self, a: Stand, b: Stand, least: float) -> bool:
        """Is there any pair of poses in which they are?"""
        return any(self._apart(s, t, least) < least for _, _, pairs in self._worth_measuring(a, b, least) for s, t in pairs)

    def nearer_than(self, a: Stand, b: Stand, least: float) -> np.ndarray:
        """(n, m) yes or no, for every pose of one against every pose of the other."""
        near = np.zeros((len(a.middle), len(b.middle)), bool)
        for i, j, pairs in self._worth_measuring(a, b, least):
            near[i, j] = any(self._apart(s, t, least) < least for s, t in pairs)
        return near

    def nearest(self, a: Stand, b: Stand) -> tuple[float, tuple[int, int, int, int]]:
        """The least distance of all, mm, and where: pose of a, pose of b, body of a, body of b."""
        least = _least_by_balls(a.middle, b.middle, a.ball, b.ball)
        i, j = np.unravel_index(least.argmin(), least.shape)
        one = (replace(s, middle=s.middle[k:k + 1], turned=s.turned[k:k + 1]) for s, k in ((a, i), (b, j)))
        best, where = 1e9, (int(i), int(j), 0, 0)
        for i, j, (c, d) in [(i, j, one), (None, None, (a, b))]:       # one good guess first: it rules out nearly everything else
            for k, m, pairs in self._worth_measuring(c, d, min(best, 1e6)):
                for s, t in pairs:
                    mm = self._apart(s, t, 1e3)
                    if mm < best:
                        best, where = mm, (int(k if i is None else i), int(m if j is None else j), int(s), int(t))
        return best, where

    def _worth_measuring(self, a: Stand, b: Stand, least: float) -> Iterator[tuple[int, int, list[tuple[int, int]]]]:
        """Each pair of poses whose balls come nearer than `least`: which two, and the bodies in question, the likeliest first. While
        one of them is being looked at, MuJoCo has both arms standing like that."""
        d, n = self._data, len(self.part) + 1
        for first, stand in ((0, a), (n, b)):
            if stand.load is not None:
                self._model.geom_size[first + n - 1] = stand.load / 1000.0
                self._model.geom_rbound[first + n - 1] = stand.ball[-1] / 1000.0
        at, found = -1, _near_by_balls(a.middle, b.middle, a.ball, b.ball, least)
        starts = np.flatnonzero(np.r_[True, np.any(np.diff(found[:, :2], axis=0), 1)]) if len(found) else []
        for start, end in zip(starts, [*starts[1:], len(found)]):
            i, j = int(found[start, 0]), int(found[start, 1])
            if i != at:
                self._put(0, a, i)
                at = i
            self._put(n, b, j)
            yield i, j, found[start:end, 2:].tolist()

    def _put(self, first: int, stand: Stand, pose: int) -> None:
        last = first + len(stand.ball)
        self._data.geom_xpos[first:last] = stand.middle[pose] / 1000.0
        self._data.geom_xmat[first:last] = stand.turned[pose].reshape(-1, 9)

    def _apart(self, s: int, t: int, far: float) -> float:
        """Body s of the one arm and body t of the other as they stand now, mm; `far` when it is farther."""
        return mujoco.mj_geomDistance(self._model, self._data, s, len(self.part) + 1 + t, far / 1000.0, None) * 1000.0


@lru_cache(maxsize=None)
def _ruler() -> _Ruler:
    return _Ruler()


@njit(cache=True, nogil=True)
def _by_balls(a: np.ndarray, b: np.ndarray, ball_a: float, ball_b: float) -> float:
    return sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) - ball_a - ball_b


@njit(cache=True, nogil=True)
def _least_by_balls(a: np.ndarray, b: np.ndarray, ball_a: np.ndarray, ball_b: np.ndarray) -> np.ndarray:
    """(n, m) for every pair of poses: nearer than this the two arms can't be."""
    out = np.full((len(a), len(b)), 1e9)
    for i in range(len(a)):
        for j in range(len(b)):
            for s in range(len(ball_a)):
                for t in range(len(ball_b)):
                    out[i, j] = min(out[i, j], _by_balls(a[i, s], b[j, t], ball_a[s], ball_b[t]))
    return out


@njit(cache=True, nogil=True)
def _near_by_balls(a: np.ndarray, b: np.ndarray, ball_a: np.ndarray, ball_b: np.ndarray, least: float) -> np.ndarray:
    """(k, 4) pose of a, pose of b, body of a, body of b: every pair that could be nearer than `least`, pair of poses by pair of
    poses, in each the nearest balls first."""
    found, count = np.empty((1024, 4), np.int64), 0
    who, far = np.empty((len(ball_a) * len(ball_b), 2), np.int64), np.empty(len(ball_a) * len(ball_b))
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            for s in range(len(ball_a)):
                for t in range(len(ball_b)):
                    mm = _by_balls(a[i, s], b[j, t], ball_a[s], ball_b[t])
                    if mm < least:
                        who[k, 0], who[k, 1], far[k] = s, t, mm
                        k += 1
            while count + k > len(found):
                found = np.concatenate((found, np.empty_like(found)))
            for m in np.argsort(far[:k]):
                found[count, 0], found[count, 1], found[count, 2], found[count, 3] = i, j, who[m, 0], who[m, 1]
                count += 1
    return found[:count]
