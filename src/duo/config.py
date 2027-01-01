"""Every number that belongs to one desk, and nothing else.

Two files, side by side:

    duo.toml            written by a person: which board, which camera, what the blocks measure, what stands on the desk
    duo.measured.toml   written by `duo calibrate`: where each joint's zero is, how the jaws read, where the camera hangs

Where both have a number, the measured one counts. What nobody has measured yet starts from `START`: an SO-101 as it comes out
of its box, good enough to be calibrated and to fly in the simulator. `Config.origin` says for each number which of the three
it came from and when it was measured. Angles are in degrees in the files and in radians everywhere else. No other module may
hold such a number.

docs/duo.example.toml shows what a person writes, and `duo new` begins with it. This is what the calibrations add (five numbers = one a joint):

    [arms.left]   zero = [5 raw counts]                     where the model's joint angles are 0
                  stops = [[low, high], ... 6]              raw counts, jaws last
                  jaws = { counts = [], mm = [], empty = }  raw counts against width; what they read, closed hard on nothing
                  base = { x =, z =, y =, turn =, tip_x =, tip_z = }        mm and degrees; any of them
                  speed = [5]  push = [5]                   degrees/s and degrees/s^2
                  lag = [[8 numbers], ... 5]                weights of motion.Lag, which works in radians
                  feel = { room = [5], per_speed = [5] }    degrees and seconds
                  landing = [4 mm]
                  zero_about = [5]                          the same as zero, to a few degrees: from the stops, and from how somebody has
                                                            held the arm. Counts for as long as there is no zero
                  offsets = [6]                             what each servo adds to its own reading (Homing_Offset): all the
                                                            counts above are only true with these. Noted at the first start
    [camera]      the numbers of eyes.camera.CameraMap, as they are
    [kinds.cube]  tag_turn =                                degrees
    [when]        "arms.left.zero" = "2026-12-31 21:14, left over 0.8: five looks at 6 spots"
"""
from __future__ import annotations

import json
import os
import re
import time
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import pi, radians
from pathlib import Path
from typing import Any

import numpy as np

from duo.errors import ConfigError
from duo.kinematics import HIGH, HOME, LOW, Base
from duo.world import Kind, Place, Solid

COUNTS_PER_RAD = 4096 / (2 * pi)
MARGIN = 35
"""raw counts (3 degrees) that every joint is kept away from its stops"""
SPARE = 0.01
"""rad between the folded pose and the end of a joint's range"""
HANGS = radians(6.0)
"""no joint hangs further below its goal than this under the weight of the arm: lag weights that say so are wrong"""
MEASURED = "duo.measured.toml"
NOT_YET = "not measured yet"
PATIENCE = 3.0
"""seconds that a result waits for whoever else has the file open"""

START: dict[str, Any] = {
    "runs": "runs",
    "board": {"baud": 1_000_000},
    "camera": {"lamps": []},
    "jaws": {"full_squeeze": 450},
}
"""what both files may leave out"""
START_ARM: dict[str, Any] = {
    "base": {"x": 0.0, "z": 0.0, "y": 2.4, "turn": 0.0, "tip_x": 0.0, "tip_z": 0.0},
    "pan": [-180, 180],
    "gains": {"p_move": [64, 96, 96, 64, 48], "d_move": [32, 96, 96, 32, 32],
              "p_rest": [16, 32, 32, 16, 16], "d_rest": [32, 32, 32, 32, 32]},
    "speed": [110, 110, 110, 100, 130],
    "push": [480, 390, 520, 570, 790],
    "lag": [[0, 0.040, 0, 0, 0, 0, 0, 0], [0, 0.030, 0, 0, 0, 0, 0, 0], [0, 0.033, 0, 0, 0, 0, 0, 0],
            [0, 0.041, 0, 0, 0, 0, 0, 0], [0, 0.059, 0, 0, 0, 0, 0, 0]],
    "feel": {"room": [3, 3, 3, 3, 3], "per_speed": [0.02, 0.02, 0.02, 0.02, 0.02]},
    "landing": [0, 0, 0, 0],
}
"""one arm before anything about it has been measured. Speeds are careful, and the reflex gives a lot of room"""
JAWS_OPEN = ((0, 0), (75, 15), (161, 25), (218, 30), (313, 40), (416, 51), (1437, 160))
"""how an SO-101's jaws open: counts from closed, mm between the pads. From 51 mm on evenly, as in shape.OPENS"""
JAWS_PAST = 174
"""counts past closed that the jaws may be sent. They don't get there: how far the goal lies past what they hold is how hard
they squeeze"""


@dataclass(frozen=True)
class JawTable:
    """What the jaw servo reads against the width between the pads. One per arm: the two differ by up to 20 counts."""

    counts: tuple[float, ...]
    mm: tuple[float, ...]
    empty: float
    """what the table gives (mm) after the jaws have closed hard on nothing; anything held reads more than this"""
    full_squeeze: float
    """how many counts past the width the goal is set for a squeeze of 1.0"""
    low: float
    high: float
    """raw counts the jaws are never sent past"""
    measured: float
    """the widest thing, mm, that the arm's own jaws were measured with. From there on the table has the shape of JAWS_OPEN"""

    def to_mm(self, counts: float) -> float:
        """Width between the pads for a servo reading, never less than 0."""
        return max(0.0, _along(counts, self.counts, self.mm))

    def to_counts(self, mm: float, squeeze: float = 0.0) -> float:
        """Servo goal for a width; with `squeeze` (0..1) set past it by that share of a full squeeze."""
        if not np.isfinite(mm + squeeze):         # (compared with a limit, a nan would come out as jaws shut)
            raise ValueError(f"jaws {mm} mm wide, squeezing {squeeze}, is no goal for a servo")
        goal = _along(mm, self.mm, self.counts) - squeeze * self.full_squeeze
        return min(self.high, max(self.low, goal))


@dataclass(frozen=True)
class Gains:
    """Servo stiffness (P) and damping (D), one number per joint, jaws not included."""

    p_move: tuple[int, ...]
    d_move: tuple[int, ...]
    p_rest: tuple[int, ...]
    d_rest: tuple[int, ...]


@dataclass(frozen=True)
class Feel:
    """How far a joint may trail its plan before that counts as touching something: `room` + `per_speed` * |speed|."""

    room: np.ndarray
    """(5,) rad"""
    per_speed: np.ndarray
    """(5,) seconds"""


@dataclass(frozen=True)
class ArmConfig:
    """One arm: its servos, where it stands, and what has been measured about it. Nothing here is shared between arms."""

    name: str
    ids: tuple[int, int, int, int, int, int]
    """servo numbers: pan, lift, elbow, wrist, roll, jaws"""
    base: Base
    zero: np.ndarray
    """(5,) raw counts at which the model's joint angles are 0"""
    low: np.ndarray
    high: np.ndarray
    """(5,) rad: the joints' ranges, the safety margin already taken off"""
    home: np.ndarray
    """(5,) rad: folded up. kinematics.HOME, brought inside this arm's own range when it is loaded"""
    jaws: JawTable
    gains: Gains
    speed: np.ndarray
    """(5,) rad/s: the fastest each joint has really been seen to follow"""
    push: np.ndarray
    """(5,) rad/s^2"""
    lag: np.ndarray
    """(5, 8) weights of the lag model (motion.Lag)"""
    feel: Feel
    landing: np.ndarray
    """(4,) mm, in the claw's frame (toward the finger, along the jaws, outward, sideways): where a thing ends up against where
    it was put down. Used for the desk only, never in the air"""
    offsets: tuple[int, ...] | None = None
    """what each of the six servos added to its own reading (its Homing_Offset) when the counts above were measured. None =
    nobody has noted it yet"""


@dataclass(frozen=True)
class CameraConfig:
    """The camera over the desk."""

    source: str | int
    """a web address that answers with one picture, a stream address, or the number of a webcam"""
    search: tuple[int, int, int, int]
    """the part of the picture the desk is in: u0, v0, u1, v1"""
    map: Mapping[str, float]
    """the numbers of eyes.camera.CameraMap"""
    dark: float
    """mean brightness (0..255) below which nothing may move"""
    lamps: tuple[tuple[float, float], ...] = ()
    """for each lamp, where a shadow falls: mm to the right and toward the arms, for every mm of height"""


@dataclass(frozen=True)
class DeskConfig:
    """The desk and what never moves on it."""

    outline: tuple[tuple[float, float], ...]
    """corners (x, z), mm"""
    reach: tuple[float, float]
    """nearest and farthest a thing may be set down from an arm's pan axle and still be fetched again, mm"""
    fixed: tuple[Solid, ...] = ()
    places: Mapping[str, Place] = field(default_factory=dict)
    """named spots, such as where `duo tidy` puts each thing"""
    wheel: Mapping[str, Any] = field(default_factory=dict)
    """the turning block holder, when there is one: see shows.wheel"""


@dataclass(frozen=True)
class Config:
    """One desk, complete."""

    board: Mapping[str, Any]
    """`serial` (the driver board's USB serial number) or `port`, and `baud`"""
    arms: Mapping[str, ArmConfig]
    """"left" and "right", as seen from behind the arms, looking out over the desk"""
    camera: CameraConfig
    desk: DeskConfig
    kinds: Mapping[str, Kind]
    runs: Path
    """folder for logs, pictures and the state file; safe to delete"""
    origin: Mapping[str, str] = field(default_factory=dict)
    """dotted name of a number -> which file it came from, and when it was measured"""
    file: Path = Path("duo.toml")
    """the duo.toml this was read from; duo.measured.toml lies beside it"""

    def arm(self, name: str) -> ArmConfig:
        """The arm called "left" or "right"; ConfigError for anything else."""
        if name not in self.arms:
            raise ConfigError(f'there is no arm called "{name}": it is "left" or "right", as seen from behind the arms')
        return self.arms[name]

    def knows(self, name: str) -> bool:
        """Has somebody measured this number, or typed it in? `name` is a dotted one, such as "arms.left.zero"."""
        return not self.origin.get(name, NOT_YET).startswith(NOT_YET)


# ------------------------------------------------------------------ reading
def load(path: str | Path | None = None) -> Config:
    """Read duo.toml and, beside it, duo.measured.toml. None = the duo.toml in the current folder or the nearest one above it,
    else the one in the user's config folder.

    Raises ConfigError with the dotted name of the first number that is missing or impossible."""
    file = _find(path)
    typed, measured = _toml(file), _toml(file.with_name(MEASURED))
    when = measured.pop("when", {})
    arms = typed.get("arms")
    start = {**START, "arms": {name: START_ARM for name in (arms if isinstance(arms, Mapping) else ())}}
    numbers: dict[str, Any] = {}
    origin: dict[str, str] = {}
    _lay(numbers, start, origin, lambda name: f"{NOT_YET}: an SO-101 as it comes")
    _lay(numbers, typed, origin, lambda name: file.name)
    _lay(numbers, measured, origin, lambda name: f"{MEASURED}, {_dated(when, name)}")
    top = _Table(numbers, "")
    return Config(board=_board(top.table("board")), arms=_arms(top), camera=_camera(top.table("camera")), desk=_desk(top),
                  kinds=_kinds(top), runs=file.parent / top.text("runs"), origin=origin, file=file)


class _Table:
    """One table of the files, which knows its own dotted name, so that a complaint can say which number is meant."""

    def __init__(self, values: Mapping[str, Any], name: str) -> None:
        self.values, self.name = values, name

    def dotted(self, key: str) -> str:
        return f"{self.name}.{key}" if self.name else key

    def wrong(self, key: str, what: str) -> ConfigError:
        return ConfigError(f"{self.dotted(key)} {what}")

    def get(self, key: str, default: Any = None) -> Any:
        value = self.values.get(key, default)
        if value is None:
            raise self.wrong(key, "is missing")
        return value

    def table(self, key: str) -> _Table:
        value = self.get(key)
        if not isinstance(value, Mapping):
            raise self.wrong(key, "has to be a table")
        return _Table(value, self.dotted(key))

    def tables(self, key: str) -> list[tuple[str, _Table]]:
        """Every table inside this one, with its name. None at all is fine."""
        inner = self.table(key) if key in self.values else _Table({}, self.dotted(key))
        return [(name, inner.table(name)) for name in inner.values]

    def rows(self, key: str) -> list[_Table]:
        """Every table of a list of them, each written as [[...]]. None at all is fine."""
        inner = self.values.get(key, [])
        if not isinstance(inner, list) or not all(isinstance(one, Mapping) for one in inner):
            raise self.wrong(key, f"has to be written as [[{self.dotted(key)}]], once for each")
        return [_Table(one, f"{self.dotted(key)}[{n}]") for n, one in enumerate(inner)]

    def text(self, key: str, default: str | None = None) -> str:
        value = self.get(key, default)
        if not isinstance(value, str):
            raise self.wrong(key, "has to be a text")
        return value

    def number(self, key: str, default: float | None = None, *, least: float = -np.inf, most: float = np.inf) -> float:
        value = self.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise self.wrong(key, "has to be a number")
        if value < least:
            raise self.wrong(key, f"is {value:g}; less than {least:g} is impossible")
        if value > most:
            raise self.wrong(key, f"is {value:g}; more than {most:g} is impossible")
        return float(value)

    def numbers(self, key: str, *shape: int, least: float = -np.inf) -> np.ndarray:
        """A list of numbers with this many in it; 0 = any number of them."""
        try:
            value = np.array(self.get(key), dtype=float)
        except (TypeError, ValueError):
            raise self.wrong(key, "has to be a list of numbers") from None
        if value.ndim != len(shape) or any(want and have != want for have, want in zip(value.shape, shape)):
            raise self.wrong(key, f"has to be {' lists of '.join(str(n or 'some') for n in shape)} numbers")
        if not np.isfinite(value).all() or (value < least).any():
            raise self.wrong(key, f"has a number in it that is impossible (less than {least:g})")
        return value


def find() -> Path | None:
    """The duo.toml that counts here when nobody names one. None = there is none."""
    return next((place.resolve() for place in _places() if place.is_file()), None)


def _places() -> list[Path]:
    return [folder / "duo.toml" for folder in (Path.cwd(), *Path.cwd().parents)] + [own_folder() / "duo.toml"]


def _find(path: str | Path | None) -> Path:
    if path is not None and not Path(path).is_file():
        raise ConfigError(f"there is no {path}. `duo new` writes a duo.toml for a new desk")
    if (found := find() if path is None else Path(path).resolve()) is not None:
        return found
    raise ConfigError(f"no duo.toml ({_places()[0]} or {_places()[-1]}): `duo new` writes one and says what comes next")


def example() -> Path:
    """The duo.toml that `duo new` begins with: in the package when it was installed, in docs/ when it runs from its sources."""
    inside = Path(__file__).with_name("duo.example.toml")
    return inside if inside.exists() else Path(__file__).parents[2] / "docs" / "duo.example.toml"


def own_folder() -> Path:
    """Where this package keeps what belongs to the person and not to one desk."""
    return Path.home() / ".config" / "duo"


def _toml(file: Path) -> dict[str, Any]:
    """What is in this file; an empty one when there is none."""
    try:
        return tomllib.loads(file.read_text(encoding="utf-8")) if file.exists() else {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as why:      # the last: somebody else has it open
        raise ConfigError(f"{file.name} can't be read: {why}") from None


def _lay(under: dict[str, Any], over: Mapping[str, Any], origin: dict[str, str], source: Any, name: str = "") -> None:
    """Lay one file's numbers over the ones so far, table by table, and note for each where it came from."""
    for key, value in over.items():
        dotted = f"{name}.{key}" if name else key
        if isinstance(value, Mapping):
            inner = under.get(key)
            under[key] = dict(inner) if isinstance(inner, Mapping) else {}
            _lay(under[key], value, origin, source, dotted)
        else:
            under[key], origin[dotted] = value, source(dotted)


def _dated(when: Mapping[str, str], dotted: str) -> str:
    """When this number was measured: the date of its own name, or else of the nearest table above it."""
    while dotted and dotted not in when:
        dotted = dotted.rpartition(".")[0]
    return when.get(dotted, "no date")


def _board(t: _Table) -> dict[str, Any]:
    if "serial" not in t.values and "port" not in t.values:
        raise t.wrong("serial", "is missing: `duo ports` prints it")
    return {**t.values, "baud": int(t.number("baud", least=1))}


def _arms(top: _Table) -> dict[str, ArmConfig]:
    arms = top.table("arms")
    squeeze = top.table("jaws").number("full_squeeze", least=0)
    found = {name: _arm(name, arms.table(name), squeeze) for name in ("left", "right")}
    taken = [i for arm in found.values() for i in arm.ids]
    if len(set(taken)) < len(taken):
        raise arms.wrong("right.ids", "has a servo number in it that is used twice")
    return found


def _arm(name: str, t: _Table, squeeze: float) -> ArmConfig:
    ids = tuple(int(i) for i in t.numbers("ids", 6, least=0))
    zero, stops = _zero_and_stops(t)
    low, high = ((stops[:5, k] + side * MARGIN - zero) / COUNTS_PER_RAD for k, side in ((0, 1), (1, -1)))
    low[0], high[0] = max(low[0], radians(t.numbers("pan", 2)[0])), min(high[0], radians(t.numbers("pan", 2)[1]))
    if (high - low < 0.2).any():
        raise t.wrong("stops", "leave a joint no room to move")
    b, g, f, lag = t.table("base"), t.table("gains"), t.table("feel"), t.numbers("lag", 5, 8)
    if (np.abs(lag[:, [0, 3, 4, 5]]).sum(1) > HANGS).any():
        raise t.wrong("lag", f"would set a goal more than {np.degrees(HANGS):.0f} degrees beside a joint that stands still")
    turns = {key: radians(b.number(key)) for key in ("turn", "tip_x", "tip_z")}
    return ArmConfig(
        name=name, ids=ids, base=Base(x=b.number("x"), z=b.number("z"), y=b.number("y"), **turns),
        zero=zero, low=low, high=high, home=_home(low, high), jaws=_jaws(t, stops[5], squeeze),
        gains=Gains(**{key: tuple(int(v) for v in g.numbers(key, 5, least=0))
                       for key in ("p_move", "d_move", "p_rest", "d_rest")}),
        speed=np.radians(t.numbers("speed", 5, least=1)), push=np.radians(t.numbers("push", 5, least=1)),
        lag=lag,
        feel=Feel(room=np.radians(f.numbers("room", 5, least=0)), per_speed=f.numbers("per_speed", 5, least=0)),
        landing=t.numbers("landing", 4),
        offsets=tuple(int(v) for v in t.numbers("offsets", 6)) if "offsets" in t.values else None)


def _zero_and_stops(t: _Table) -> tuple[np.ndarray, np.ndarray]:
    """Each joint's zero (5,) and everybody's stops (6, 2), raw counts. One that hasn't been measured is worked out from the
    other and from the ranges in the URDF; with neither, every servo is taken to stand at 2048 in the middle of its range."""
    zero = next((t.numbers(key, 5) for key in ("zero", "zero_about") if key in t.values), None)
    if "stops" in t.values:
        stops = t.numbers("stops", 6, 2)
        if (stops[:, 1] - stops[:, 0] < 4 * MARGIN).any():
            raise t.wrong("stops", "has a joint whose low stop isn't below its high one")
        return zero_from_stops(stops) if zero is None else zero, stops
    zero = np.full(5, 2048.0) if zero is None else zero
    ends = zero[:, None] + COUNTS_PER_RAD * np.stack([LOW, HIGH], 1)
    return zero, np.vstack([ends, [1450, 3050]])


def zero_from_stops(stops: np.ndarray) -> np.ndarray:
    """(5,) raw counts where the zeros are if each joint's range lies between its stops, (5 or 6, 2) raw counts, as the URDF has it."""
    return stops[:5].mean(1) - COUNTS_PER_RAD * (LOW + HIGH) / 2


def _home(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The folded pose inside this arm's own range. A hand that was mounted the other way round folds with its roll half a turn
    from there: the jaws close along the arm all the same."""
    home = HOME.copy()
    if home[4] > high[4] - SPARE:
        home[4] -= pi
    return np.clip(home, low + SPARE, high - SPARE)


def _jaws(t: _Table, stops: np.ndarray, squeeze: float) -> JawTable:
    """The jaw table of one arm. Until it has been measured: an SO-101's jaws, closed at the servo's low stop. Past the widest thing it was
    measured with it goes on as JAWS_OPEN does from there, and not by the slope of its own last piece: a table that ended at 30 mm opened 10
    degrees too little for 95 like that."""
    closed, opened = (tuple(v) for v in zip(*JAWS_OPEN))
    j = _Table({"counts": [stops[0] + c for c in closed], "mm": opened, "empty": stops[0] + 20, **t.values.get("jaws", {})},
               t.dotted("jaws"))
    counts, mm = j.numbers("counts", 0), j.numbers("mm", 0, least=0)
    if len(counts) != len(mm) or len(counts) < 2 or (np.diff(counts) <= 0).any() or (np.diff(mm) <= 0).any():
        raise j.wrong("counts", "and mm have to be two rising lists of the same length")
    on = counts[-1] - _along(mm[-1], opened, closed)
    beyond = [(c + on, width) for c, width in JAWS_OPEN if width > mm[-1]]
    return JawTable(counts=(*counts.tolist(), *(c for c, _ in beyond)), mm=(*mm.tolist(), *(float(width) for _, width in beyond)),
                    measured=float(mm[-1]), empty=max(0.0, _along(j.number("empty"), counts, mm)),
                    full_squeeze=j.number("full_squeeze", squeeze, least=0), low=float(counts[0]) - JAWS_PAST,
                    high=float(stops[1]) - MARGIN)


def _camera(t: _Table) -> CameraConfig:
    search = tuple(int(v) for v in t.numbers("search", 4, least=0))
    if search[0] >= search[2] or search[1] >= search[3]:
        raise t.wrong("search", "has to be left, top, right, bottom, in pixels")
    source = t.get("source")
    if not isinstance(source, (str, int)):
        raise t.wrong("source", "has to be an address or the number of a webcam")
    typed = ("source", "search", "dark", "lamps")
    return CameraConfig(source=source, search=search, map={k: v for k, v in t.values.items() if k not in typed},
                        dark=t.number("dark", least=0), lamps=tuple((float(a), float(b)) for a, b in (t.numbers("lamps", 0, 2) if t.get("lamps") != [] else ())))


def _desk(top: _Table) -> DeskConfig:
    t = top.table("desk")
    outline = t.numbers("outline", 0, 2)
    near, far = t.numbers("reach", 2, least=0)
    if len(outline) < 3:
        raise t.wrong("outline", "needs at least three corners")
    if near >= far:
        raise t.wrong("reach", "has to be nearest, farthest")
    fixed = tuple(_solid(f) for f in t.rows("fixed"))
    places = {name: _place(name, p, top) for name, p in top.tables("places")}
    return DeskConfig(outline=tuple((float(x), float(z)) for x, z in outline), reach=(float(near), float(far)), fixed=fixed,
                      places=places, wheel=dict(t.table("wheel").values) if "wheel" in t.values else {})


def _solid(t: _Table) -> Solid:
    long = t.number("long", least=0)
    return Solid(name=t.text("name"), x=t.number("x"), z=t.number("z"), yaw=radians(t.number("yaw", 0.0)), long=long,
                 wide=t.number("wide", long, least=0), foot=t.number("foot", 0.0), high=t.number("high", least=0),
                 round=bool(t.values.get("round", False)))


def _place(name: str, t: _Table, top: _Table) -> Place:
    up = t.text("up", "flat")
    if up not in ("flat", "edge", "end"):
        raise t.wrong("up", 'has to be "flat", "edge" or "end"')
    return Place(x=t.number("x"), z=t.number("z"), yaw=radians(t.number("yaw", 0.0)), foot=t.number("foot", 0.0), up=up,
                 kind=t.text("kind", name if name in dict(top.tables("kinds")) else "log"), name=name)


def _kinds(top: _Table) -> dict[str, Kind]:
    found = {}
    for name, t in top.tables("kinds"):
        size = t.numbers("size", 3, least=1)
        is_round = bool(t.values.get("round", False))
        if size[0] < size[1] or (size[1] < size[2] and not is_round) or (is_round and size[0] != size[1]):
            raise t.wrong("size", "has to be long, wide, thick, the longest first; for a round one diameter, diameter, height")
        found[name] = Kind(name=name, size=tuple(float(v) for v in size), round=is_round,
                           tag=None if "tag" not in t.values else int(t.number("tag", least=0)),
                           tag_turn=radians(t.number("tag_turn", 0.0)),
                           count=None if "count" not in t.values else int(t.number("count", least=0)),
                           grams=t.number("grams", 20.0, least=0.1), squeeze=t.number("squeeze", 1.0, least=0, most=1))
    return found


def _along(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """The broken line through (xs, ys) at x; past its ends the first and last piece go on."""
    i = min(max(int(np.searchsorted(xs, x, "right")) - 1, 0), len(xs) - 2)
    return float(ys[i] + (x - xs[i]) * (ys[i + 1] - ys[i]) / (xs[i + 1] - xs[i]))


# ------------------------------------------------------------------ writing
def save_measured(config: Config, section: str, values: Mapping[str, Any], *, left_over: float, note: str) -> Path:
    """Write one calibration's result into duo.measured.toml (`section` such as "arms.left"), dated, with what the fit left
    over and one line on how it was measured. The old values stay in the file as a comment. -> the file

    `values` are as they stand in the file: degrees and raw counts. `config` itself doesn't change: `load` it again. Raises OSError when
    somebody keeps the file open for longer than PATIENCE; then it is as it was."""
    file = config.file.with_name(MEASURED)
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else [
        "# Written by `duo calibrate`. Where duo.toml has the same number, this one counts. Degrees, mm, raw servo counts."]
    when = f"{time.strftime('%Y-%m-%d %H:%M')}, left over {left_over:.3g}: {note}"
    for key, value in values.items():
        _put(lines, section, key, _write(value), keep=True)
        _put(lines, "when", f'"{section}.{key}"', _write(when), keep=False)
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)                           # never leave a file behind that can't be read
    new = file.with_suffix(".new")
    new.write_text(text, encoding="utf-8", newline="\n")
    late = time.monotonic() + PATIENCE
    while True:
        try:
            os.replace(new, file)
            return file
        except PermissionError:                   # Windows refuses for as long as somebody reads the old one
            if time.monotonic() > late:
                new.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def as_toml(section: str, values: Mapping[str, Any]) -> str:
    """One section of a toml file."""
    return "\n".join([f"[{section}]", *(f"{key} = {_write(value)}" for key, value in values.items())])


def _write(value: Any) -> str:
    """A value the way a toml file has it."""
    if isinstance(value, Mapping):
        return "{ " + ", ".join(f"{k} = {_write(v)}" for k, v in value.items()) + " }"
    if isinstance(value, (str, bool)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (Sequence, np.ndarray)):
        rows = [_write(v) for v in value]
        nested = any(row.startswith("[") and len(row) > 20 for row in rows)
        return "[\n  " + ",\n  ".join(rows) + ",\n]" if nested else "[" + ", ".join(rows) + "]"
    return str(int(value)) if float(value).is_integer() else f"{float(value):.7g}"


def _put(lines: list[str], section: str, key: str, value: str, *, keep: bool) -> None:
    """Set one key in one [section] of a toml text, in place. With `keep` the old value stays above it as a comment."""
    new = f"{key} = {value}".split("\n")
    header, spans = _spans(lines, section)
    if header is None:
        lines += ["", f"[{section}]", *new]
    elif key in spans:
        a, b = spans[key]
        lines[a:b] = ([f"# was: {lines[a]}", *(f"# {line}" for line in lines[a + 1:b])] if keep else []) + new
    else:
        end = max([header + 1, *(b for _, b in spans.values())])
        lines[end:end] = new


def _spans(lines: Sequence[str], section: str) -> tuple[int | None, dict[str, tuple[int, int]]]:
    """Where [section] begins, and for each of its keys the lines its value takes up. A list may go over several lines, and then
    a line that begins with a bracket is not a new section: so the brackets are counted."""
    header, here, depth, key, spans = None, "", 0, "", {}
    for n, line in enumerate(lines):
        bare = re.sub(r'"(?:\\.|[^"\\])*"', '""', line).split("#")[0].strip()
        if depth == 0 and bare.startswith("["):
            here = line.split("#")[0].strip().strip("[]").strip()
            header = n if here == section and header is None else header
            continue
        if depth == 0 and "=" in bare:
            key = line.split("=")[0].strip()
            if here == section:
                spans[key] = (n, n + 1)
        elif depth > 0 and here == section:
            spans[key] = (spans[key][0], n + 1)
        depth += sum(bare.count(c) for c in "[{") - sum(bare.count(c) for c in "]}")
    return header, spans
