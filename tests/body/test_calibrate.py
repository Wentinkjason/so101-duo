"""calibrate.limits and calibrate.lag, and the book-keeping round them."""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from duo import calibrate, driver
from duo.calibrate import Measured, lag, limits
from duo.config import COUNTS_PER_RAD, Config, Feel, load, save_measured
from duo.errors import DuoError, NotSafe, PortTaken
from duo.guard import Lookout, PortLock
from duo.kinematics import ALONG, HOME
from duo.motion import DT, Lag, Ride, columns, pace
from duo.plan.room import Room
from duo.sim.arms import Truth
from duo.world import Desk, Solid

from .conftest import ROOT, Arms, claw

IDS = (1, 2, 3, 4, 5, 6)


# ------------------------------------------------------------------ limits
class ByHand:
    """Six limp servos that somebody moves: each joint goes to and fro between two stops, in counts that wrap as the real ones'."""

    def __init__(self, stops: list[tuple[float, float]], homing: list[int], *, lazy: int | None = None) -> None:
        self.ids, self.stops, self.homing = IDS, np.array(stops, float), np.array(homing)
        self.t, self.lazy, self.on, self.written = 0.0, lazy, np.zeros(6, bool), []

    def read(self) -> np.ndarray:
        """Every joint at its own pace, and not quite to the stop every time."""
        pace = np.array([0.11, 0.13, 0.09, 0.15, 0.08, 0.2])
        part = 0.5 - 0.5 * np.cos(2 * np.pi * pace * self.t)
        if self.lazy is not None:
            part[self.lazy] *= 0.5
        low, high = self.stops.T
        return np.rint(low + (high - low) * part - self.homing) % 4096

    def powered(self) -> np.ndarray:
        return self.on

    def clock(self) -> float:
        return self.t

    def nap(self, seconds: float) -> None:
        self.t += seconds

    def settings(self, names: list[str]) -> dict[int, dict[str, int]]:
        return {id: {"Homing_Offset": int(h)} for id, h in zip(self.ids, self.homing)}

    def setup(self, settings: dict[int, dict[str, int]]) -> dict:
        self.written.append(settings)
        for id, values in settings.items():
            self.homing[self.ids.index(id)] = values["Homing_Offset"]
        return {}


def own_copy(desk_folder: Path, folder: Path) -> Config:
    """The desk again, to write into."""
    for name in ("duo.toml", "duo.measured.toml"):
        shutil.copy(desk_folder / name, folder)
    return load(folder / "duo.toml")


STOPS = [(2362, 5074), (3897, 6243), (867, 3092), (833, 3125), (1700, 5580), (1450, 3074)]
"""as three of them came out of the box: running over 4095 in the middle of their travel"""


def test_a_sweep_by_hand_finds_every_stop() -> None:
    hand, said = ByHand(STOPS, [0] * 6), []
    found = limits.sweep(hand, IDS, say=said.append)
    span = found.high - found.low
    assert np.abs(span - [b - a for a, b in STOPS]).max() < 5 and hand.t > 2 / 0.08 * 0.8
    assert np.abs((found.low - [a for a, _ in STOPS] + 2048) % 4096 - 2048).max() < 5      # the turns counted from where it began
    assert len(said) == 7 and "roll: 341 degrees" in " ".join(said) and said[-1].endswith("0 to go.")


def test_a_joint_nobody_moved_is_named() -> None:
    with pytest.raises(DuoError, match="both ends twice: elbow$"):
        hand = ByHand(STOPS, [0] * 6)
        hand.stops[2] = [1000, 1200]              # somebody only brushes past it
        limits.sweep(hand, IDS, say=lambda text: None, seconds=60)
    with pytest.raises(NotSafe, match="motors are on"):
        hand = ByHand(STOPS, [0] * 6)
        hand.on[1] = True
        limits.sweep(hand, IDS)


def test_centring_ends_the_wrapping_and_leaves_the_others_alone() -> None:
    hand, said = ByHand(STOPS, [0, 0, 120, 0, 0, 0]), []
    found = limits.centre(hand, IDS, limits.sweep(hand, IDS, say=said.append), say=said.append)
    assert set(hand.written[0]) == {1, 2, 5} and "five seconds" in said[-1]
    assert (found.low > 35).all() and (found.high < 4060).all()
    assert np.abs((found.low + found.high)[[0, 1, 4]] / 2 - 2048).max() < 2
    assert np.abs(found.low[2] - (867 - 120)) < 5
    again = limits.sweep(hand, IDS, say=said.append)      # and read once more, in the new counts, nothing wraps
    assert np.abs(again.low - found.low).max() < 5 and np.abs(again.high - found.high).max() < 5
    assert limits.centre(hand, IDS, again) is again and len(hand.written) == 1
    assert all(-2047 <= h <= 2048 for h in hand.homing)


class BothArms(ByHand):
    """Two limp arms that somebody moves, and folds up when he is told to, his hands `off` degrees from where they should be."""

    def __init__(self, stops: list[tuple[float, float]], homing: list[int], *, off: float = 0.0) -> None:
        super().__init__(stops, homing)
        self.ids, self.folded, self.port = tuple(range(1, 13)), False, "open"
        pose = COUNTS_PER_RAD * (np.r_[HOME[:4], ALONG - np.pi / 2] + np.radians([off, -off, off, off, off]))
        self.pose = np.concatenate([np.r_[zero + pose, 1700] for zero in TRUE])

    def read(self) -> np.ndarray:
        if self.folded:
            return np.rint(self.pose - self.homing) % 4096
        pace = np.tile([0.11, 0.13, 0.09, 0.15, 0.08, 0.2], 2)
        low, high = self.stops.T
        return np.rint(low + (high - low) * (0.5 - 0.5 * np.cos(2 * np.pi * pace * self.t)) - self.homing) % 4096

    def powered(self) -> np.ndarray:
        return np.zeros(12, bool)

    def hear(self, line: str) -> None:
        self.folded = "fold the arm up" in line

    def close(self) -> None:
        self.port = "closed"


REAL = [(675, 3382), (901, 3211), (867, 3092), (833, 3125), (1091, 4040), (1624, 3074)]
OTHER = [(672, 3384), (883, 3229), (871, 3087), (827, 3168), (108, 3988), (1685, 3064)]
TRUE = np.array([[1995, 1999, 2048, 2021, 922], [1995, 2054, 2079, 2021, -39]], float)
"""two arms, and where their zeros truly are. They were put together otherwise: the stops of their rolls lie elsewhere, and so do their hands"""


def swept(monkeypatch: pytest.MonkeyPatch, config: Config, bus: BothArms, arm: str = "left") -> tuple[Measured, Config]:
    """`duo calibrate limits` with these servos on the port. -> what it says, and the desk as it is read again"""
    asked: list[bool] = []
    monkeypatch.setattr(driver, "open_servos", lambda config, *, calibrated=True: asked.append(calibrated) or bus)
    found, = calibrate.by_hand(config, arm=arm, say=bus.hear)
    assert asked == [False] and bus.port == "closed" and PortLock(config.runs).owner() is None
    return found, load(config.file)


def test_a_new_arm_begins_with_a_persons_hands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is measured, no camera and no map. Afterwards it is known about where every joint is, also the roll of a hand that was screwed on the
    other way round, which no stop tells. It doesn't count as measured."""
    shutil.copy(ROOT / "docs" / "duo.example.toml", tmp_path / "duo.toml")
    config = load(tmp_path / "duo.toml")
    assert calibrate.next_one(config).startswith("Next: `duo calibrate limits --arm left`. That takes both arms limp")
    found, config = swept(monkeypatch, config, BothArms(REAL + OTHER, [0] * 12, off=5))
    off = np.degrees((config.arm("left").zero - TRUE[0]) / COUNTS_PER_RAD)
    assert found.good and np.abs(off[:4]).max() < 9 and abs(off[4] - 5) < 0.5
    assert config.knows("arms.left.stops") and not config.knows("arms.left.zero") and config.arm("left").offsets == (0,) * 6
    assert "limits --arm right" in calibrate.next_one(config)
    _, config = swept(monkeypatch, config, BothArms(REAL + OTHER, [0] * 12), "right")
    assert abs(config.arm("right").zero[4] - TRUE[1, 4]) < 3
    assert "`duo calibrate camera`" in calibrate.next_one(config)


def test_a_joint_that_stopped_short_is_no_stop(desk_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """16 degrees short, and the hand would come down 26 mm too low. Nothing is written, into the file or into a servo."""
    config = own_copy(desk_folder, tmp_path)
    before, short = config.file.with_name("duo.measured.toml").read_bytes(), list(REAL)
    short[1] = (901 + 182, 3211)
    bus = BothArms(short + OTHER, [0] * 12)
    found, _ = swept(monkeypatch, config, bus)
    assert not found.good and "the lift turned by 187 degrees, and an SO-101's turns by 200" in found.words and not bus.written
    assert config.file.with_name("duo.measured.toml").read_bytes() == before


def test_a_zero_goes_with_the_offset_it_was_measured_with(desk_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Another program has made the lift, the roll and the jaws add something else to what they read. The stops, the zeros and the jaws' table all move
    with them: for the same place on the desk every joint stands where it stood."""
    config = own_copy(desk_folder, tmp_path)
    save_measured(config, "arms.left", {"offsets": [0] * 6}, left_over=0, note="read from the servos at the first start")
    before = (config := load(config.file)).arm("left")
    by = np.array([0, 60, 0, 0, -900, 25])
    found, after = swept(monkeypatch, config, BothArms(REAL + OTHER, [*by, *[0] * 6]))
    after = after.arm("left")
    moved = by.copy()
    moved[4] = after.offsets[4]                   # this one ran over 4095 then, so it was put right as well
    assert found.good and after.offsets == tuple(moved.tolist())
    assert np.abs(after.zero - (before.zero - moved[:5])).max() < 0.2 and np.abs(after.low - before.low).max() < 0.04
    assert np.allclose(np.array(after.jaws.counts), np.array(before.jaws.counts) - 25) and after.jaws.empty == pytest.approx(before.jaws.empty, abs=0.1)
    again, same = swept(monkeypatch, load(config.file), BothArms(REAL + OTHER, [*moved, *[0] * 6]))
    assert set(again.values) == {"stops", "offsets"}, "nothing has changed since, so the zeros keep their date"


def test_an_arm_that_was_in_pieces_is_not_the_one_that_was_measured(desk_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, horn = own_copy(desk_folder, tmp_path), list(REAL)
    horn[2] = (867 + 400, 3092 + 400)             # the elbow's horn sits 35 degrees farther round
    found, _ = swept(monkeypatch, config, BothArms(horn + OTHER, [0] * 12))
    assert not found.good and "the elbow has its stops 35 degrees from where they were" in found.words


def test_nobody_else_may_have_the_arms(config: Config, tmp_path: Path) -> None:
    config, lock = replace(config, runs=tmp_path), PortLock(tmp_path)
    lock.take()
    with pytest.raises(PortTaken):
        limits.measure(config, "left")
    lock.release()


# ------------------------------------------------------------------ lag
class Bench:
    """As much of a Duo as calibrate.lag needs."""

    world, camera = "a simulated one", None

    def __init__(self, config: Config, arms: Arms) -> None:
        self.config, self.body, self._room, self.looks = config, Lookout(arms.body, config, lambda: None), None, 0

    def ready(self, *, measured: bool) -> None:
        assert not measured

    def look(self) -> None:
        self.looks += 1

    def hand(self, arm: str) -> Bench:
        self._room = Room((), self.config.arm(arm).base)
        return self

    def room(self) -> Room:
        return self._room


def test_a_fresh_arm_learns_how_it_trails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An arm as it comes, whose joints trail otherwise than an arm is believed to before it is measured. After one tour it flies
    its path several times closer, and knows how fast it really is."""
    monkeypatch.setattr(lag, "SPEEDS", (1.4,))      # (the slow rounds, and half the spots, add little in here but a minute)
    monkeypatch.setattr(lag, "SPOTS", lag.SPOTS[::2])
    monkeypatch.setattr(lag, "TURNS", lag.TURNS[::2])
    shutil.copy(ROOT / "docs" / "duo.example.toml", tmp_path / "duo.toml")
    before = load(tmp_path / "duo.toml")
    truth = Truth(lag=(0.055, 0.045, 0.05, 0.06, 0.075, 0.03))

    def worst(config: Config) -> float:
        """Degrees off on a way out and across, flown at the same speed both times."""
        arms, arm = Arms(config, truth=truth), before.arm("right")
        there, on = (claw(arm, arm.base.x + x, 90, -180, lean=0.3, roll=arm.home[4]) for x in (-80, 90))
        path = np.vstack([np.linspace(arm.home, there, 90), np.linspace(there, on, 90)[1:]])
        flown = arms.body.wait(arms.body.ride("right", Ride(pace(path, arm.speed, arm.push), feel=3.0)))[0]
        return np.degrees(flown.worst).max()

    bench = Bench(before, Arms(before, truth=truth))
    found = calibrate.run(bench, "lag", arm="right")[0]
    assert found.good and found.left_over < 0.3 and "tour" in found.words and bench.looks == 1, "the way goes round what stands on the desk now"
    after = load(tmp_path / "duo.toml")
    assert worst(after) < 0.4 * worst(before) and worst(after) < 1.0
    arm = after.arm("right")
    assert np.abs(arm.lag[:, 1] + arm.lag[:, 7] + arm.lag[:, 2] - truth.lag[:5]).max() < 0.006      # what it makes of 1 rad/s
    assert (arm.speed >= before.arm("right").speed - 1e-3).all() and np.degrees(arm.speed).min() > 120      # the simulated ones can do 150 and more
    assert (np.degrees(arm.feel.room) >= 0.9).all() and np.degrees(arm.feel.room).max() < 3
    assert after.origin["arms.right.speed"].startswith("duo.measured.toml, 20") and "arms.left.lag" in after.origin
    assert np.allclose(after.arm("left").lag, before.arm("left").lag)      # and nothing of it goes to the other arm


def test_the_fit_explains_a_real_flight() -> None:
    """Seven seconds of a real arm: fitted on every other one of them, tried on the rest."""
    flight = np.load(Path(__file__).parent / "desk" / "flight.npy").astype(float)
    ticks, c = np.zeros((len(flight), 19)), columns("left")
    ticks[:, c["t"]], ticks[:, c["rate"]] = np.arange(len(flight)) * DT, 1.0
    ticks[:, c["plan"]], ticks[:, c["goal"]], ticks[:, c["at"]] = np.split(flight, 3, axis=1)
    even = (np.arange(len(ticks)) // 100) % 2 == 0
    weights = lag.fit(ticks[even])["lag"]
    told, at, v, a, honest = lag._parts(ticks[~even])
    off = (told - at - (Lag.features(at, v, a) * weights).sum(2))[honest] * COUNTS_PER_RAD
    assert honest.mean() > 0.8 and np.sqrt((off**2).mean(0)).max() < 5
    nothing = (told - at)[honest] * COUNTS_PER_RAD
    assert np.sqrt((off**2).mean()) < 0.25 * np.sqrt((nothing**2).mean())


def test_enough_flying_needs_no_tour(config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The records of ordinary jobs say the same, but not how fast a joint could go, nor what it feels like to touch nothing."""
    from duo.record import Record

    a, arm = Arms(config), config.arm("left")
    a.body.record = Record(config.runs, "some job")
    spots = [claw(arm, x, 80, z, roll=ALONG + turn) for x, z, turn in ((-100, -160, -0.3), (90, -190, 0.3), (0, -220, -0.3), (-60, -130, 0.3))]
    a.body.wait(*[a.fly("left", q, share=s) for s in (0.5, 0.8, 1.0) * 3 for q in spots])
    a.body.record.close("done")
    a.body.record = None
    monkeypatch.setattr(lag, "ENOUGH_TICKS", 1500)
    monkeypatch.setattr(lag, "tour", lambda *a: pytest.fail("it flew a tour"))
    found = lag.measure(Bench(config, a), "left")
    assert set(found.values) == {"lag"} and found.good and "newest jobs" in found.words

    def flew(*a: object) -> None:
        raise NotSafe("it flew a tour")

    monkeypatch.setattr(lag, "tour", flew)
    never = replace(config, origin={k: v for k, v in config.origin.items() if k != "arms.left.speed"})
    with pytest.raises(NotSafe):                  # nobody has found out how fast this arm can go, and those jobs don't say it
        lag.measure(Bench(never, a), "left")
    ticks = lag._recent(config.runs, "left")
    ticks[:, [5, 10, 16]] = ticks[0, [5, 10, 16]]                                   # in these the roll stood still: how it trails isn't in them
    monkeypatch.setattr(lag, "_recent", lambda runs, arm: ticks)
    with pytest.raises(NotSafe):
        lag.measure(Bench(config, a), "left")


# ------------------------------------------------------------------ the book-keeping
def test_only_what_is_good_is_written(tmp_path: Path, desk_folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("duo.toml", "duo.measured.toml"):
        shutil.copy(desk_folder / name, tmp_path)
    config = load(tmp_path / "duo.toml")
    bench, said = type("Duo", (), {"config": config, "world": None, "ready": lambda self, measured: None})(), []
    results = {"left": Measured("lag", {"landing": [1, 2, 3, 4], "kinds.cube": {"tag_turn": 2.5}}, 0.4, "mm", True, "fine"),
               "right": Measured("lag", {"landing": [9, 9, 9, 9]}, 7.0, "mm", False, "no good")}
    monkeypatch.setattr(lag, "measure", lambda duo, arm: results[arm])
    assert calibrate.run(bench, "lag", say=said.append) == [results["left"], results["right"]]
    assert said == ["lag, left arm: fine. Left over: 0.4 mm.", "lag, right arm: no good. Nothing was written."]
    after = load(tmp_path / "duo.toml")
    assert after.arm("left").landing.tolist() == [1, 2, 3, 4] and after.arm("right").landing[3] == -0.4
    assert np.degrees(after.kinds["cube"].tag_turn) == pytest.approx(2.5) and "left over 0.4: lag. fine" in after.origin["arms.left.landing"]
    with pytest.raises(ValueError, match="no calibration called"):
        calibrate.run(bench, "mood")
    bench.config = load(shutil.copy(ROOT / "docs" / "duo.example.toml", tmp_path / "new.toml"))
    (tmp_path / "duo.measured.toml").unlink()
    bench.config = load(tmp_path / "new.toml")
    with pytest.raises(NotSafe, match="First `duo calibrate limits --arm left`"):    # an arm nobody knows anything about isn't flown
        calibrate.run(bench, "touch")
    with pytest.raises(NotSafe, match="by_hand"):
        calibrate.run(bench, "limits")


def test_a_result_waits_for_who_reads_the_file(tmp_path: Path, desk_folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows lets nobody replace a file that somebody has open. For a moment that is waited out. When it stays so, the numbers are said, because
    minutes of measuring hang on them, and the other arm is measured all the same."""
    config, replaced, refusals = own_copy(desk_folder, tmp_path), os.replace, [PermissionError("somebody reads it")] * 3
    bench = type("Duo", (), {"config": config, "world": None, "ready": lambda self, measured: None})()
    monkeypatch.setattr(lag, "measure", lambda duo, arm: Measured("lag", {"speed": [161, 162, 163, 164, 165]}, 0.4, "degrees", True, "fine"))

    def barred(a: object, b: object) -> None:
        if refusals and str(b).endswith("duo.measured.toml"):
            raise refusals.pop()
        replaced(a, b)

    monkeypatch.setattr(os, "replace", barred)
    assert calibrate.run(bench, "lag", arm="left")[0].good and np.degrees(load(config.file).arm("left").speed[4]) == pytest.approx(165)
    monkeypatch.setattr("duo.config.PATIENCE", 0.1)
    refusals, said = [PermissionError("somebody reads it")] * 50, []
    before = load(config.file)
    assert [m.good for m in calibrate.run(bench, "lag", say=said.append)] == [False, False]
    assert len(said) == 2 and "[arms.right]\nspeed = [161, 162, 163, 164, 165]" in said[1] and "somebody reads it" in said[1]
    assert load(config.file).origin == before.origin and not config.file.with_name("duo.measured.new").exists()


def test_what_is_old_and_what_was_never_done(tmp_path: Path, config: Config) -> None:
    shutil.copy(ROOT / "docs" / "duo.example.toml", tmp_path / "duo.toml")
    fresh = load(tmp_path / "duo.toml")
    assert "limits, left arm: never measured" in calibrate.stale(fresh) and len(calibrate.stale(fresh)) == 11
    save_measured(fresh, "arms.left", {"zero": [2048] * 5}, left_over=0, note="today")
    left = [line for line in calibrate.stale(load(tmp_path / "duo.toml"), time.time() + 86400 * 9) if line.startswith("hand")]
    assert left == ["hand, left arm: 9 days old", "hand, right arm: never measured"]
    assert calibrate.age(type("Duo", (), {"config": config})())[0].startswith("touch, left arm: never")


def test_a_joint_that_cant_keep_up_gets_less_push(config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An arm with another one's numbers: its lift has more to turn than it is believed to, and stays behind when it has to set off hard. That
    is no bump. It goes on from there with less push, and says so."""
    monkeypatch.setattr(lag, "SPEEDS", (0.5, 1.0))
    monkeypatch.setattr(lag, "SPOTS", lag.SPOTS[::3])
    monkeypatch.setattr(lag, "TURNS", lag.TURNS[::3])
    a, arm = Arms(config), config.arm("right")
    lift = a.world.motors["right"].speed[1]
    a.world.model.dof_armature[lift] *= 12
    flown = lag.tour(Bench(config, a), "right")
    assert not flown.broke_off and flown.push[1] < 0.8 * arm.push[1] and np.allclose(np.delete(flown.push, 1), np.delete(arm.push, 1))
    assert np.degrees(np.abs(a.loop.state().q["right"] - arm.home)).max() < 2       # back where it began
    assert len(flown.ticks) > lag.LEAST_TICKS


def test_a_tour_that_meets_something_isnt_thrown_away(config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A post that nobody knows of. It backs out, and fits what it has flown until then, if that is enough."""
    monkeypatch.setattr(lag, "SPEEDS", (0.5, 1.0))
    monkeypatch.setattr(lag, "_recent", lambda runs, arm: np.zeros((0, 19)))
    monkeypatch.setattr(lag, "LEAST_TICKS", 500)
    config = replace(config, runs=tmp_path)
    a = Arms(config, Desk(fixed=(Solid("post", 212.0, -95.0, 0.0, 20.0, 20.0, 0.0, 220.0),)))
    found = lag.measure(Bench(config, a), "right")
    assert "lag" in found.values and "It broke off: the right arm met something with its" in found.words and "push" not in found.values
    assert np.degrees(np.abs(a.loop.state().q["right"] - config.arm("right").home)).max() < 2


def test_an_arm_that_swings_on_has_met_nothing(config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Asked for 1.4 times what its roll can really do, it stays behind and is stopped while it is fast. It comes to rest before it goes on, or its own
    swing would be the second touch and the third, and the whole tour be called off on an empty desk."""
    monkeypatch.setattr(lag, "SPEEDS", (1.4,))
    known = {name: replace(arm, speed=np.radians([152, 148, 153, 139, 182]), push=load(ROOT / "docs" / "duo.example.toml").arm(name).push,
                           feel=Feel(np.full(5, lag.LEAST_ROOM), np.full(5, lag.LEAST_PER_SPEED)))
             for name, arm in config.arms.items()}
    config = replace(config, runs=tmp_path, arms=known)
    flown = lag.tour(Bench(config, Arms(config)), "left")
    how = [note["how"] for note in lag.read(next(tmp_path.glob("*lag*")))[0]["notes"]]
    assert how[0] == "bump" and how[-1] == "done" and not flown.broke_off, how
