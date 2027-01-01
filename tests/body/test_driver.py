"""The driver in a process of its own, with real processes and pretend servos on the real clock: docs/DESIGN.md, 4.4 and 4.5."""
from __future__ import annotations

import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from duo import guard
from duo.config import Config, load
from duo.driver import Driver, _Board
from duo.errors import DriverGone, NotSafe, PortTaken, ServoError, Stopped
from duo.motion import DT, Gate, Ride, columns
from duo.record import Record, read

from .pretend import OnTheClock, out_and_back


def desk_in(folder: Path, desk_folder: Path) -> Config:
    """A desk of its own: a driver writes into its runs folder."""
    for name in ("duo.toml", "duo.measured.toml"):
        shutil.copy(desk_folder / name, folder)
    return load(folder / "duo.toml")


def started(config: Config) -> Driver:
    """A driver with both arms awake."""
    driver = Driver(config, open_bus=OnTheClock)
    driver.wake("left")
    driver.wake("right")
    time.sleep(0.4)
    return driver


@pytest.fixture(scope="module")
def driver(desk_folder: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Driver]:
    """One for all the tests that leave it as it was: a process takes a few seconds to start."""
    found = started(desk_in(tmp_path_factory.mktemp("driver"), desk_folder))
    yield found
    found.close()


@pytest.fixture
def config(desk_folder: Path, tmp_path: Path) -> Config:
    """For those that don't."""
    return desk_in(tmp_path, desk_folder)


def until(happens, limit: float = 5.0) -> None:
    """Wait for something that another process does."""
    end = time.time() + limit
    while not happens():
        assert time.time() < end, "it never happened"
        time.sleep(0.01)


def test_it_flies_two_rides_with_gates_on_the_real_clock(driver: Driver) -> None:
    config = driver.config
    rides = {"right": Ride(out_and_back(config, "right").q, name="second", gates=(Gate(40, "first", 120),), group="both"),
             "left": Ride(out_and_back(config, "left").q, jaws=35.0, name="first", group="both")}
    with Record(config.runs, "two rides") as record:
        driver.record = record
        began = time.perf_counter()
        tickets = [driver.ride(arm, ride) for arm, ride in rides.items()]
        assert time.perf_counter() - began < 0.1
        time.sleep(0.3)
        state = driver.state()
        assert state.flying == {"left": "first", "right": "second"} and state.awake == {"left": True, "right": True}
        assert all(np.allclose(state.rest[arm], ride.q[-1]) for arm, ride in rides.items())      # where the next ride has to begin
        second, first = driver.wait(*tickets)
        took = time.perf_counter() - began
        driver.record = None
    assert first.why == second.why == "done"
    assert took == pytest.approx(second.seconds, abs=0.25) and second.seconds > first.seconds + 0.4
    assert np.degrees(np.maximum(first.worst, second.worst)).max() < 2
    ticks = read(record.folder)[1]
    spacing = np.diff(ticks[:, columns("left")["t"]])
    assert np.median(spacing) == pytest.approx(DT, abs=0.0005) and np.mean(spacing > DT + 0.003) < 0.05
    assert driver.state().jaws["left"] == pytest.approx(35, abs=1)
    until(lambda: len(driver.state().health) == 12)
    assert driver.state().health[3].volts == pytest.approx(5.4) and driver.state().health[3].fault == ""


def test_asking_where_the_arms_are_costs_nothing(driver: Driver) -> None:
    times, ages = [], []
    for _ in range(300):
        began = time.perf_counter()
        state = driver.state()
        times.append(time.perf_counter() - began)
        ages.append(began + times[-1] - state.t)
    assert np.median(times) < 0.0005
    assert min(ages) >= 0 and np.median(ages) < 0.015      # at most a tick old, on the clock of this process, too


def test_refusals_come_back_as_what_they_are(driver: Driver) -> None:
    config = driver.config
    with pytest.raises(ValueError, match="degrees from where the left arm will be"):
        driver.ride("left", Ride(config.arm("left").home[None] + 0.5))
    with pytest.raises(ValueError, match="ticket 77"):
        driver.wait(77)
    ticket = driver.ride("left", out_and_back(config, "left", 1.0))
    with pytest.raises(NotSafe, match="isn't folded up|motors stay on"):
        time.sleep(0.3)
        driver.limp("left")
    assert driver.wait(ticket)[0].why == "done"
    driver.limp("left")
    assert driver.state().awake == {"left": False, "right": True}
    driver.wake("left")
    assert driver.state().awake["left"]


def test_a_computer_that_stood_still_is_no_dead_driver(driver: Driver, monkeypatch: pytest.MonkeyPatch) -> None:
    """Everything has slept for a while, and the planner is the first to go on: the newest reading is old. It waits for the next."""
    looks = iter([10.0] * 5)
    written = driver._board.written
    monkeypatch.setattr(driver._board, "written", lambda: written() - next(looks, 0.0))
    assert driver.state().awake["left"] and next(looks, None) is None


def test_only_one_program_has_the_arms(driver: Driver) -> None:
    lock = guard.PortLock(driver.config.runs)
    assert lock.owner() == driver.pid
    with pytest.raises(PortTaken) as taken:
        Driver(driver.config, open_bus=OnTheClock)
    assert taken.value.pid == driver.pid and str(driver.pid) in str(taken.value)
    assert driver.state().awake["left"] and lock.owner() == driver.pid      # which doesn't trouble the first one


def no_servos(config: Config) -> OnTheClock:
    raise ServoError("no answer from servo 7")


def test_what_goes_wrong_at_the_start_is_said(config: Config) -> None:
    with pytest.raises(ServoError, match="servo 7"):
        Driver(config, open_bus=no_servos)
    assert guard.PortLock(config.runs).owner() is None


def test_the_planner_dies_and_the_arms_hold(config: Config, tmp_path: Path) -> None:
    """It is gone in the middle of a ride. The driver sees the pipe close, holds, writes down how it left them, and ends. Motors on."""
    note = tmp_path / "pid"
    planner = subprocess.run([sys.executable, str(Path(__file__).with_name("pretend.py")), str(config.file), str(note)], timeout=60,
                             env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert planner.returncode == 1
    until(lambda: guard.PortLock(config.runs).owner() is None)
    left = guard.left(config)
    assert not left.folded and "left arm stands out over the desk" in left.words and "holding still" in left.words
    servos = json.loads((config.runs / "left.json").read_text(encoding="utf-8"))
    assert all(servos["powered"])
    assert np.abs(np.subtract(servos["at"], servos["told"]))[:5].max() < 20      # where they stand is where they were told to
    state = json.loads((config.runs / "state.json").read_text(encoding="utf-8"))
    assert state["arms"]["left"]["flying"] == "" and state["stopped"]


def test_the_driver_dies_and_the_planner_is_told(config: Config) -> None:
    driver = started(config)
    ticket = driver.ride("left", out_and_back(config, "left"))
    time.sleep(0.8)
    os.kill(driver.pid, signal.SIGTERM)           # its own process, and no other
    with pytest.raises(DriverGone, match="hold the last goal"):
        driver.wait(ticket)
    for ask in (lambda: driver.wake("left"), driver.state, driver.hold, lambda: driver.ride("left", out_and_back(config, "left"))):
        with pytest.raises(DriverGone):
            ask()
    until(lambda: guard.PortLock(config.runs).owner() is None)      # the lock of a dead process is nobody's
    assert not guard.left(config).folded


@pytest.fixture
def alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody else on this computer has any arms, not even the other tests in here."""
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_a_stop_from_another_folder_holds_both_arms(alone: None, config: Config, desk_folder: Path, tmp_path: Path) -> None:
    """Typed in a folder with a duo.toml of its own, whose arms nobody flies. It finds the ones that are flown."""
    driver = started(config)
    (tmp_path / "elsewhere").mkdir()
    elsewhere = desk_in(tmp_path / "elsewhere", desk_folder)
    tickets = [driver.ride("left", out_and_back(config, "left")), driver.ride("right", out_and_back(config, "right"))]
    time.sleep(0.6)
    began = time.perf_counter()
    assert guard.running() == [config.runs]
    left = guard.stop(elsewhere)
    assert time.perf_counter() - began < 0.25
    assert not left.folded and "holding still" in left.words
    with pytest.raises(Stopped, match="duo stop"):
        driver.wait(*tickets)
    time.sleep(0.3)
    was = driver.state().q["left"]
    time.sleep(0.3)
    now = driver.state()
    assert np.degrees(np.abs(now.q["left"] - was)).max() < 0.2 and now.awake == {"left": True, "right": True}
    with pytest.raises(Stopped):
        driver.ride("left", Ride(now.q["left"][None]))
    guard.StopFlag(config.runs).down()
    time.sleep(0.1)
    assert driver.wait(driver.ride("left", Ride(now.q["left"][None])))[0].why == "done"
    driver.close()
    assert guard.PortLock(config.runs).owner() is None and "holding still" in guard.left(config).words
    assert guard.running() == []


def test_a_driver_that_hangs_is_noticed(config: Config) -> None:
    """It is there, but it gives no more readings and no answers. Nobody waits for it for ever, least of all a hold."""
    driver = started(config)
    ticket = driver.ride("left", out_and_back(config, "left"))
    (config.runs / "hang").touch()
    time.sleep(0.1)
    for ask in (driver.hold, driver.state, lambda: driver.wait(ticket)):
        driver._gone, began = "", time.perf_counter()      # (each as if it were the first to ask)
        with pytest.raises(DriverGone, match="hangs"):
            ask()
        assert time.perf_counter() - began < 1.0
    driver._gone, driver._board.written = "", time.perf_counter      # one that does give readings, but no answers
    with pytest.raises(DriverGone, match="doesn't answer"):
        driver._answer(0.2)
    driver.close()
    assert guard.PortLock(config.runs).owner() is None


def test_a_reader_isnt_caught_by_a_dead_writer(config: Config) -> None:
    """The driver was ended in the middle of noting where the arms are: the count stays odd for ever."""
    board = _Board(config, multiprocessing.get_context("spawn").RawArray("d", _Board.size(config)))
    board._numbers[0] = 7
    with pytest.raises(DriverGone, match="died while it noted"):
        board.read({})


def test_a_pulled_plug_is_told_and_written_down(config: Config) -> None:
    driver = started(config)
    ticket = driver.ride("left", out_and_back(config, "left"))
    time.sleep(0.6)
    (config.runs / "unplug").touch()
    with pytest.raises(DriverGone, match="servo board is gone.*hold the last goal"):
        driver.wait(ticket)
    until(lambda: guard.PortLock(config.runs).owner() is None)
    state = json.loads((config.runs / "state.json").read_text(encoding="utf-8"))
    assert "servo board is gone" in state["stopped"] and state["arms"]["left"]["flying"] == ""
    assert "Nobody flies them: the servo board is gone" in guard.left(config).words


def test_a_driver_that_hangs_is_ended_by_a_stop(alone: None, config: Config) -> None:
    """The port has died and the loop waits for it: nobody there to see the flag. Then the process is ended, and the servos hold.
    This stop was typed where there is no duo.toml at all."""
    driver = started(config)
    driver.ride("left", out_and_back(config, "left"))
    time.sleep(0.4)
    (config.runs / "hang").touch()
    time.sleep(0.1)
    began = time.perf_counter()
    left = guard.stop()
    assert 0.3 <= time.perf_counter() - began < 0.7 and not left.folded
    with pytest.raises(DriverGone):
        driver.hold()
    assert guard.running() == []
    with pytest.raises(NotSafe, match="nobody on this computer"):
        guard.stop()
