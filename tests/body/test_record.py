"""record: one folder a job; and motion.shaking, which reads it."""
from __future__ import annotations

import numpy as np
import pytest

from duo.config import Config
from duo.motion import DT, columns, shaking
from duo.record import COLUMNS, Record, read
from duo.world import Thing

from .conftest import claw


def test_a_job_is_written_down(config: Config, arms, tmp_path) -> None:
    a = arms()
    a.body.record = Record(tmp_path, "Tidy, the left side")
    ticket = a.fly("left", claw(config.arm("left"), 40, 70, -190), jaws=35.0)
    a.body.record.note("pick", thing=Thing("log", "log 3", 1.0, np.float64(2.0), 0.5), why=None)
    a.body.record.picture("look-01", np.zeros((40, 60, 3), np.uint8))
    a.body.wait(ticket)
    flown = a.loop.outcomes[ticket]
    folder = a.body.record.close("done")
    assert folder == a.body.record.close("twice does no harm") and folder.name.endswith("-tidy-the-left-side")
    assert sorted(p.name for p in folder.iterdir()) == ["job.json", "look-01.jpg", "ticks.npz"]
    job, ticks = read(folder)
    assert job["how"] == "done" and job["notes"][0]["thing"]["name"] == "log 3" and job["ticks"] == len(ticks)
    assert ticks.shape[1] == COLUMNS and len(ticks) >= flown.rows
    left, right = columns("left"), columns("right")
    assert np.allclose(np.diff(ticks[:, left["t"]]), DT)
    worst = np.abs(ticks[:, left["plan"]] - ticks[:, left["at"]]).max(0)
    assert np.allclose(worst, flown.worst, atol=1e-9)
    assert np.allclose(ticks[:, right["at"]], config.arm("right").home, atol=0.002)
    assert ticks[-1, left["jaws"]] == pytest.approx(config.arm("left").jaws.to_counts(35), abs=3)
    assert np.abs(ticks[:, left["goal"]] - ticks[:, left["at"]]).max() < 0.3 and (ticks[:, left["rate"]] == 1).all()


def test_a_job_that_ends_badly_is_written_too(tmp_path) -> None:
    with pytest.raises(RuntimeError), Record(tmp_path, "house") as record:
        record.note("first")
        raise RuntimeError("the wall fell over")
    job, ticks = read(record.folder)
    assert job["how"] == "RuntimeError: the wall fell over" and ticks.shape == (0, COLUMNS)
    assert Record(tmp_path, "house").folder != record.folder      # two in the same second get two folders


def test_a_loose_screw_shows(config: Config) -> None:
    """Seven swings a second, 5 mm each way, for a second: that is what it looked like. A single jump isn't that, nor is a hand
    that trails a little."""
    arm, t = config.arm("left"), np.arange(600) * DT
    ticks = np.zeros((600, COLUMNS))
    for name in ("left", "right"):
        where = columns(name)
        ticks[:, where["plan"]] = claw(config.arm(name), config.arm(name).base.x, 80, -190)
        ticks[:, where["at"]] = ticks[:, where["plan"]]
    at = columns("left")["at"]
    assert shaking(ticks, arm) < 0.1
    jump = ticks.copy()
    jump[300:, at] += [0, 0.03, 0, 0, 0]
    assert shaking(jump, arm) < 2.5
    loose = ticks.copy()
    loose[200:320, at] += np.outer(np.sin(2 * np.pi * 7 * t[:120]), [0.025, 0, 0, 0, 0])
    assert 4 < shaking(loose, arm) < 7
    assert shaking(loose, config.arm("right")) < 0.1 and shaking(loose[:100], arm) == 0


def test_what_rings_after_a_touch_says_nothing_about_screws(config: Config) -> None:
    """Somebody has pushed the arm, and it holds where it is then: its plan leaps there, and the arm swings for a second."""
    arm, t = config.arm("left"), np.arange(600) * DT
    where, ticks = columns("left"), np.zeros((600, COLUMNS))
    ticks[:, where["plan"]] = ticks[:, where["at"]] = claw(arm, arm.base.x, 80, -190)
    ticks[200:320, where["at"]] += np.outer(np.sin(2 * np.pi * 7 * t[:120]), [0.025, 0, 0, 0, 0])
    assert shaking(ticks, arm) > 4
    ticks[200:, where["plan"]] += [0.09, 0, 0, 0, 0]
    ticks[200:, where["at"]] += [0.09, 0, 0, 0, 0]
    assert shaking(ticks, arm) < 1


def test_an_honest_flight_does_not_shake(config: Config, arms, tmp_path) -> None:
    a = arms()
    a.body.record = Record(tmp_path, "flight")
    arm = config.arm("left")
    a.body.wait(a.fly("left", claw(arm, 60, 70, -190)), a.fly("left", claw(arm, -90, 90, -170)), a.fly("left", arm.home))
    assert shaking(read(a.body.record.close("done"))[1], arm) < 1.5
