"""config.load and save_measured: two files in, one Config out, and complaints that name the number."""
from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest

from duo import kinematics
from duo.config import Config, load, save_measured
from duo.errors import ConfigError

ROOT = Path(__file__).parents[2]
EXAMPLE = (ROOT / "docs" / "duo.example.toml").read_text(encoding="utf-8")


def write(folder: Path, typed: str, measured: str | None = None) -> Path:
    (folder / "duo.toml").write_text(typed, encoding="utf-8")
    if measured is not None:
        (folder / "duo.measured.toml").write_text(measured, encoding="utf-8")
    return folder / "duo.toml"


def test_the_example_loads_before_anything_was_measured(tmp_path: Path) -> None:
    config = load(write(tmp_path, EXAMPLE))
    for arm in config.arms.values():
        assert kinematics.inside(arm.home, arm.low, arm.high).all()
        assert np.allclose(arm.zero, 2048) and (arm.speed > 1).all()
        assert arm.jaws.to_mm(arm.jaws.to_counts(30)) == pytest.approx(30)
    assert "not measured" in config.origin["arms.left.gains.p_move"]
    assert config.origin["desk.reach"] == "duo.toml"


def test_the_measured_number_counts_and_says_where_it_is_from(config: Config) -> None:
    left, right = config.arm("left"), config.arm("right")
    assert left.zero[1] == 1999.2 and right.zero[4] == -39
    assert config.origin["arms.left.zero"] == "duo.measured.toml, 2026-12-26"
    assert config.origin["arms.right.base.x"] == "duo.toml"
    assert config.camera.map["height"] == 1206.9 and "source" not in config.camera.map
    assert np.degrees(config.kinds["round"].tag_turn) == pytest.approx(27.28)
    # the ranges of one real desk: 35 counts off the stops, the pan as it was typed
    assert np.degrees(left.low).round().tolist() == [-87, -93, -101, -101, 18]
    assert np.degrees(right.high).round(1).tolist() == [83, 100.2, 85.5, 97.7, 350.9]


def test_each_arm_folds_inside_its_own_range(config: Config) -> None:
    right = config.arm("right")
    assert np.allclose(config.arm("left").home, kinematics.HOME)
    assert right.home[2] < kinematics.HOME[2] and kinematics.inside(right.home, right.low, right.high).all()


def test_stops_alone_give_a_zero_to_start_from(tmp_path: Path, config: Config) -> None:
    stops = "stops = [[675, 3382], [901, 3211], [867, 3092], [833, 3125], [1091, 4895], [1450, 3074]]"
    found = load(write(tmp_path, EXAMPLE, f"[arms.left]\n{stops}\n")).arm("left")
    off = (found.zero - config.arm("left").zero)[:4]
    assert np.abs(off).max() < 80                 # within 7 degrees of what was measured later: enough to begin calibrating


def test_jaws(config: Config) -> None:
    jaws = config.arm("left").jaws
    assert jaws.to_mm(1699) == 15 and jaws.to_counts(15) == 1699
    assert jaws.to_mm(1500) == 0                  # a width is never less than nothing
    assert jaws.to_counts(40, squeeze=0.5) == 1937 - 225
    assert jaws.to_counts(15, squeeze=1.0) == jaws.low == 1450 and jaws.to_counts(500) == jaws.high
    assert 0 < jaws.empty < 15
    for mm, squeeze in ((np.nan, 0), (np.inf, 0), (20, np.nan)):
        with pytest.raises(ValueError, match="no goal for a servo"):
            jaws.to_counts(mm, squeeze)


def test_past_what_was_measured_the_jaws_open_as_an_so101s_do(config: Config) -> None:
    """The right table ends at 30 mm. By the slope of its last piece the jaws opened 10 degrees too little for 95; the left arm's, measured up to
    51 mm, says how it has to be: the same servo, closed 15 to 34 counts elsewhere."""
    left, right = (config.arm(name).jaws for name in ("left", "right"))
    assert (left.measured, right.measured) == (51, 30)
    for mm in (40, 51, 75, 95):
        assert 15 <= right.to_counts(mm) - left.to_counts(mm) <= 34
        assert right.to_mm(right.to_counts(mm)) == pytest.approx(mm)


@pytest.mark.parametrize(("find", "put", "says"), [
    ('serial = "0000000000"', "", "board.serial"),
    ("squeeze = 0.38", "squeeze = 38", "kinds.slab.squeeze is 38; more than 1 is impossible"),
    ("full_squeeze = 450", "full_squeeze = nan", "jaws.full_squeeze"),
    ("pan = [-87, 83]", "pan = [-87, nan]", "arms.left.pan"),
    ("ids = [7, 8, 9, 10, 11, 12]", "ids = [6, 8, 9, 10, 11, 12]", "arms.right.ids"),
    ("ids = [7, 8, 9, 10, 11, 12]", "ids = [7, 8, 9]", "arms.right.ids"),
    ("size = [75, 25, 15]", "size = [25, 75, 15]", "kinds.log.size"),
    ("size = [75, 25, 15]", 'size = "big"', "kinds.log.size"),
    ("search = [690, 180, 1720, 910]", "", "camera.search"),
    ("dark = 40", 'dark = "very"', "camera.dark"),
    ("reach = [110, 268]", "reach = [268, 110]", "desk.reach"),
    ("high = 400", "", "desk.fixed[0].high"),
    ("pan = [-87, 83]", "pan = [83, -87]", "arms.left.stops"),
    ("lamps = [[-0.36, 1.6], [2.3, 0.6]]", "lamps = [-0.36, 1.6]", "camera.lamps"),
    ("[[desk.fixed]]", "[desk.fixed]", "desk.fixed has to be written as [[desk.fixed]]"),
    ("[board]", "[board", "duo.toml"),
])
def test_a_complaint_names_the_number(tmp_path: Path, find: str, put: str, says: str) -> None:
    with pytest.raises(ConfigError, match=says.replace("[", r"\[").replace("]", r"\]")):
        load(write(tmp_path, EXAMPLE.replace(find, put, 1)))


@pytest.mark.parametrize("slip", [5, "x", [1.0], [[1, 2, 3]], True])
@pytest.mark.parametrize("name", ["arms", "kinds", "board", "camera", "desk", "desk.wheel", "desk.fixed", "places", "camera.lamps"])
def test_whatever_is_typed_there_it_is_a_complaint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, slip: object) -> None:
    """And never a traceback, which says nothing to a person who has only forgotten a bracket."""
    typed = tomllib.loads(EXAMPLE)
    table, _, key = name.rpartition(".")
    (typed[table] if table else typed)[key] = slip
    monkeypatch.setattr("duo.config._toml", lambda file: typed if file.name == "duo.toml" else {})
    with pytest.raises(ConfigError, match=name):
        load(write(tmp_path, EXAMPLE))


def test_a_file_that_somebody_has_locked_is_a_complaint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*_, **__):
        raise PermissionError("somebody has it")

    file = write(tmp_path, EXAMPLE)
    monkeypatch.setattr("pathlib.Path.read_text", locked)
    with pytest.raises(ConfigError, match="duo.toml can't be read: somebody has it"):
        load(file)


def test_a_bad_fit_is_not_flown_by(tmp_path: Path) -> None:
    """Weights that would set the goal of a standing joint 20 degrees beside it: the arm would jump when it wakes up."""
    lag = [[0, 0.03, 0, 0, 0, 0, 0, 0]] * 5
    write(tmp_path, EXAMPLE, f"[arms.left]\nlag = {lag}\n")
    assert load(tmp_path / "duo.toml").arm("left").lag[1, 1] == 0.03
    lag[1] = [0.05, 0.03, 0, -0.3, 0, 0, 0, 0]
    with pytest.raises(ConfigError, match="arms.left.lag would set a goal more than 6 degrees beside a joint that stands still"):
        load(write(tmp_path, EXAMPLE, f"[arms.left]\nlag = {lag}\n"))


def test_every_folder_of_a_project_finds_the_same_desk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, EXAMPLE)
    (tmp_path / "shows" / "new").mkdir(parents=True)
    for folder in (tmp_path, tmp_path / "shows" / "new"):
        monkeypatch.chdir(folder)
        assert load().runs == tmp_path.resolve() / "runs"


def test_no_file_and_no_such_arm(tmp_path: Path, config: Config) -> None:
    with pytest.raises(ConfigError, match="nowhere.toml.*`duo new`"):
        load(tmp_path / "nowhere.toml")
    with pytest.raises(ConfigError, match='"left" or "right"'):
        config.arm("blue")


def test_saving_dates_the_number_and_keeps_the_old_one(tmp_path: Path, desk_folder: Path) -> None:
    for name in ("duo.toml", "duo.measured.toml"):
        shutil.copy(desk_folder / name, tmp_path)
    before = load(tmp_path / "duo.toml")
    zero = np.array([1994.1, 2000, 2048, 2021.25, 922])
    file = save_measured(before, "arms.left", {"zero": zero, "lag": before.arm("left").lag, "base": {"turn": 0.5}},
                         left_over=0.83, note='"five looks" at 6 spots')
    save_measured(before, "kinds.log", {"squeeze": 0.9}, left_over=0, note="a section that wasn't there")
    after = load(tmp_path / "duo.toml")
    assert np.allclose(after.arm("left").zero, zero) and np.allclose(after.arm("left").lag, before.arm("left").lag)
    assert np.degrees(after.arm("left").base.turn) == pytest.approx(0.5) and after.arm("left").base.y == 2.4
    assert after.kinds["log"].squeeze == 0.9
    assert 'left over 0.83: "five looks" at 6 spots' in after.origin["arms.left.zero"]
    assert np.allclose(after.arm("right").zero, before.arm("right").zero)
    text = file.read_text(encoding="utf-8")
    assert "# was: zero = [1995, 1999.2, 2048, 2021, 922]" in text and "# was: lag = [" in text
    assert after.origin["arms.left.stops"] == "duo.measured.toml, 2026-12-26"
    assert tomllib.loads(text)["arms"]["left"]["stops"][0] == [675, 3382]
