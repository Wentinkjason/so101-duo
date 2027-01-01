"""The command line, and the server behind it, with pretend hands. No test in here ever opens a servo port, and none may call the real
guard.stop: that stops whatever arms are being flown on this computer."""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from duo import bus, calibrate, cli, driver, guard, jobs, server
from duo.calibrate import Measured
from duo.config import example, load
from duo.errors import DriverGone, NotClear, NotSafe, Stopped
from duo.guard import Left, StopFlag
from duo.shows import SHOWS
from duo.world import Desk

from .conftest import ROOT, read_config, wheel
from .desks import log, same_pile_later
from .pretend import Luck, PretendDuo

STEADY = Luck(mm=1.0, misses=0.0, drops=0.0, nudges=0.0)
TWO_LOGS = Desk((log("log 1", -90, -150, 20), log("log 2", -20, -170, 90)))
"""enough for one story of a tower"""


@pytest.fixture(autouse=True)
def nobody_is_stopped(monkeypatch):
    asked = []
    monkeypatch.setattr(guard, "stop", lambda config=None, *, why="duo stop", patience=0.3: asked.append(why) or Left(False, {}, 0.0, "Both arms hold still."))
    return asked


@pytest.fixture
def desk_folder(tmp_path):
    return read_config(tmp_path)


@pytest.fixture
def serving(desk_folder, monkeypatch):
    """serving(desk) -> the pretend Duos that a server opens for this folder, and what to ask it with."""
    threads, duos = [], []

    def start(desk: Desk, luck: Luck = STEADY):
        def opened(config):
            duos.append(PretendDuo(desk, config, luck=luck))
            return duos[-1]

        eyes = PretendDuo(desk, desk_folder, luck=luck).eyes                       # no test looks through a real camera
        monkeypatch.setattr(server.Keeper, "_onlooker", lambda keeper: jobs.Onlooker(keeper.config, eyes))
        thread = threading.Thread(target=server.serve, args=(str(desk_folder.file),), kwargs={"open_duo": opened}, daemon=True)
        thread.start()
        threads.append(thread)
        late = time.monotonic() + 20
        while not server.running(desk_folder):
            assert thread.is_alive() and time.monotonic() < late
            time.sleep(0.02)
        return duos, lambda **job: server.ask(job, config_path=str(desk_folder.file), start=False)

    yield start
    for thread in threads:
        if thread.is_alive():
            server.ask({"do": "end"}, config_path=str(desk_folder.file), start=False)
            thread.join(10)
            assert not thread.is_alive()


# ------------------------------------------------------------------ what can be typed
def test_every_command_is_there():
    top = cli.parser()
    for words in (["look"], *([name] for name in SHOWS if name != "draw"), ["draw", "cat.svg"], ["pass"], ["pass", "log 3"], ["home"], ["home", "--blind"], ["stop"], ["serve"], ["serve", "--end"],
                  ["calibrate"], ["calibrate", "hand", "--arm", "right"], ["config"], ["ports"], ["runs"], ["runs", "3"], ["tower", "slab", "cube", "--dry", "--stacks"],
                  ["tidy", "log", "--sim"], ["house", "--sim", "runs/look.json"], ["jenga", "--turns", "0"]):
        assert top.parse_args(words).do == words[0]
    assert cli.CALIBRATIONS == calibrate.ORDER
    for wrong in ([], ["fly"], ["calibrate", "--arm", "middle"], ["calibrate", "mood"], ["jenga", "--turns", "many"]):
        with pytest.raises(SystemExit) as end:
            top.parse_args(wrong)
        assert end.value.code == 2


def test_what_is_typed_becomes_a_job(monkeypatch, desk_folder):
    asked = []
    monkeypatch.setattr(cli, "ask", lambda job, **how: asked.append(job) or 0)
    file = str(desk_folder.file)
    for words in (["tower", "slab", "cube"], ["jenga", "--turns", "3"], ["jenga", "--turns", "0"], ["home"], ["pass", "log 3"], ["calibrate", "touch", "--arm", "left"], ["serve", "--end"]):
        assert cli.main([*words, "--config", file]) == 0
    assert asked == [{"do": "tower", "what": ["slab", "cube"]}, {"do": "jenga", "turns": 3}, {"do": "jenga", "turns": 0}, {"do": "home"}, {"do": "pass", "what": ["log 3"]},
                     {"do": "calibrate", "what": ["touch"], "arm": "left"}, {"do": "end"}]


def test_a_stop_loads_nothing_before_the_flag_is_up(desk_folder):
    """Importing the package takes a second. The flag must be there long before that."""
    desk_folder.runs.mkdir(exist_ok=True)
    code = (f"import sys; sys.path.insert(0, {str(ROOT / 'src')!r})\nfrom duo import cli\ncli._flag_up({str(desk_folder.file)!r})\n"
            "assert not {'numpy', 'numba', 'cv2', 'scipy'} & set(sys.modules), 'something heavy was loaded first'")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert StopFlag(desk_folder.runs).is_up()


@pytest.mark.parametrize(("was", "slip"), [("", "this is = not [ toml\n"), ("", "runs = 5\n"), ("lamps = [[", "lamps = [0.3, 1.6]  # [["), ("[[desk.fixed]]", "[desk.fixed]")])
def test_a_stop_works_whatever_else_is_broken(desk_folder, capsys, nobody_is_stopped, was, slip):
    text = desk_folder.file.read_text(encoding="utf-8")
    assert was in text
    desk_folder.file.write_text(text.replace(was, slip, 1), encoding="utf-8")
    assert cli.main(["stop", "--config", str(desk_folder.file)]) == 0
    assert nobody_is_stopped == ["duo stop"] and "hold still" in capsys.readouterr().out


def test_a_stop_works_when_the_file_cannot_be_opened(desk_folder, monkeypatch, nobody_is_stopped):
    def locked(*_, **__):
        raise PermissionError(13, "another program has it open for itself alone")

    monkeypatch.setattr("pathlib.Path.read_text", locked)
    assert cli.main(["stop", "--config", str(desk_folder.file)]) == 0 and nobody_is_stopped == ["duo stop"]


def test_a_saved_desk_has_todays_fences(desk_folder, tmp_path):
    """Somebody has moved his lamp since, and has said so in duo.toml."""
    lamp = desk_folder.desk.fixed[0]
    saved = Desk((), (replace(lamp, x=100.0), *wheel()), kinds=tuple(desk_folder.kinds.values()))
    saved.save(tmp_path / "look.json")
    found = cli._saved(str(tmp_path / "look.json"), desk_folder)
    assert [s for s in found.fixed if s.name == lamp.name] == [lamp] and len(found.fixed) == 1 + len(wheel())


def test_numbers_and_runs(desk_folder, capsys):
    file = str(desk_folder.file)
    assert cli.main(["config", "--config", file]) == 0
    said = capsys.readouterr().out
    assert "arms.left.base" in said and "duo.measured.toml" in said and "to be measured: " in said
    assert "arms.right.jaws: measured up to 30 mm" in said and "50 (a slab), 60 (a tall), 75 (a log) mm" in said
    assert cli.main(["runs", "--config", file]) == 0 and "Nothing has been done yet" in capsys.readouterr().out
    assert cli.main(["config", "--config", file + ".not.there"]) == 2, "no such file: it didn't start"


# ------------------------------------------------------------------ the server
def test_one_duo_for_all_jobs(serving, desk_folder, capsys):
    duos, ask = serving(TWO_LOGS)
    assert ask(do="look") == 0
    assert "log" in (said := capsys.readouterr().out) and "look.jpg" in said and not duos, "a look needs no arms, so none were opened"
    assert ask(do="tower") == 0
    said = capsys.readouterr().out
    assert "1. " in said and "It stands." in said and "s in all" in said
    assert ask(do="home") == 0 and "folded up" in capsys.readouterr().out
    assert len(duos) == 1 and duos[0].left.folded
    assert cli.main(["runs", "--config", str(desk_folder.file)]) == 0
    assert (said := capsys.readouterr().out).count("\n") == 2 and "tower" in said and "done" in said


def test_a_look_goes_through_the_server_when_there_is_one(serving, desk_folder, capsys):
    """It may have the camera, and no two programs can have the same one."""
    serving(same_pile_later())
    assert cli.main(["look", "--config", str(desk_folder.file)]) == 0
    said = capsys.readouterr().out
    assert "Not seen at all: a log that stands on its end" in said
    assert "{'do': 'look'}" in said and (desk_folder.runs / "look.json").exists() and len(Desk.load(desk_folder.runs / "look.json").things) == 8


def test_how_it_ends(serving, desk_folder, capsys):
    duos, ask = serving(TWO_LOGS)
    assert ask(do="house") == 1 and "nobody can fill" in capsys.readouterr().out
    assert ask(do="wheel") == 2 and "isn't built yet" in capsys.readouterr().out

    def stopped(*_, **__):
        raise Stopped("somebody put the stop flag up")

    duos[0].left.pick = stopped
    duos[0].right.pick = stopped
    assert ask(do="tower") == 3 and "Stopped: somebody" in capsys.readouterr().out
    del duos[0].left.pick, duos[0].right.pick
    duos[0].eyes.look = lambda *_, **__: 1 / 0
    assert ask(do="tower") == 1 and "ZeroDivisionError" in capsys.readouterr().out, "a bug in one job, and the server lives on"
    del duos[0].eyes.look
    assert ask(do="tower") == 0


def test_after_a_stop_only_home_may_move(serving, desk_folder, capsys):
    _, ask = serving(TWO_LOGS)
    StopFlag(desk_folder.runs).up("duo stop")
    assert ask(do="tower") == 2 and "`duo home`" in capsys.readouterr().out
    assert ask(do="home") == 0 and not StopFlag(desk_folder.runs).is_up()
    assert ask(do="tower") == 0


def test_a_stop_outlives_the_server_and_only_home_lifts_it(serving, desk_folder, capsys):
    """One that is typed while the server is still starting, too."""
    StopFlag(desk_folder.runs).up("duo stop")
    duos, ask = serving(TWO_LOGS)
    assert StopFlag(desk_folder.runs).is_up() and ask(do="tower") == 2 and not duos
    assert ask(do="home") == 0 and ask(do="tower") == 0


def test_what_was_asked_for_before_a_stop_is_not_done_after_it(serving, desk_folder, capsys):
    """Not even `duo home`: it waits in the queue, somebody reaches in and says stop, and then its turn comes."""
    duos, ask = serving(TWO_LOGS)
    flag = StopFlag(desk_folder.runs)
    flag.up("the first stop")
    keeper, said = server.Keeper(desk_folder, lambda config: PretendDuo(TWO_LOGS, config, luck=STEADY)), []
    typed = {"do": "home", "stop": flag.which()}
    time.sleep(0.02)
    flag.up("somebody reaches in")
    assert keeper.do(typed, said.append) == 3 and flag.why() == "somebody reaches in" and keeper.duo is None
    assert said == ["Stopped (somebody reaches in) after this had been asked for, so it isn't done."]
    assert keeper.do({"do": "tower", "stop": 0}, said.append) == 3
    assert keeper.do({"do": "home", "stop": flag.which()}, said.append) == 0 and not flag.is_up()


@pytest.mark.parametrize("before", ("", "the first stop"))
def test_a_stop_while_the_arms_are_being_opened_is_not_lifted(desk_folder, before):
    """That takes seconds, and the `duo home` that the arms are opened for was typed before it."""
    flag, said, duos = StopFlag(desk_folder.runs), [], []
    if before:
        flag.up(before)
        time.sleep(0.02)

    def opened(config):
        flag.up("somebody reaches in")
        duos.append(PretendDuo(TWO_LOGS, config, luck=STEADY))
        duos[-1].home = lambda **_: pytest.fail("the arms fly home past the stop")
        return duos[-1]

    keeper, typed = server.Keeper(desk_folder, opened), {"do": "home", "stop": flag.which()}
    assert keeper.do(typed, said.append) == 3 and flag.why() == "somebody reaches in"
    assert said == ["Stopped (somebody reaches in) after this had been asked for, so it isn't done."]
    duos[0].home = lambda **_: None
    assert keeper.do({"do": "home", "stop": flag.which()}, said.append) == 0 and not flag.is_up()


def test_the_stop_that_counts_is_the_one_when_it_was_typed(monkeypatch, desk_folder):
    """A server may take a minute to start. Who says stop meanwhile has said it after `duo home`."""
    sent = []

    class Talk(SimpleNamespace):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    def slow(config):
        StopFlag(config.runs).up("duo stop")
        return Talk(send=sent.append, poll=lambda _: True, recv=lambda: ("end", 3))

    monkeypatch.setattr(server, "_started", slow)
    assert server.ask({"do": "home"}, config_path=str(desk_folder.file)) == 3 and sent == [{"do": "home", "stop": 0}]


def test_a_home_that_is_refused_lifts_nothing(desk_folder):
    duo, said = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), []
    keeper, flag = server.Keeper(desk_folder, lambda config: duo), StopFlag(desk_folder.runs)
    flag.up("somebody reaches in")

    def there(**_):
        raise NotClear("Something moves over the desk. The arms hold still.")

    duo.home = there
    assert keeper.do({"do": "home"}, said.append) == 2 and flag.why() == "somebody reaches in" and "--blind" in said[0]


def test_a_new_server_does_not_begin_with_an_arm_out(desk_folder):
    """The one before it has crashed, or somebody pressed Ctrl-C in its window: what the arm holds would fall, and nobody knows of it."""
    duo, said = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), []
    state = duo.body.state()
    vars(state).update(awake={"left": True, "right": False}, q={**state.q, "left": state.q["left"] + [0, 1.0, 0, 0, 0]})
    duo.body.state = lambda: state
    keeper = server.Keeper(desk_folder, lambda config: duo)
    assert keeper.do({"do": "tower"}, said.append) == 2 and "left arm had been left out" in said[0] and "`duo home`" in said[0]
    assert keeper.do({"do": "tower"}, said.append) == 2 and keeper.do({"do": "home"}, said.append) == 0
    assert keeper.do({"do": "tower"}, said.append) == 0


def test_a_job_whose_window_was_closed_is_not_begun(serving, desk_folder, capsys):
    duos, ask = serving(same_pile_later())
    first = threading.Thread(target=ask, kwargs={"do": "tidy"})
    first.start()
    while not duos or not duos[0].was_ready:
        time.sleep(0.01)
    with server._call(desk_folder) as window:
        window.send({"do": "tower", "stop": 0})
        assert "busy with 'tidy'" in window.recv()[1]
    first.join()
    assert ask(do="home") == 0 and "isn't done" in capsys.readouterr().out
    assert sum("tower" in f.parent.name for f in desk_folder.runs.glob("*/job.json")) == 0


def test_a_server_is_found_when_its_runs_folder_is_gone(serving, desk_folder, capsys):
    _, ask = serving(TWO_LOGS)
    assert ask(do="tower") == 0
    shutil.rmtree(desk_folder.runs)
    assert server.running(desk_folder) and ask(do="home") == 0


def test_a_full_disk_ends_no_server(serving, desk_folder, monkeypatch):
    """Nobody reads what it prints, and an arm may be out."""
    def full(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(server, "print", lambda *what, flush=False, file=None: full() if threading.current_thread() is not threading.main_thread() else None, raising=False)
    _, ask = serving(TWO_LOGS)
    assert ask(do="tower") == 0 and ask(do="home") == 0


def test_the_camera_is_given_back_after_a_look(desk_folder, monkeypatch):
    duo, closed = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), []
    duo.eyes.camera = SimpleNamespace(close=lambda: closed.append("closed"))
    monkeypatch.setattr(server.Keeper, "_onlooker", lambda keeper: jobs.Onlooker(keeper.config, duo.eyes))
    keeper = server.Keeper(desk_folder)
    assert keeper.do({"do": "look"}, lambda line: None) == 0 and closed == ["closed"]


# ------------------------------------------------------------------ how a job that ends badly is written down
def test_a_record_is_written_however_it_ends(desk_folder, capsys):
    """The driver is gone, and asking it to stop recording fails as well; somebody ends the server; nothing was flown, or something was."""
    class Body(SimpleNamespace):
        gone = False

        def look_first(self):
            looks.append("first")

        @property
        def record(self):
            return None

        @record.setter
        def record(self, it):
            if self.gone:
                raise DriverGone("the servo board is gone")

    def job(wrong: BaseException, flown: int):
        duo = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY)
        duo.body = Body(starts=0)

        def home(**_):
            duo.body.starts, duo.body.gone = flown, isinstance(wrong, DriverGone)
            raise wrong

        duo.home = home
        said.clear()
        return server.run(duo, {"do": "home"}, said.append, runs=desk_folder.runs)

    said, looks = [], []
    assert job(DriverGone("the servo board is gone"), 3) == 1 and said == ["the servo board is gone"]
    assert job(NotSafe("it is dark"), 0) == 2 and job(NotSafe("it is dark"), 1) == 1, "2 says that nothing has moved"
    assert looks == ["first"] * 3, "a job that waited its turn begins with a look, too"
    with pytest.raises(KeyboardInterrupt):
        job(KeyboardInterrupt(), 1)
    (desk_folder.runs / "19991231-235959-tower").mkdir()
    (desk_folder.runs / "19991231-235959-tower" / "job.json").write_text("", encoding="utf-8")       # the disk was full
    assert cli.main(["runs", "--config", str(desk_folder.file)]) == 0
    said = capsys.readouterr().out
    assert said.count("the servo board is gone") == 1 and said.count("it is dark") == 2 and "the server was ended" in said
    assert "19991231-235959-tower" in said and "can't be read" in said


def test_a_loose_screw_is_said_after_the_job(desk_folder, monkeypatch):
    monkeypatch.setattr("duo.motion.shaking", lambda ticks, arm: 5.0 if arm.name == "right" else 0.3)
    said = []
    assert server.run(PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), {"do": "tower"}, said.append, runs=desk_folder.runs) == 0
    assert "right hand swung to and fro by 5 mm" in said[-1] and not any("left hand swung" in line for line in said)


def test_a_record_that_cannot_be_written_does_not_undo_the_job(desk_folder, monkeypatch):
    def full(*_):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("duo.record.Record.close", full)
    duo, said = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), []
    assert server.run(duo, {"do": "tower"}, said.append, runs=desk_folder.runs) == 0 and "No space left" in said[-1]


def test_a_driver_that_is_gone_is_started_again(serving, capsys):
    duos, ask = serving(TWO_LOGS)
    assert ask(do="home") == 0

    def gone():
        raise DriverGone("the process that flies the arms has ended")

    duos[0].body.state = gone
    assert ask(do="tower") == 1 and "has ended" in capsys.readouterr().out and duos[0].closed
    assert ask(do="tower") == 0 and len(duos) == 2


def test_a_changed_number_counts_from_the_next_job_on(serving, desk_folder):
    duos, ask = serving(TWO_LOGS)
    assert ask(do="home") == 0
    measured = desk_folder.file.with_name("duo.measured.toml")
    time.sleep(0.02)
    measured.write_text(measured.read_text(encoding="utf-8") + "\n# one more line\n", encoding="utf-8")
    assert ask(do="home") == 0 and len(duos) == 2 and duos[0].closed


def test_who_comes_second_waits(serving, desk_folder, capsys):
    duos, ask = serving(same_pile_later())
    first = threading.Thread(target=ask, kwargs={"do": "tidy"})
    first.start()
    while not duos or not duos[0].was_ready:
        time.sleep(0.01)
    assert ask(do="home") == 0
    first.join()
    said = capsys.readouterr().out
    assert "busy with 'tidy'" in said and said.index("Both arms are folded up") > said.index("s in all")


def test_ctrl_c_is_a_stop(monkeypatch, desk_folder, capsys, nobody_is_stopped):
    class Talk(SimpleNamespace):
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    news = iter([KeyboardInterrupt, ("say", "Stopped: Ctrl-C"), ("end", 3)])

    def poll(_):
        one = next(news)
        if one is KeyboardInterrupt:
            raise KeyboardInterrupt
        talk.recv = lambda: one
        return True

    talk = Talk(send=lambda job: None, poll=poll)
    monkeypatch.setattr(server, "_call", lambda config: talk)
    assert server.ask({"do": "tower"}, config_path=str(desk_folder.file)) == 3
    assert nobody_is_stopped == ["Ctrl-C"] and "hold still" in capsys.readouterr().out


def test_nobody_there_and_none_wanted(desk_folder, capsys):
    assert server.ask({"do": "home"}, config_path=str(desk_folder.file), start=False) == 2
    assert "There is no server" in capsys.readouterr().err


# ------------------------------------------------------------------ and with the real hands in the simulator
def test_a_log_changes_hands_in_the_simulator(desk_folder, capsys):
    assert cli.main(["pass", "--sim", "--config", str(desk_folder.file)]) == 0
    said = capsys.readouterr().out
    assert "the other one sets it down" in said and "from where it was to go" in said and (desk_folder.runs / "sim.png").exists()


def test_a_desk_that_was_looked_at_can_be_rehearsed(desk_folder, capsys):
    desk_folder.runs.mkdir(exist_ok=True)
    replace(TWO_LOGS, kinds=tuple(desk_folder.kinds.values())).save(desk_folder.runs / "look.json")
    assert cli.main(["tower", "--sim", str(desk_folder.runs / "look.json"), "--config", str(desk_folder.file)]) == 0
    assert "It stands." in capsys.readouterr().out


def test_an_onlooker_has_no_arms(desk_folder):
    duo, said = PretendDuo(TWO_LOGS, desk_folder, luck=STEADY), []
    assert server.run(jobs.Onlooker(desk_folder, duo.eyes), {"do": "tidy", "dry": True}, said.append) == 0
    assert duo.clock == 0 and any("s of arm time" in s for s in said)


# ------------------------------------------------------------------ --sim keeps its hands off everything real
@pytest.fixture
def nothing_real(monkeypatch):
    """Whoever opens the servo board or the camera from now on fails."""
    def opened(*_, **__):
        raise AssertionError("something real was opened")

    monkeypatch.setattr(bus, "_open", opened)
    monkeypatch.setattr(driver, "open_servos", opened)
    monkeypatch.setattr("duo.eyes.camera._open", opened)


def test_what_a_simulated_calibration_finds_stays_in_the_simulator(desk_folder, capsys, monkeypatch, nothing_real):
    """Not one file of the real desk changes: not its numbers, not its records, which `calibrate lag` reads, and not the last look."""
    desk_folder.runs.mkdir(exist_ok=True)
    (desk_folder.runs / "look.json").write_text("the real one", encoding="utf-8")
    before = {f: f.read_bytes() for f in desk_folder.file.parent.rglob("*") if f.is_file()}
    monkeypatch.setattr("duo.calibrate.touch.touches_all_over", lambda duo, arm, n, bumps: [])
    monkeypatch.setattr("duo.calibrate.touch._judged", lambda *_: Measured("touch", {"base": {"y": 99.0}}, 0.1, "mm", True, "fine"))
    assert cli.main(["calibrate", "touch", "--sim", "--config", str(desk_folder.file)]) == 0
    assert "Your own arms keep their numbers" in capsys.readouterr().out
    assert cli.main(["look", "--sim", "--config", str(desk_folder.file)]) == 0
    assert {f: f.read_bytes() for f in before} == before
    new = {f.relative_to(desk_folder.runs).parts[0] for f in desk_folder.file.parent.rglob("*") if f.is_file() and f not in before}
    assert new == {"sim", "sim.png"} and "y = 99" in (desk_folder.runs / "sim" / "duo.measured.toml").read_text(encoding="utf-8")


def test_limits_is_nothing_for_the_simulator(desk_folder, capsys, nothing_real):
    assert cli.main(["calibrate", "limits", "--sim", "--config", str(desk_folder.file)]) == 2
    assert "Nothing was opened" in capsys.readouterr().err


def test_the_word_after_sim(desk_folder, capsys, tmp_path):
    """A kind of block is what the tower is made of, and no desk. And what is no desk is said so in one sentence."""
    for words, apart in ((["tower", "--sim", "log"], ["tower", "log", "--sim"]), (["pass", "--sim", "log 3", "--config", "x"], ["pass", "log 3", "--config", "x", "--sim"]),
                         (["tower", "--sim", "runs/look.json"],) * 2, (["tower", "--sim", "--dry"],) * 2, (["tower", "log", "--sim"],) * 2):
        assert cli._kinds_apart(words) == apart
        cli.parser().parse_args(apart)
    (tmp_path / "broken.json").write_text("{ nothing", encoding="utf-8")
    for desk in ("gone.json", "broken.json"):
        assert cli.main(["tower", "--sim", str(tmp_path / desk), "--config", str(desk_folder.file)]) == 2
        assert f"{desk} is no desk that `duo look` has saved" in capsys.readouterr().err


# ------------------------------------------------------------------ the first things somebody new types
def test_what_isnt_built_starts_nothing(capsys):
    assert cli.main(["dance"]) == 2 and "isn't built yet" in capsys.readouterr().err
    assert "both arms to a beat" not in cli.parser().format_help()


def test_from_nothing(tmp_path, monkeypatch, capsys, nothing_real):
    """No duo.toml: the simulator takes the example's desk, everything else says how to come by one. Then every answer leads to the next step."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bus, "find_boards", lambda: [("COM99", "5A7A999999")])
    assert cli.main(["home"]) == 2 and "`duo new` writes one" in capsys.readouterr().err
    assert cli.main(["look", "--sim"]) == 0 and "the example's desk" in capsys.readouterr().out and (tmp_path / "runs" / "sim" / "look.json").exists()
    assert cli.main(["new"]) == 0 and "Then type `duo calibrate`" in capsys.readouterr().out
    fresh = load()
    assert fresh.file == (tmp_path / "duo.toml").resolve() and fresh.board["serial"] == "5A7A999999"
    assert cli.main(["new"]) == 2 and "already" in capsys.readouterr().err
    assert cli.main(["home"]) == 2 and "fold both arms up by hand" in capsys.readouterr().err, "nobody knows where they stand"
    assert cli.main(["calibrate"]) == 0
    assert (said := capsys.readouterr().out).startswith("limits, left arm: never measured") and "Next: `duo calibrate limits --arm left`" in said
    picture = SimpleNamespace(image=np.full((1080, 1920, 3), 90, np.uint8))
    monkeypatch.setattr("duo.eyes.camera.Camera", lambda config: SimpleNamespace(frame=lambda: picture, close=lambda: None))
    assert cli.main(["look"]) == 0 and "camera.search" in capsys.readouterr().out and (tmp_path / "runs" / "look.jpg").exists()


def test_limits_is_done_in_this_window(desk_folder, capsys, monkeypatch):
    """Whoever moves the arm reads here what to do. The server may have the arms, so it is ended first, and it may take a moment to let go."""
    lock, asked = guard.PortLock(desk_folder.runs), []
    lock.take()

    def by_hand(config, arm):
        assert lock.owner() is None
        print(f"Move every joint of the {arm} arm")
        return [Measured("limits", {}, 2.6, "degrees", True, "fine")]

    monkeypatch.setattr(calibrate, "by_hand", by_hand)
    monkeypatch.setattr(server, "running", lambda config: True)
    monkeypatch.setattr(server, "ask", lambda job, **how: asked.append(job) or threading.Timer(0.3, lock.release).start())
    assert cli.main(["calibrate", "limits", "--arm", "left", "--config", str(desk_folder.file)]) == 0
    assert asked == [{"do": "end"}] and "Move every joint of the left arm" in capsys.readouterr().out


def test_the_example_is_in_the_package_or_in_docs():
    assert example().read_text(encoding="utf-8") == (ROOT / "docs" / "duo.example.toml").read_text(encoding="utf-8")
    assert '"docs/duo.example.toml" = "duo/duo.example.toml"' in (ROOT / "pyproject.toml").read_text(encoding="utf-8")
