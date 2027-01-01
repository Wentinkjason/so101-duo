"""guard: the lock, the flag, what is written down about the arms, and what speaks against starting."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from duo import guard
from duo.bus import Health
from duo.config import Config, load
from duo.errors import PortTaken
from duo.eyes.camera import Frame
from duo.motion import State
from duo.sim.eyes import SimCamera

from .conftest import ROOT, block, claw


# ------------------------------------------------------------------ the lock and the flag
def test_the_lock_goes_with_its_owner(tmp_path: Path) -> None:
    """Another process takes it, and is then killed without a word: the file is still there, and says nothing any more."""
    program = f"import sys, time; sys.path.insert(0, {str(ROOT / 'src')!r}); from duo.guard import PortLock; lock = PortLock({str(tmp_path)!r}); lock.take(); print('mine', flush=True); time.sleep(60)"
    other = subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline().strip() == "mine"
        lock = guard.PortLock(tmp_path)
        assert lock.owner() == other.pid
        with pytest.raises(PortTaken, match=f"process {other.pid}") as taken:
            lock.take()
        assert taken.value.pid == other.pid and lock.owner() == other.pid
    finally:
        other.kill()
        other.wait()
    assert lock.file.read_text(encoding="utf-8").startswith(str(other.pid)) and lock.owner() is None
    lock.take()
    lock.release()
    assert lock.owner() is None and guard.PortLock(tmp_path / "nowhere").owner() is None


def test_the_flag_is_a_file_anybody_can_put_there(tmp_path: Path) -> None:
    flag = guard.StopFlag(tmp_path / "runs")
    assert not flag.is_up()
    flag.up("a hand")
    assert flag.is_up() and guard.StopFlag(tmp_path / "runs").is_up()
    flag.down()
    flag.down()
    (tmp_path / "runs" / "stop").touch()
    assert flag.is_up()


def test_only_the_stop_that_was_known_is_lifted(tmp_path: Path) -> None:
    flag = guard.StopFlag(tmp_path)
    assert flag.down(0)
    flag.up("the first stop")
    first = flag.which()
    os.utime(flag.file, ns=(first, first + 1000))                                  # the next one
    assert not flag.down(first) and not flag.down(0) and flag.which() == first + 1000 and flag.why() == "the first stop"
    assert flag.down(first + 1000) and not flag.is_up() and not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform != "win32", reason="elsewhere an open file can be moved")
def test_a_flag_that_somebody_is_reading_comes_down_a_moment_later(tmp_path: Path) -> None:
    flag = guard.StopFlag(tmp_path)
    flag.up("a hand")
    reads = open(flag.file)      # noqa: SIM115
    threading.Timer(0.05, reads.close).start()
    assert flag.down(flag.which()) and not flag.is_up()


# ------------------------------------------------------------------ how the arms were left
def test_it_says_how_the_arms_were_left(config: Config, arms, tmp_path: Path) -> None:
    here = replace(config, runs=tmp_path)
    assert "Nobody has written down" in guard.left(here).words and not guard.left(here).folded
    a = arms(block(config, "log", -60, -190, up="edge"))
    guard.note_state(tmp_path, here, a.loop.state(), "")
    assert guard.left(here).folded and guard.left(here).words.startswith("Both arms are folded up.")
    down = claw(config.arm("left"), -60, 20, -198)
    a.body.wait(a.fly("left", claw(config.arm("left"), -60, 75, -198), down, jaws=40.0, share=0.5), a.body.jaws("left", 5, squeeze=1.0))
    guard.note_state(tmp_path, here, a.loop.state(), "duo stop")
    left = guard.left(here)
    assert not left.folded and left.holding == {"left": pytest.approx(15, abs=1)} and left.age < 5
    assert "The left arm stands out over the desk" in left.words and "15 mm wide is in the left jaws" in left.words
    assert "right" not in left.words
    a.body.wait(a.body.jaws("right", 5, squeeze=1.0))      # closed on nothing: that is nothing
    guard.note_state(tmp_path, here, a.loop.state(), "")
    assert set(guard.left(here).holding) == {"left"}
    (tmp_path / "state.json").write_text("{half a fi", encoding="utf-8")
    assert not guard.left(here).folded


# ------------------------------------------------------------------ before anything moves
NOISE = np.random.default_rng(1).integers(-7, 8, (3, 1080, 1920, 3), np.int8)
"""a camera is never quite still"""


class Desk:
    """A camera over a desk on which a hand may be going about. Its clock runs by itself: nobody has to wait."""

    def __init__(self, *, hand_until: float = 0.0, light: int = 120) -> None:
        self.hand_until, self.t, self.n = hand_until, 0.0, 0
        self.bare = [(noise + np.int16(light)).astype(np.uint8) for noise in NOISE]

    def frame(self, *, after: float | None = None) -> Frame:
        self.t, self.n = max(self.t + 0.03, after or 0.0), self.n + 1
        image = self.bare[self.n % len(NOISE)]
        if self.t < self.hand_until:
            image = image.copy()
            u = 900 + int(300 * self.t) % 500
            image[400:520, u:u + 90] //= 2
        return Frame(image, self.t)


def test_it_waits_until_the_hands_are_gone(config: Config) -> None:
    desk = Desk(hand_until=2.0)
    assert guard.hands_clear(desk, config=config) and 2.5 < desk.t < 3.1
    assert guard.hands_clear(Desk()) and not guard.hands_clear(Desk(hand_until=99), limit=3.0)


def test_a_slow_hand_is_a_hand(config: Config) -> None:
    """Its shadow creeps over the desk for two seconds, by 5 shades every tenth of a second: from one picture to the next too little to count."""
    class Slowly:
        t = 0.0

        def frame(self, *, after: float | None = None) -> Frame:
            self.t = max(self.t + 0.03, after or 0.0)
            image = np.full((1080, 1920, 3), 120, np.uint8)
            image[400:520, 900:1100] = 120 - round(min(100.0, 50 * self.t))
            return Frame(image, self.t)

    desk = Slowly()
    assert guard.hands_clear(desk, config=config) and desk.t > 2.3


def test_the_simulated_camera_goes_on_taking_pictures(config: Config, arms) -> None:
    """Nobody's hand ever moves in there, and time only passes when somebody flies. Waiting for still hands comes to an end all the
    same."""
    world = arms().world
    world.picture = lambda: np.full((1080, 1920, 3), 120, np.uint8)      # (drawing the desk takes a while and isn't the point)
    camera = SimCamera(world)
    began = camera.frame().t
    assert guard.hands_clear(camera, config=config) and 0.5 < camera.frame().t - began < 1.5
    times = [frame.t for frame in camera.frames(3, gap=0.05, after=5.0)]
    assert times[0] > 5.0 and min(np.diff(times)) >= 0.05


def test_an_arm_on_its_way_home_isnt_a_hand(config: Config, arms, monkeypatch: pytest.MonkeyPatch) -> None:
    """What moves inside the arms' own shape doesn't count; a hand beside them does."""
    import duo.eyes.camera as camera

    hidden = np.zeros((1080, 1920), bool)
    hidden[380:540, 850:1500] = True
    monkeypatch.setattr(camera, "arms_in_picture", lambda q, config: hidden)
    state = arms().loop.state()
    assert guard.hands_clear(Desk(hand_until=99), arms=state, config=config, limit=3.0)
    hidden[:] = False
    assert not guard.hands_clear(Desk(hand_until=99), arms=state, config=config, limit=3.0)


def test_light_enough_to_see_a_hand(config: Config) -> None:
    u0, v0, u1, v1 = config.camera.search
    picture = np.full((1080, 1920, 3), 200, np.uint8)
    assert guard.bright_enough(picture, config)
    picture[v0:v1, u0:u1] = 20                    # the lamp over the desk is off, the window beside it bright
    assert not guard.bright_enough(picture, config)


@pytest.fixture
def standing(config: Config) -> State:
    """Both arms folded up, limp, and well."""
    arms = config.arms
    return State(t=0.0, q={n: a.home for n, a in arms.items()}, jaws=dict.fromkeys(arms, 20.0), jaws_goal=dict.fromkeys(arms, 20.0),
                 flying=dict.fromkeys(arms, ""), awake=dict.fromkeys(arms, False),
                 health={i: Health(i, 0.0, 5.4, 35.0, "") for a in arms.values() for i in a.ids})


def test_nothing_speaks_against_it(config: Config, standing: State, monkeypatch: pytest.MonkeyPatch) -> None:
    import duo.eyes.camera as camera

    monkeypatch.setattr(camera, "arms_in_picture", lambda q, config: np.zeros((1080, 1920), bool))
    assert guard.preflight(config, standing, Desk()) == []
    out = replace(standing, q={**standing.q, "left": config.arm("left").home + [0, 0.5, 0, 0, 0]})
    assert guard.preflight(config, replace(out, awake={"left": True, "right": False}), Desk()) == []      # out, but held: the loop knows where
    assert "left arm is limp and not folded up (lift 29 degrees off)" in guard.preflight(config, out, Desk())[0]


def test_everything_that_speaks_against_it_is_said(config: Config, standing: State, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import duo.eyes.camera as camera

    monkeypatch.setattr(camera, "arms_in_picture", lambda q, config: np.zeros((1080, 1920), bool))
    assert "too dark" in guard.preflight(config, standing, Desk(light=20))[0]
    assert "moves over the desk" in guard.preflight(config, standing, Desk(hand_until=99))[0]
    health = {**standing.health, 3: Health(3, 0.0, 5.4, 35.0, "overload"), 8: Health(8, 0.0, 4.1, 66.0, ""),
              6: Health(6, 0.5, 5.4, 35.0, "overload")}      # (the left jaws only hold something)
    said = guard.preflight(config, replace(standing, health=health), Desk())
    assert said == ["Servo 3 (the left arm's elbow) reports: overload.", "Servo 8 (the right arm's lift) gets only 4.1 volts.",
                    "Servo 8 (the right arm's lift) is 66 degrees hot: let it cool down."]
    (tmp_path / "duo.toml").write_text((ROOT / "docs" / "duo.example.toml").read_text(encoding="utf-8"), encoding="utf-8")
    never = guard.preflight(load(tmp_path / "duo.toml"), standing, Desk())
    assert len(never) >= 6 and "Nobody has measured arms.left.stops yet" in never[0]
