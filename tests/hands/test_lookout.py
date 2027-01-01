"""Nothing starts from standing still while a hand is over the desk, or while nobody could see one. Whoever asks for it."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest

from duo import guard, jobs
from duo.errors import NotClear, NotSafe, NotSeen, Stopped
from duo.eyes.camera import Frame
from duo.hand import ROUGHLY
from duo.motion import Ride
from duo.pacing import pace
from duo.world import Place, Thing

SIZE = (1080, 1920)
LOG = Thing("log", "log 1", -60, -210, 0.3)


@dataclass
class Camera:
    """Looks at a bare desk, on which a hand goes about for as long as `hand` says. Its clock runs by itself: nobody has to wait."""

    hand: bool = False
    light: int = 120
    broken: bool = False
    asked: int = 0
    t: float = 0.0

    def frame(self, *, after: float | None = None) -> Frame:
        if self.broken:
            raise NotSeen("no new picture from the camera (0) for 5 s: it can't be opened")
        self.t, self.asked = max(self.t + 0.03, after or 0.0), self.asked + 1
        image = np.full((*SIZE, 3), self.light, np.uint8)
        if self.hand:
            u = 600 + self.asked * 97 % 600
            image[400:900, u:u + 90] = 30
        return Frame(image, self.t)


@pytest.fixture
def watched(simulate, monkeypatch: pytest.MonkeyPatch) -> Callable:
    """watched() -> a desk with the left hand out over it, and a camera. Every pause counts as a long one."""
    def make(things=(LOG,)):
        sim = simulate(list(things))
        arm = sim.left.arm
        sim.body.wait(sim.body.ride("left", Ride(pace(np.array([arm.home, arm.home + [0.5, 0.9, -0.6, 0.6, 0.0]]), arm.speed / 2, arm.push / 2))))
        sim.duo.camera = Camera()
        return sim

    monkeypatch.setattr(guard, "PAUSE", -1.0)
    return make


STARTS = {
    "home": lambda sim: sim.duo.home(),
    "duo home": lambda sim: jobs.do(sim.duo, {"do": "home"}, print),
    "a hand's own way home": lambda sim: sim.left.home(),
    "pick": lambda sim: sim.left.pick(LOG),
    "jaws": lambda sim: sim.right.jaws(40.0),
    "a pass": lambda sim: sim.duo.pass_across(LOG, Place(330, -190, 0.4, up="edge")),
    "both": lambda sim: sim.duo.both(lambda hand: hand.home(), lambda hand: None),
    "any ride": lambda sim: sim.body.ride("left", Ride(np.repeat(sim.left.q[None], 5, 0))),
    "a job": lambda sim: sim.duo.ready(),
}


@pytest.mark.parametrize("start", STARTS)
def test_nothing_starts_while_a_hand_is_there(watched, start: str) -> None:
    sim = watched()
    was, sim.duo.camera.hand = {hand.name: hand.q for hand in sim.duo.hands}, True
    with pytest.raises(NotSafe, match="moves over the desk"):
        STARTS[start](sim)
    for _ in range(20):
        sim.body.loop.tick()
    assert all(np.abs(hand.q - was[hand.name]).max() < 0.005 for hand in sim.duo.hands)
    sim.duo.camera.hand = False
    STARTS[start](sim)


@pytest.mark.parametrize(("wrong", "says"), [({"light": 15}, "too dark"), ({"broken": True}, "Nobody can see whether .* can't be opened")])
def test_nothing_starts_while_nobody_can_see(watched, wrong: dict, says: str) -> None:
    """And for the moment when the camera is broken, a person can say that he has looked himself."""
    sim, said = watched(), []
    sim.duo.camera = Camera(**wrong)
    with pytest.raises(NotClear, match=f"{says}.*duo home --blind"):
        jobs.do(sim.duo, {"do": "home"}, said.append)
    assert np.abs(sim.left.q - sim.left.arm.home).max() > 0.5 and not said
    asked = sim.duo.camera.asked
    assert jobs.do(sim.duo, {"do": "home", "blind": True}, said.append)
    assert np.abs(sim.left.q - sim.left.arm.home).max() < 0.05 and sim.duo.camera.asked == asked
    with pytest.raises(NotClear):                                              # he has said it for that one way home
        sim.body.wake("left")


def test_it_waits_and_says_what_for(watched) -> None:
    sim, said = watched(), []
    sim.duo.camera.hand, sim.duo.body.tell = True, lambda line: (said.append(line), setattr(sim.duo.camera, "hand", False))
    sim.left.home()
    assert said == ["Something moves over the desk. The arms wait until it is gone."]


def test_the_lamp_goes_off_while_it_waits(watched) -> None:
    """Then nothing moves in the picture any more, and that says nothing."""
    sim = watched()
    sim.duo.camera.hand, sim.duo.body.tell = True, lambda line: vars(sim.duo.camera).update(hand=False, light=5)
    with pytest.raises(NotClear, match="too dark"):
        sim.left.home()


def test_arms_that_are_on_their_way_are_not_asked(simulate) -> None:
    """Two rides one after the other, or a short thought between them, are no start. After a stop there is none so short."""
    sim = simulate([LOG])
    sim.duo.camera = Camera()
    sim.duo.look()
    sim.duo.body.look_first()
    sim.left.pick(LOG)
    once = sim.duo.camera.asked
    assert 5 < once < 40
    sim.left.follow(np.array([sim.left.q, sim.left.q + ROUGHLY]))
    assert sim.duo.camera.asked == once
    ticket = sim.body.ride("left", Ride(np.repeat(sim.left.q[None], 50, 0)))
    sim.body.hold()
    with pytest.raises(Stopped):
        sim.body.wait(ticket)
    sim.left.follow(np.array([sim.left.q, sim.left.q - ROUGHLY]))
    assert sim.duo.camera.asked > once


def test_a_touch_is_told_when_the_hand_that_touched_is_still_there(watched, monkeypatch: pytest.MonkeyPatch) -> None:
    """The arm may not even get off it then. That somebody was touched is said all the same, and not only that he is in the way."""
    sim = watched()
    real = sim.body.wait

    def wait(*tickets):
        outcomes = real(*tickets)
        sim.duo.camera.hand |= any(o.why == "bump" for o in outcomes)
        return outcomes

    monkeypatch.setattr(sim.body, "wait", wait)
    sim.left.pick(LOG)
    sim.somebody_touches("left", "carry", 0.5, (0, 20, 0))
    with pytest.raises(NotClear, match="An arm has met something with its .* moves over the desk"):
        sim.left.place(Place(-150, -110, 0.0))
    assert sim.left.held.name == "log 1" and sim.left.squeezes
    for _ in range(100):                                                      # (he lets go of it meanwhile)
        sim.body.loop.tick()
    sim.duo.camera.hand = False
    sim.duo.home()
    sim.duo.camera.hand = True
    with pytest.raises(NotClear, match="^Something moves"):                   # and it is told once
        sim.body.wake("left")
