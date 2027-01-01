"""All the eyes together, on painted pictures where everything is known to the hair."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from math import radians
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from duo import kinematics
from duo.config import Config
from duo.errors import ConfigError, NotSafe
from duo.eyes import tags, wood
from duo.eyes._scene import _in, spots_on
from duo.eyes.camera import CameraMap, Frame, arms_in_picture
from duo.eyes.look import Eyes, Look, draw
from duo.world import GUESS, Desk, Thing, height

from .painted import arms, desk_with, eyes_on, nearest, off

BLOCKS = (Thing("cube", "cube 1", 60, -200, 0.5), Thing("cube", "cube 2", -10, -330, 0.1), Thing("slab", "slab 1", 130, -150, -0.4),
          Thing("small", "small 1", -130, -210, 0.2), Thing("tall", "tall 1", 200, -210, 0.3, up="end"), Thing("round", "round 1", 10, -260, 0.9))
LOGS = (Thing("log", "log 1", -60, -190, 0.3), Thing("log", "log 2", -100, -120, 1.3, up="edge"), Thing("log", "log 3", 300, -200, 0.0),
        Thing("log", "log 4", 300, -165, 0.0), Thing("log", "log 5", 300, -182, 1.57, foot=15), Thing("log", "log 6", 420, -250, -0.6, up="edge"))


def test_a_look_finds_everything_and_says_where_it_is(config: Config) -> None:
    """The simulator's lamp hangs nearly overhead and throws no shadow to go by, so logs on top of each other may be told a layer higher."""
    eyes = eyes_on(desk_with(config, *BLOCKS, *LOGS), config)
    look = eyes.look()
    sure = [t for t in look.desk.things if t.sure > 0.5]
    assert len(sure) == 12 and not look.hidden and len(look.frames) == 3
    for true in (*BLOCKS, *LOGS):
        found, high = nearest(look.desk.things, true), height(config.kinds[true.kind], true.up)
        x, z = eyes.where.to_desk(eyes.where.to_pixel(np.array([found.x, found.z]), found.foot + high), true.foot + high)      # had the height been right
        mm, deg = off(replace(found, x=float(x), z=float(z)), true, config)
        assert mm < 2.2 and deg < 1.5, (true.name, mm, deg)
        assert found.up == true.up and found in sure and 0 <= found.foot - true.foot <= (15 if true in LOGS[2:5] else 0), (true.name, found)
    assert len({t.name for t in sure}) == 12 and look.desk.kinds == tuple(config.kinds.values())
    assert look.desk.fixed == config.desk.fixed


def test_names_stay_with_their_things(config: Config) -> None:
    """Also with one that somebody has moved; one that is new gets a number nobody had; one that was taken away is gone."""
    eyes = eyes_on(desk_with(config, *BLOCKS, *LOGS), config)
    before = eyes.look().desk
    again = eyes.look(before).desk
    assert {t.name for t in again.things} == {t.name for t in before.things} and not before.changes(again)
    gone = nearest(before.things, LOGS[0]).name
    far = replace(LOGS[5], x=470, z=-330)
    other = eyes_on(desk_with(config, *BLOCKS, *LOGS[1:5], far), config)
    now = other.look(before)
    moved = nearest(before.things, LOGS[5]).name
    assert {(c.name, c.what) for c in before.changes(now.desk)} == {(gone, "gone"), (moved, "moved")} or {
        (c.name, c.what) for c in before.changes(now.desk)} == {(moved, "gone"), (gone, "moved")}
    more = eyes_on(desk_with(config, *BLOCKS, *LOGS, replace(LOGS[0], name="another", x=480, z=-120)), config).look(before).desk
    new = [c.name for c in before.changes(more) if c.what == "new" and more.find(c.name).sure > 0.5]
    assert len(before.changes(more)) == len(new) == 1 and off(more.find(new[0]), Thing("log", "", 480, -120, 0.3), config)[0] < 2


def test_two_blocks_of_a_kind_are_told_apart_by_where_they_were(config: Config) -> None:
    world = desk_with(config, *BLOCKS)
    eyes = eyes_on(world, config)
    image, kinds = eyes.camera.frame().image, tuple(config.kinds.values())
    swapped = [replace(BLOCKS[0], name="cube 2"), replace(BLOCKS[1], name="cube 1")]
    for known in (BLOCKS[:2], swapped):
        found = tags.find(image, eyes.where, kinds, config.camera.search, known=known)
        assert all(off(next(t for t in found if t.name == k.name), k, config)[0] < 1.0 for k in known)
    assert {t.name for t in tags.find(image, eyes.where, kinds, config.camera.search)} == {"cube 1", "cube 2", "slab 1", "small 1", "tall 1", "round 1"}


def test_a_block_stands_on_what_lies_under_it(config: Config) -> None:
    """A cube on two logs, and one on the slab that was there before: nothing but its marker shows from above."""
    logs = (Thing("log", "log 1", 40, -215, 0.0), Thing("log", "log 2", 40, -185, 0.0))
    world = desk_with(config, *logs, Thing("cube", "cube 1", 40, -200, 0.2, foot=15), Thing("slab", "slab 1", 180, -240, 0.0),
                      Thing("small", "small 1", 180, -240, 0.3, foot=15))
    before = Desk((*logs, Thing("slab", "slab 1", 180, -240, 0.0)), kinds=tuple(config.kinds.values()))
    desk = eyes_on(world, config).look(before).desk
    assert desk.find("cube 1").foot == 15 and desk.find("small 1").foot == 15
    assert off(desk.find("small 1"), Thing("small", "", 180, -240, 0.3), config)[0] < 1
    for t in before.things:                       # no marker of theirs shows, but they are still there
        assert off(desk.find(t.name), t, config)[0] < 2 and desk.find(t.name).foot == 0
    assert {t.name for t in desk.on_top_of("slab 1")} == {"small 1"}


@pytest.mark.parametrize(("arm", "over"), [("left", (60.0, 70.0, -205.0)), ("left", (10.0, 70.0, -255.0)), ("right", (300.0, 80.0, -185.0))])
def test_what_an_arm_hides_is_kept_and_no_part_of_an_arm_is_a_block(config: Config, arm: str, over: tuple[float, float, float]) -> None:
    """It stands over some of them, and its shadow falls across others."""
    world = desk_with(config, *BLOCKS, *LOGS)
    eyes = eyes_on(world, config)
    before = eyes.look(arms=arms(world)).desk
    base = config.arm(arm)
    q, short = kinematics.ik(base.base.to_arm(np.array([over])), 0.3, roll=kinematics.ALONG)
    assert short[0] == 0
    world.put(arm, q[0], 30.0)
    look = eyes.look(before, arms=arms(world))
    assert {t.name for t in look.desk.things} == {t.name for t in before.things} and not before.changes(look.desk)
    behind = arms_in_picture(arms(world).q, config, pad=0, jaws=arms(world).jaws)
    for t in before.things:
        share = _in(behind, spots_on(t, config.kinds[t.kind], eyes.where)).mean()
        assert t.name in look.hidden if share > 0.7 else t.name not in look.hidden or share > 0, (t.name, share)
        assert t.name not in look.hidden or look.desk.find(t.name) == t
    assert look.hidden
    for t in eyes.look(arms=arms(world)).desk.things:      # with nothing to remember it may miss some, but nothing of an arm is a block
        there = off(t, nearest(before.things, t), config)[0] < 3
        assert there or _in(behind, spots_on(t, config.kinds[t.kind], eyes.where)).mean() < 0.1, t


def test_what_looks_like_a_log_beside_an_arm_s_shadow_is_not_sure_and_lifts_nobody(config: Config) -> None:
    """A strip of bare desk with the edge of a shadow on one side. One that somebody has put down is believed when the arms are home again."""
    rng, world = np.random.default_rng(5), desk_with(config, *LOGS[:4], Thing("log", "log 5", 90, -260, 0.9), Thing("log", "log 6", 210, -90, 0.2))
    eyes, strange = eyes_on(world, config), 0
    before = eyes.look().desk
    true = {t.name: t for t in before.things}
    for n in range(24):
        arm = config.arm(("left", "right")[n % 2])
        way, out, home = rng.uniform(-1, 1), rng.uniform(130, 240), config.arm(("right", "left")[n % 2])
        at = np.array([[arm.base.x + out * np.sin(way), rng.uniform(30, 90), 30.4 - out * np.cos(way)]])
        q, short = kinematics.ik(arm.base.to_arm(at), 0.0, roll=kinematics.ALONG)
        if short[0] > 0:
            continue
        world.put(arm.name, q[0], 30.0)
        world.put(home.name, home.home, 0.0)
        seen = eyes.look(before, arms=arms(world)).desk
        more = [t for t in seen.things if t.name not in true]
        strange += bool(more)
        assert all(t.sure < 0.5 for t in more), more
        assert all(abs(t.foot - true[t.name].foot) < 1 for t in seen.things if t.name in true), seen.things
    assert strange > 1                            # else this has shown nothing
    fresh = Thing("log", "log 7", 150, -330, 0.4)
    more = eyes_on(desk_with(config, *LOGS[:4], fresh), config).look(before).desk
    assert nearest(more.things, fresh).sure > 0.5


class Lit:
    """Another camera's pictures with light from one side on them that changes from picture to picture, or with something that moves."""

    def __init__(self, eyes: Eyes, *, lamp: tuple[float, ...] = (0.0,), hand: int = 0) -> None:
        self.camera, self.lamp, self.hand, self.n = eyes.camera, lamp, hand, 0

    def frames(self, n: int, *, gap: float = 0.05, after: float | None = None) -> list[Frame]:
        out = []
        for frame in self.camera.frames(n, gap=gap, after=after):
            image = frame.image.astype(np.float32) + self.lamp[self.n % len(self.lamp)] * np.linspace(0, 2, frame.image.shape[1])[None, :, None]
            if self.hand:
                cv2.circle(image, (900 + self.n * self.hand, 480), 60, (110, 140, 190), -1)
            out.append(Frame(np.clip(image, 0, 255).astype(np.uint8), frame.t))
            self.n += 1
        return out


def test_a_lamp_that_flickers_is_no_movement_and_what_moves_is_not_believed(config: Config) -> None:
    """Somebody watches television in a dark room; and somebody reaches across the desk."""
    world = desk_with(config, *BLOCKS, *LOGS)
    eyes = eyes_on(world, config)
    before = eyes.look().desk
    still = Eyes(Lit(eyes, lamp=(0.0, 14.0, -8.0)), config).look(before)
    assert not still.hidden and not before.changes(still.desk)
    hand = Eyes(Lit(eyes, hand=35), config).look(before)
    assert nearest(before.things, LOGS[0]).name in hand.hidden
    assert {t.name for t in hand.desk.things} == {t.name for t in before.things} and not before.changes(hand.desk)


def test_one_bad_look_does_not_lift_a_pile() -> None:
    """Two logs across two others, right under the lens, where no side shows: in one of these real pictures the edges say something
    that can't be. Of logs that haven't moved the one on top is still on top."""
    corner = {"h": [0.902308, 0.02889, -79.71171, -0.02889, 0.902308, -249.3723, 0, 0], "height": 1206.9, "below": [59.5, 100.0]}
    where, known, high = CameraMap(corner), [], []
    for n in (0, 3, 3, 5, 3, 1):
        known = wood.find(cv2.imread(str(Path(__file__).parents[1] / "data" / "eyes" / f"cabin_{n}.jpg")), where, known=known)
        left, front, right = (min(known, key=lambda t: np.hypot(t.x - x, t.z - z)).foot for x, z in ((-25, -150), (2, -123), (27, -148)))
        high.append((left, front, right))
    assert high[0][0] == high[0][2] == high[0][1] + 15
    assert high == [high[0]] * 6


TOWER = {"roof": (0.4, -125.2, 80), "left": (-25.0, -150.0, 65), "right": (25.7, -148.9, 65), "back": (-0.5, -174.2, 50), "loose": (-171.2, -179.2, 0)}
"""a real tower, put up log by log by an arm that wrote down where: middle and foot of each log that can be seen, mm. Under these lie two
flat ones and four on edge"""


def over_the_tower(config: Config) -> Config:
    """The camera's map for that corner of its picture."""
    corner = {"h": [0.902308, 0.02889, -220.47176, -0.02889, 0.902308, -244.86546, 0, 0], "height": 1206.9, "below": [215.5, 100.0]}
    return replace(config, camera=replace(config.camera, map=corner, search=(0, 0, 376, 337)))


def at_the_tower(config: Config, first: int = 0, count: int = 3, light: Callable[[np.ndarray], np.ndarray] = lambda image: image) -> Look:
    """One look at it, in another light if that is given, and it must never be told lower than it is."""
    images = [light(cv2.imread(str(Path(__file__).parents[1] / "data" / "eyes" / f"tower_{n}.jpg"))) for n in range(5)]
    camera = SimpleNamespace(frames=lambda n, after=None: [Frame(images[(first + i) % 5], 0.0) for i in range(n)])
    look = Eyes(camera, over_the_tower(config)).look(frames=count)
    for name, (x, z, foot) in TOWER.items():
        near = [t for t in look.desk.things if t.kind == "log" and np.hypot(t.x - x, t.z - z) < 6]
        assert near or name == "back", name                                # of that one little can be seen
        assert all(foot - 1 <= t.foot <= (foot + 21 if foot else 0) for t in near), (name, near)
    return look


@pytest.mark.parametrize(("first", "count"), [(0, 3), (2, 3), (3, 3), (1, 1), (2, 1), (0, 5)])
def test_a_real_tower_is_never_told_lower_than_it_is(config: Config, first: int, count: int) -> None:
    """It stands right under the lens, where none of its sides shows, and the logs on top are all there is to be seen. An arm that was
    told 30 mm too little has run into it. Its shadow, and how large its logs look, say how high it is to a finger's breadth."""
    look = at_the_tower(config, first, count)
    assert not any("how high the logs lie" in doubt for doubt in look.doubts)
    assert look.desk.find("slab 1").sure < 0.5    # it sits in the holder, whose marker isn't in this corner of the picture


@pytest.mark.parametrize("colour", [(1.1, 0.8, 0.6), (1.05, 0.55, 1.0), (0.6, 1.1, 0.6)], ids=["blue", "purple", "green"])
def test_it_is_found_under_a_coloured_lamp_and_the_look_says_so(config: Config, colour: tuple[float, float, float]) -> None:
    """Wood is told by its colour: seen as it is, there would be none in such a light."""
    look = at_the_tower(config, light=lambda image: np.clip(image * np.array(colour), 0, 255).astype(np.uint8))
    assert any("has a colour" in doubt for doubt in look.doubts)
    with pytest.raises(NotSafe, match="so much colour"):
        at_the_tower(config, light=lambda image: np.clip(image * np.array((0.1, 0.12, 1.1)), 0, 255).astype(np.uint8))


def test_a_look_says_when_there_is_no_shadow_to_go_by(config: Config) -> None:
    """Another lamp fills the shadows in, and the height is told all the same, on the high side."""
    def filled(image: np.ndarray) -> np.ndarray:
        gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2.0)
        light = gray / cv2.resize(cv2.medianBlur(cv2.resize(gray, None, fx=0.25, fy=0.25).astype(np.uint8), 61).astype(np.float32), gray.shape[::-1])
        return np.clip(image * np.where(light < 1, 1 / np.clip(light, 0.55, 1), 1)[:, :, None], 0, 255).astype(np.uint8)

    look = at_the_tower(config, light=filled)
    assert any("no shadow can be measured" in doubt for doubt in look.doubts)
    logs = [t for t in look.desk.things if t.kind == "log"]
    assert any(t.foot_sure < GUESS for t in logs), "and every log says for itself whether it is a guess"
    told = Eyes(SimpleNamespace(frames=lambda n, **how: list(look.frames)), over_the_tower(config)).look(look.desk).desk
    assert all(t.foot_sure == look.desk.find(t.name).foot_sure for t in told.things if t.name in {o.name for o in logs}), "told that, it is no surer"
    with_it, without = (draw(its, over_the_tower(config)) for its in (look, replace(look, doubts=())))
    assert with_it.shape[0] > without.shape[0]    # and it is said above the picture


def test_a_block_with_its_blank_side_up_is_found_whichever_way_it_lies(config: Config) -> None:
    """Nobody has seen it before. Which ones are missing says what it can be."""
    tall, edge = Thing("tall", "tall 1", -60, -300, 0.4), Thing("slab", "slab 1", 130, -290, 0.8, up="edge")
    look = eyes_on(desk_with(config, tall, edge, *BLOCKS[:2], BLOCKS[3], BLOCKS[5], *LOGS), config).look()
    for true in (tall, edge):
        found = nearest(look.desk.things, true)
        mm, deg = off(found, true, config)
        assert found.up == true.up and mm < 2.5 and deg < 2 and found.sure > 0.5, (true, found)
    assert sum(t.sure > 0.5 for t in look.desk.things) == 12


def test_check_says_where_one_is_or_that_it_has_gone(config: Config) -> None:
    eyes = eyes_on(desk_with(config, *BLOCKS, *LOGS), config)
    for true in (BLOCKS[2], LOGS[0], LOGS[5]):
        found = eyes.check(replace(true, x=true.x + 4, z=true.z - 3))
        mm, deg = off(found, true, config)
        assert found.name == true.name and mm < 2 and deg < 1.5, (true, found)
    for kind in ("slab", "log"):
        assert eyes.check(Thing(kind, "it", 470, -350, 0.3)) is None


def test_a_block_that_stood_still_looks_the_same_and_one_that_was_moved_does_not(config: Config) -> None:
    eyes = eyes_on(desk_with(config, *BLOCKS, *LOGS), config)
    before = eyes.look()
    name = nearest(before.desk.things, LOGS[5]).name
    after = eyes_on(desk_with(config, *BLOCKS, *LOGS[:5], replace(LOGS[5], x=430, z=-244)), config).look(before.desk)
    shades = eyes.still([t.name for t in before.desk.things if t.sure > 0.5] + ["log 99"], before, after)
    assert shades.pop("log 99") > 50
    assert shades.pop(name) > 9 and max(shades.values()) < 3


@pytest.mark.parametrize("told", [False, True])
def test_it_refuses_when_the_camera_has_been_pushed(config: Config, told: bool) -> None:
    """Every block would be told a centimetre from where it is, and as sure as ever. Also when it is told how the arms stand, folded up."""
    home = SimpleNamespace(q={name: arm.home + 0.05 for name, arm in config.arms.items()}) if told else None
    eyes, by = eyes_on(desk_with(config, *BLOCKS, *LOGS), config), [0, 0]
    image, clock = eyes.camera.frame().image, iter(range(0, 1000, 7))

    def frames(n: int, after: float | None = None) -> list[Frame]:
        t = float(next(clock))
        return [Frame(np.roll(image, by, (0, 1)), t) for _ in range(n)]

    eyes.camera.frames = frames
    for _ in range(3):
        assert not any("pushed" in doubt for doubt in eyes.look(arms=home).doubts)
    by[:] = 6, 8
    with pytest.raises(NotSafe, match="pushed by about 9 mm"):
        for _ in range(2):                        # it asks only now and then
            eyes.look(arms=home)
    with pytest.raises(NotSafe, match="pushed"):
        eyes.look(arms=home)
    by[:] = 0, 0
    assert eyes.look(arms=home).desk.things       # somebody has pushed it back


def test_one_comparison_alone_refuses_nothing(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    """Hours later, in another light, the first picture seems to have slid. The last one that was like it says that it hasn't."""
    eyes, clock, asked = eyes_on(desk_with(config, *LOGS), config), iter(range(0, 1000, 11)), []
    image = eyes.camera.frame().image
    eyes.camera.frames = lambda n, after=None: [Frame(image, float(next(clock)))]

    def moved_since(a: Frame, b: Frame, config: Config) -> tuple[float, str]:
        asked.append((a.t, b.t))
        return (9.0, "The camera has been pushed by about 9 mm.") if a.t == 0 and b.t == 22 else (0.0, "")

    monkeypatch.setattr("duo.eyes.look.moved_since", moved_since)
    doubts = [eyes.look().doubts for _ in range(4)]
    assert asked == [(0, 11), (0, 22), (11, 22), (0, 33)]
    assert [any("pushed" in d for d in some) for some in doubts] == [False, False, True, False]


def test_it_refuses_in_the_dark(config: Config) -> None:
    eyes = eyes_on(desk_with(config), config)
    eyes.camera.frames = lambda n, **k: [replace(eyes.camera.frame(), image=(eyes.camera.frame().image * 0.1).astype(np.uint8))]
    with pytest.raises(NotSafe, match="dark"):
        eyes.look()


def test_the_drawing_has_every_name(config: Config, tmp_path) -> None:
    eyes = eyes_on(desk_with(config, *BLOCKS, *LOGS), config)
    look = eyes.look()
    drawn = draw(look, config, str(tmp_path / "look.png"))
    left, up, right, down = config.camera.search
    assert drawn.shape[1] == 2 * (right - left) and drawn.shape[0] > 2 * (down - up)
    assert (cv2.imread(str(tmp_path / "look.png")) == drawn).all()
    plain = cv2.resize(look.frames[-1].image[up:down, left:right], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    top = drawn.shape[0] - plain.shape[0] - 2 * 33
    changed = np.abs(drawn[top:top + plain.shape[0]].astype(int) - plain).max(2) > 60
    for t in look.desk.things:                    # something is drawn round each
        u, v = ((eyes.where.to_pixel(np.array([[t.x, t.z]])) - (left, up)) * 2)[0].astype(int)
        assert changed[v - 60:v + 60, u - 60:u + 60].mean() > 0.02


def test_markers_are_read_to_a_tenth_of_a_degree(config: Config) -> None:
    eyes = eyes_on(desk_with(config, *BLOCKS), config)
    for true in BLOCKS:
        mm, deg = off(nearest(tags.find(eyes.camera.frame().image, eyes.where, tuple(config.kinds.values()), config.camera.search), true), true, config)
        assert mm < 1.0 and deg < 0.5, (true.name, mm, deg)
    square = np.array([[0.0, 0.0], [10, 0], [10, 10], [0, 10]])
    for turn in (-2.0, 0.3, 3.0):
        c, s = np.cos(turn), np.sin(turn)
        assert np.isclose(np.angle(np.exp(1j * (tags.turn(square @ np.array([[c, s], [-s, c]])) - turn))), 0, atol=1e-9)
    assert tags.half_turn(radians(100)) == pytest.approx(radians(-80))


def test_eyes_without_a_map_say_what_to_do(config: Config) -> None:
    eyes = Eyes(eyes_on(desk_with(config), config).camera, replace(config, camera=replace(config.camera, map={})))      # a new desk can be opened
    with pytest.raises(ConfigError, match="calibrate camera"):
        eyes.look()
