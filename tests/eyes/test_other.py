"""What the eyes have no name for: real pictures with a telephone, a drone, a cup and a glass in them, and hands drawn into one."""
from __future__ import annotations

from dataclasses import replace
from math import cos, hypot, radians, sin
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from duo import kinematics
from duo.calibrate.touch import bare
from duo.config import Config
from duo.eyes._other import HIGH
from duo.eyes._scene import _in, spots_on
from duo.eyes.camera import CameraMap, Frame
from duo.eyes.look import Eyes, Look, draw
from duo.sim.world import World
from duo.world import NAMELESS, Desk, Solid, Thing, overlap, solid

from .painted import arms, eyes_on
from .wood_labels import Picture, pictures

REAL = {p.file[:-4]: p for half in ("tune", "held") for p in pictures(half)}
BARE = (-20.0, -400.0)
"""mm: where nothing lies in the picture with the telephone"""
SKIN = {"very light": (0.78, 2.8, 8.7), "light": (0.75, 3.5, 10.3), "ruddy": (0.68, 6.2, 9.9), "medium": (0.58, 4.5, 13.2), "brown": (0.43, 5.4, 14.8), "dark": (0.29, 2.5, 9.4)}
"""how many times as bright as this desk a hand looks to this camera, and how many shades redder and yellower. Worked out from the colours that
backs of hands have in white light, and from how the white paper on the desk looks"""


def at(picture: Picture, config: Config) -> Config:
    """The settings that belong to one of the cut-out pictures."""
    (h, w), down = picture.image.shape[:2], picture.where._down
    where = {"h": (down / down[2, 2]).ravel()[:8].tolist(), "height": picture.where.height, "below": picture.where.below.tolist()}
    return replace(config, camera=replace(config.camera, map=where, search=(0, 0, w // 2 * 2, h // 2 * 2)))


def look_at(image: np.ndarray, config: Config, before: Desk | None = None) -> Look:
    random = np.random.default_rng(0)

    def frames(n: int, after: float | None = None) -> list[Frame]:
        return [Frame(np.clip(image + random.normal(0, 1.5, image.shape[:2])[:, :, None], 0, 255).astype(np.uint8), 0.0) for _ in range(n)]

    return Eyes(SimpleNamespace(frames=frames), config).look(before)


def nameless(desk: Desk) -> list[Solid]:
    return [s for s in desk.fixed if s.name.startswith(NAMELESS)]


def covers(desk: Desk, x: float, z: float) -> bool:
    return any(overlap(Solid("", x, z, 0, 1, 1, 0, 1), s) for s in nameless(desk))


def hand(image: np.ndarray, where: CameraMap, x: float, z: float, yaw: float, tone: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """-> the picture with a hand lying in it, fingers along yaw and the arm behind it, with its shadow; and (h, w) where it is."""
    mask = np.zeros(image.shape[:2], np.uint8)

    def limb(a: tuple[float, float], b: tuple[float, float], thick: float) -> None:
        ends = [(x + cos(yaw) * u - sin(yaw) * v, z + sin(yaw) * u + cos(yaw) * v) for u, v in (a, b)]
        p, q = where.to_pixel(np.array(ends), 15.0).round().astype(int).tolist()
        cv2.line(mask, p, q, 1, round(thick * where.scale()), cv2.LINE_AA)

    for out, long, degrees in ((-31, 60, -13), (-11, 74, -4), (10, 80, 4), (30, 73, 12)):
        limb((38, out), (38 + long * cos(radians(degrees)), out + long * sin(radians(degrees))), 17)
    limb((-14, 36), (28, 80), 21)
    limb((-25, 0), (25, 0), 84)
    limb((-40, 0), (-330, 0), 54)
    half = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    shadow = cv2.GaussianBlur(np.roll(mask, (14, 6), (0, 1)).astype(np.float32), (0, 0), 4.0)
    far = np.minimum(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / 8, 1)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    desk = np.median(lab[::4, ::4].reshape(-1, 3), 0)
    lab[:, :, 0] *= 1 - 0.25 * shadow
    lab[:, :, 1:] += (2, 4) * shadow[:, :, None]
    skin = np.stack([desk[0] * tone[0] * (0.9 + 0.12 * far), np.full(mask.shape, desk[1] + tone[1]), np.full(mask.shape, desk[2] + tone[2])], 2)
    lab += (skin - lab) * half[:, :, None]
    return cv2.cvtColor(np.clip(lab, 0, 255).round().astype(np.uint8), cv2.COLOR_LAB2BGR), mask > 0


@pytest.mark.parametrize(("file", "places"), [("1231_155411", [(-113, -300)]), ("1231_163500", [(585, -365)]), ("1231_130133", [(-165, -405), (-75, -390)])],
                         ids=["a telephone", "a drone", "a cup and a glass"])
def test_what_has_no_name_is_something_to_go_round(config: Config, file: str, places: list[tuple[float, float]]) -> None:
    """Else the desk there would be bare: a tower was planned on top of the telephone."""
    desk_there = at(REAL[file], config)
    look = look_at(REAL[file].image, desk_there)
    for x, z in places:
        assert covers(look.desk, x, z), (x, z)
        assert not bare(SimpleNamespace(config=desk_there, desk=look.desk), x, z, 10.0)
    assert all(s.foot == 0 and s.high == HIGH for s in nameless(look.desk))
    again = look_at(REAL[file].image, desk_there, look.desk)
    assert {s.name for s in nameless(again.desk)} == {s.name for s in nameless(look.desk)}
    assert draw(look, desk_there).size


def test_a_fence_round_nothing_is_said(config: Config) -> None:
    """Somebody has moved what stood there. Round the telephone and round a log there is something; an arm in front of it tells nobody anything."""
    picture = REAL["1231_155411"]
    desk_there = at(picture, config)
    logs = [t for t in look_at(picture.image, desk_there).desk.things if t.kind == "log" and t.sure > 0.9 and t.foot == 0]
    fence = [Solid("a telephone", -113, -300, 0.0, 150, 90, 0, 20), Solid("a toy", logs[0].x, logs[0].z, 0.5, 90, 70, 0, 40), Solid("a vase", *BARE, 0.3, 70, 70, 0, 200, round=True)]
    look = look_at(picture.image, replace(desk_there, desk=replace(desk_there.desk, fixed=tuple(fence))))
    said = [doubt for doubt in look.doubts if "bare desk" in doubt]
    assert len(said) == 1 and said[0].startswith("a vase should stand at") and "desk.fixed in duo.toml" in said[0]


@pytest.mark.parametrize("file", ["1231_171353", "1231_172030", "1231_162752", "1224_231552", "1231_160815"])
def test_bare_desk_shadows_paper_and_blocks_are_not_something(config: Config, file: str) -> None:
    """Where the hands work. (At the right-hand end lie a red tool and a drone, at the left in one of them stands a red rack.)"""
    look = look_at(REAL[file].image, at(REAL[file], config))
    assert [s for s in nameless(look.desk) if -110 < s.x < 130 and -450 < s.z < 0 or 130 < s.x < 470 and -450 < s.z < -20 and file[:4] == "1231"] == []


@pytest.mark.parametrize("tone", SKIN)
@pytest.mark.parametrize(("x", "z", "yaw"), [(-90, -170, 0.2), (-110, -250, 0.6)])
def test_a_hand_that_lies_still_is_gone_round_and_no_finger_is_a_log(config: Config, tone: str, x: float, z: float, yaw: float) -> None:
    """Nothing moves, so nobody who waits for a movement sees it. And a finger is as wide as a log on its edge, and of a colour that wood can have."""
    picture = REAL["1231_171353"]
    there = at(picture, config)
    image, mask = hand(picture.image, picture.where, x, z, yaw, SKIN[tone])
    desk = look_at(image, there).desk
    assert covers(desk, x, z) and covers(desk, x + 70 * cos(yaw), z + 70 * sin(yaw))
    fingers = [t for t in desk.things if _in(mask, spots_on(t, config.kinds[t.kind], picture.where)).mean() > 0.6]
    assert all(t.sure < 0.5 for t in fingers), fingers


def test_what_lies_within_reach_of_still_fingers_is_left_alone(config: Config) -> None:
    """Pale fingers are missing from the boxes round a hand, and are told as logs at any height. So nobody takes what is that near; what lies farther
    off is as sure as ever."""
    picture = REAL["1231_171353"]
    there = at(picture, config)
    alone = {(round(t.x, -1), round(t.z, -1)): t.sure for t in look_at(picture.image, there).desk.things}
    assert min(alone[-30, -130], alone[80, -170], alone[180, -230]) > 0.9
    image, _ = hand(picture.image, picture.where, -225, -126, 0.0, SKIN["light"])      # its fingertips 45 mm from a log that lies on two others
    beside = {(round(t.x, -1), round(t.z, -1)): t.sure for t in look_at(image, there).desk.things}
    assert beside[-30, -130] < 0.5 and min(beside[80, -170], beside[180, -230]) > 0.9


def test_in_dim_light_the_look_says_what_it_cannot_see(config: Config) -> None:
    dim, day = (look_at(REAL[file].image, at(REAL[file], config)) for file in ("1230_181550", "1231_171353"))
    assert any("so dim" in doubt for doubt in dim.doubts) and not any("so dim" in doubt for doubt in day.doubts)


def test_a_holder_whose_marker_cannot_be_read_is_gone_round_and_its_blocks_are_left_alone(config: Config) -> None:
    """By the light of one lamp, with no look before that had it. The blocks in it were told to stand on the desk, and a hand was sent down there."""
    look = look_at(REAL["1230_183205"].image, at(REAL["1230_183205"], config))
    assert not any(s.name == "wheel" for s in look.desk.fixed) and any("marker (number 24) can't be read" in doubt for doubt in look.doubts)
    sits = [t for t in look.desk.things if config.kinds[t.kind].tag is not None and hypot(t.x - 136, t.z + 175) < 100]
    assert len(sits) >= 4 and all(t.sure < 0.5 for t in sits), sits
    other = look_at(REAL["1230_181550"].image, at(REAL["1230_181550"], config))       # the same evening, and here it can
    assert any(s.name == "wheel" for s in other.desk.fixed) and not any("holder" in doubt for doubt in other.doubts)


@pytest.mark.parametrize("colour", [(0.95, 0.95, 0.94), (0.72, 0.72, 0.72), (0.36, 0.23, 0.15)], ids=["white", "gray", "walnut"])
def test_on_a_desk_that_is_not_light_wood_the_look_says_why_it_has_no_logs(config: Config, colour: tuple[float, float, float]) -> None:
    """They are gone round there, as everything is that has no name."""
    logs = [Thing("log", "log 1", -60, -190, 0.3), Thing("log", "log 2", 300, -200, 0.0), Thing("log", "log 3", 60, -120, 1.2, up="edge")]
    world = World(config, Desk(tuple(logs), fixed=config.desk.fixed, kinds=tuple(config.kinds.values())))
    try:
        world.picture(64, 64)
    except Exception as why:                      # no graphics on this machine
        pytest.skip(f"nothing can be drawn here: {why}")
    model = world._painter.model
    model.geom_rgba[model.geom("desk").id][:3] = colour
    look = look_at(world.picture(), config)
    assert all(covers(look.desk, t.x, t.z) or any(hypot(o.x - t.x, o.z - t.z) < 10 for o in look.desk.things) for t in logs)
    assert any("desk of light wood" in doubt for doubt in look.doubts)


def test_it_stays_while_an_arm_is_in_front_of_it_and_goes_when_it_is_taken_away(config: Config) -> None:
    """An arm that flew over a glass hid it, the next look had none, and the arm after that hit it."""
    glass, log = Solid("a glass", -30, -165, 0.0, 70, 70, 0.0, 110.0, round=True), Thing("log", "log 1", 110, -200, 0.8)

    def world(*more: Solid) -> World:
        return World(config, Desk((log,), fixed=(*config.desk.fixed, *more), kinds=tuple(config.kinds.values())))

    full = world(glass)
    eyes = eyes_on(full, config)
    before = eyes.look().desk
    (seen,) = nameless(before)
    assert hypot(seen.x - glass.x, seen.z - glass.z) < 8 and 65 < seen.long < 95
    assert nameless(eyes.look(before).desk) == [seen]
    q, short = kinematics.ik(config.arm("left").base.to_arm(np.array([[10.0, 130.0, -190.0]])), 0.3, roll=kinematics.ALONG)
    assert short[0] == 0
    full.put("left", q[0], 30.0)
    assert nameless(eyes.look(before, arms=arms(full)).desk) == [seen]
    assert nameless(eyes_on(world(), config).look(before).desk) == []


def test_a_log_beside_it_is_left_alone_and_one_farther_off_is_not(config: Config) -> None:
    near, far = Thing("log", "log 1", -60, -117, 0.0), Thing("log", "log 2", 110, -200, 0.8)
    phone = Solid("a telephone", -60, -165, 0.0, 150, 68, 0.0, 9.0)
    look = eyes_on(World(config, Desk((near, far), fixed=(*config.desk.fixed, phone), kinds=tuple(config.kinds.values()))), config).look()
    sure = {round(t.x, -1): t.sure for t in look.desk.things}
    assert covers(look.desk, -60, -165) and sure[110.0] > 0.5 and sure[-60.0] < 0.5
    assert not any(overlap(solid(config.kinds["log"], far), s, 20) for s in nameless(look.desk))
