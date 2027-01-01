"""calibrate.camera on painted pictures: the camera really hangs crooked there, and the config says something else."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from duo.calibrate import camera as calibrate
from duo.calibrate._sum import Lens
from duo.config import Config, load, save_measured
from duo.eyes.camera import CameraMap, Frame
from duo.world import Thing

from .painted import Painted, arms, desk_with

SIZE = (1080, 1920)
CROOKED = (0.0, 0.0, 0.0, 7.0, -4.0, 0.0, 0.0, 8.0, -6.0)
"""of the nine numbers of a Lens: 0.8 and 0.5 degrees out of plumb, and its middle 10 pixels from the picture's"""
MESS = (*(Thing("log", f"log {n}", x, z, yaw) for n, (x, z, yaw) in enumerate((
            (-170, -380, 0.1), (-180, -230, 1.3), (-90, -60, 0.5), (60, -390, -0.6), (200, -400, 0.0), (330, -330, 1.0), (430, -400, -0.3),
            (560, -360, 0.7), (600, -200, 1.5), (480, -90, 0.2), (400, -210, -1.1), (-60, -290, 2.0)))),
        Thing("log", "log 20", 320, -140, 0.0), Thing("log", "log 21", 320, -100, 0.0), Thing("log", "log 22", 302, -120, 1.5708, foot=15),
        Thing("log", "log 23", 340, -120, 1.5708, foot=15), Thing("tall", "tall 1", 530, -240, 0.5, up="end"), Thing("cube", "cube 1", -140, -130, 0.3),
        Thing("cube", "cube 2", 250, -260, 0.9), Thing("slab", "slab 1", 60, -200, 0.4))
GRID = np.array([(x, z) for x in (-200, 0, 220, 440, 640) for z in (-430, -250, -70, 90)], float)


def hanging(config: Config, *q: float) -> CameraMap:
    """The config's camera, moved and turned a little."""
    return Lens(CameraMap(config.camera.map), SIZE).map(np.array(q, float))


def with_map(config: Config, where: CameraMap, **more: object) -> Config:
    return replace(config, camera=replace(config.camera, map=calibrate.numbers(where) | more))


def apart(found: CameraMap, true: CameraMap, y: float = 0.0) -> float:
    """The most any pixel of the desk is off, mm."""
    return float(np.hypot(*(found.to_desk(true.to_pixel(GRID, y), y) - GRID).T).max())


class Stuck(Painted):
    """With markers stuck to the desk, which the simulator doesn't know."""

    marks = {6: (430.0, 60.0, 3.0), 8: (-190.0, -300.0, -1.5), 9: (120.0, -300.0, 0.1)}

    def frame(self, *, after: float | None = None) -> Frame:
        frame, where = super().frame(after=after), CameraMap(self.world.config.camera.map)
        for number, (x, z, yaw) in self.marks.items():
            print_ = np.full((60, 60), 255, np.uint8)
            print_[6:54, 6:54] = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), number, 48)
            square = np.array([[-25, -25], [25, -25], [25, 25], [-25, 25]], float) @ np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) + (x, z)
            to = cv2.getPerspectiveTransform(np.array([[0, 0], [60, 0], [60, 60], [0, 60]], np.float32) - 0.5, where.to_pixel(square).astype(np.float32))
            there = cv2.warpPerspective(np.full_like(print_, 1), to, SIZE[::-1]) > 0
            frame.image[there] = np.clip(cv2.warpPerspective(print_, to, SIZE[::-1], flags=cv2.INTER_AREA), 15, 235)[there][:, None]
        return frame


def found(config: Config, camera: Painted) -> calibrate.Measured:
    return calibrate.measured(camera.frames(3), config, arms(camera.world).q, arms(camera.world).jaws)


def test_points_give_the_map_back(config: Config) -> None:
    true, random = hanging(config, *CROOKED), np.random.default_rng(1)
    mm, y = random.uniform((-220, -450), (660, 140), (40, 2)), random.choice((0.0, 15.0, 60.0), 40)
    pixels = true.to_pixel(mm, y) + random.normal(0, 0.1, (40, 2))
    its, off = calibrate.fit(pixels, mm, y)
    assert apart(CameraMap(its), true) < 0.15 and apart(CameraMap(its), true, 100) < 0.5 and off.max() < 0.5
    assert abs(its["height"] - true.height) < 25 and np.hypot(*(np.array(its["below"]) - true.below)) < 8
    pixels[7] += 40                                # somebody has typed one of them wrong
    weights = np.ones(40)
    assert calibrate.fit(pixels, mm, y)[1].argmax() == 7
    weights[7] = 0
    assert apart(CameraMap(calibrate.fit(pixels, mm, y, weights=weights)[0]), true) < 0.15
    flat = CameraMap(calibrate.fit(true.to_pixel(mm), mm, np.zeros(40))[0])
    assert apart(flat, true) < 0.1 and 900 < flat.height < 1700              # its height nobody can tell: what is usual
    with pytest.raises(ValueError, match="four points"):
        calibrate.fit(pixels[:3], mm[:3], y[:3])


def test_an_error_put_in_on_purpose_is_found(config: Config) -> None:
    """The config has the camera 7 mm and 0.4 degrees off, 90 mm too high and hanging straight."""
    true = with_map(config, hanging(config, *CROOKED))
    wrong = with_map(config, hanging(config, 1.0, 7.5, 3.5, 0, 0, 5, -5, 0, 0))
    assert apart(CameraMap(wrong.camera.map), CameraMap(true.camera.map)) > 8
    its = found(wrong, Painted(desk_with(true, *MESS)))
    assert its.good and its.left_over < 0.4, its.words
    where = CameraMap(its.values)
    assert apart(where, CameraMap(true.camera.map)) < 1.5 and apart(where, CameraMap(true.camera.map), 60) < 2.5, its.words
    assert abs(where.height - 1206.9) < 50


def test_a_new_desk_needs_nothing_but_its_outline(config: Config) -> None:
    """Nobody has measured anything yet: there is the outline somebody typed in, and roughly where in the picture the desk is."""
    true = with_map(config, hanging(config, *CROOKED))
    its = found(replace(config, camera=replace(config.camera, map={})), Painted(desk_with(true, *MESS)))
    assert its.good, its.words
    assert apart(CameraMap(its.values), CameraMap(true.camera.map)) < 1.5 and 1050 < its.values["height"] < 1350, its.words


def test_after_a_push_everything_is_where_it_was(config: Config, tmp_path) -> None:
    """The markers on the desk carry the frame, although the desk was typed in 6 mm too long: first it is measured, then the camera is
    knocked and measured again, and both maps say the same of every spot."""
    (tmp_path / "duo.toml").write_bytes(config.file.read_bytes())
    (tmp_path / "duo.measured.toml").write_bytes(config.file.with_name("duo.measured.toml").read_bytes())
    typed = load(tmp_path / "duo.toml")
    typed = replace(typed, desk=replace(typed.desk, outline=((-225, -458), (668, -458), (668, 156), (-225, 156))))
    here, there = hanging(config, *CROOKED), hanging(config, 2.0, -0.4, -6.0, 9.0, 1.0, 12.0, -9.0, 8.0, -6.0)
    first = found(typed, Stuck(desk_with(with_map(config, here), *MESS)))
    assert first.good and {int(m[0]) for m in first.values["marks"]} == {6, 8, 9}, first.words
    save_measured(typed, "camera", {k: v for k, v in first.values.items() if "." not in k}, left_over=first.left_over, note=first.words)
    again = replace(typed, camera=load(tmp_path / "duo.toml").camera)
    assert apart(CameraMap(again.camera.map), CameraMap(first.values)) < 0.1      # it survives the file
    second = found(again, Stuck(desk_with(with_map(config, there), *MESS)))
    assert second.good and "Marker 9 is 0." in second.words, second.words
    before, after = CameraMap(first.values), CameraMap(second.values)
    moved = np.hypot(*(after.to_desk(there.to_pixel(GRID)) - before.to_desk(here.to_pixel(GRID))).T)
    assert moved.max() < 1.0, second.words


def test_too_little_to_go_by_is_said(config: Config) -> None:
    its = found(config, Painted(desk_with(config, *MESS[:3])))
    assert not its.good and not its.values and "too little to go by" in its.words and "0 markers" in its.words


def test_the_lens_height_from_the_blocks_alone(config: Config) -> None:
    true = with_map(config, hanging(config, *CROOKED))
    wrong = with_map(config, hanging(config, 0, 7.5, 0, 7, -4, 0, 0, 8, -6))      # only its height is off, by 90 mm
    camera = Painted(desk_with(true, *MESS))
    high, below = calibrate.height_from_sides([f.image for f in camera.frames(3)], MESS, wrong)
    assert abs(high - 1206.9) < 45 and np.hypot(*(np.array(below) - true.camera.map["below"])) < 15


def test_measure_takes_its_pictures_from_the_duo(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    camera = Painted(desk_with(config, *MESS[:2]))
    duo = SimpleNamespace(camera=camera, config=config, body=SimpleNamespace(state=lambda: arms(camera.world)))
    seen: list[Sequence[Frame]] = []
    monkeypatch.setattr(calibrate, "measured", lambda frames, *rest: seen.append(frames) or "it")
    assert calibrate.measure(duo) == "it" and len(seen[0]) == calibrate.PICTURES
