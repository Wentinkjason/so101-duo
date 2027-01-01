"""The pictures: where they can be written, and what they say about a log that lies flat."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
import pytest

from duo import sketch
from duo.eyes.camera import Frame
from duo.eyes.look import Look, draw
from duo.record import Record, save_picture
from duo.world import Desk

from .desks import log


@pytest.mark.parametrize("name", ["Robot desk", "J\u00f6rg", "\u0418\u0432\u0430\u043d"])
def test_a_folder_may_have_any_name(tmp_path, config, name):
    """OpenCV can't write to a path with such letters in it on Windows, and a person's own folder is full of them."""
    folder, grey = tmp_path / name, np.full((1080, 1920, 3), 120, np.uint8)
    folder.mkdir()
    sketch.draw(Desk((log("log 1", 0, -150),)), config, path=folder / "sketch.png")
    draw(Look(Desk(), (Frame(grey, 0.0),), (), 0.0), config, str(folder / "look.jpg"))
    with Record(folder, "a job") as record:
        record.picture("look-03", grey)
    for file in (folder / "sketch.png", folder / "look.jpg", record.folder / "look-03.jpg"):
        assert cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), cv2.IMREAD_COLOR).shape[2] == 3
    with pytest.raises(OSError):
        save_picture(folder / "nowhere" / "x.png", grey)


def test_a_flat_log_has_no_arrow(config):
    """The simulator never gives an exact 0. What leans by less than 3 degrees, or lies less than a mm up, lies flat on the desk."""
    flat = log("log 1", 0, -150)
    still = sketch.draw(Desk((flat,)), config)
    assert (sketch.draw(Desk((replace(flat, tilt=1e-6, foot=-0.003),)), config) == still).all()
    assert (sketch.draw(Desk((replace(flat, tilt=0.2),)), config) != still).any() and (sketch.draw(Desk((replace(flat, foot=15.0),)), config) != still).any()
