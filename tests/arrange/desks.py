"""Desks to try things on: one real collapsed tower, as labelled from its picture, and small ones that are each about one thing."""
from __future__ import annotations

import json
import math
from pathlib import Path

from duo.world import Desk, Place, Thing

from .conftest import ROOT, wheel


def log(name: str, x: float, z: float, yaw: float = 0.0, up: str = "flat", foot: float = 0.0, tilt: float = 0.0, tilt_to: float = 0.0, **more) -> Thing:
    """A log; angles in degrees."""
    return Thing("log", name, x, z, math.radians(yaw), foot, up, tilt=math.radians(tilt), tilt_to=math.radians(tilt_to), **more)


def place(name: str, x: float, z: float, yaw: float = 0.0, up: str = "flat", foot: float = 0.0, on: tuple[str, ...] = (), kind: str = "log") -> Place:
    return Place(x, z, math.radians(yaw), foot, up, kind, name, on)


def labelled(picture: str) -> Desk:
    """The logs on the left side of one of the pictures in tests/data/wood, and the turning holder."""
    frames = json.loads((ROOT / "tests" / "data" / "wood" / "labels.json").read_text(encoding="utf-8"))["frames"]
    logs = next(f["logs"] for f in frames if f["file"] == picture)
    return Desk(tuple(log(v["id"], v["x"], v["z"], v["yaw"], v["up"], v["foot"]) for v in logs if v["x"] < 95), wheel())


def real_pile() -> Desk:
    """A tower has just fallen over, and everything lies in between everything else. Ten logs, two of them out of reach."""
    return labelled("1231_182841.jpg")


def same_pile_later() -> Desk:
    """A quarter of an hour later, as it was left by somebody who had to work out the order by hand."""
    return Desk((log("Y", -48.5, -60.1, 27.1), log("N", -152.0, -68.0, 80.0, "edge", 15.0), log("B", -90.5, -118.4, -15.2), log("A", -111.0, -77.2, 40.6, "edge"),
                 log("S", 56.6, -88.3, 73.6, "edge"), log("D", -63.1, -157.0, -3.4, "edge"), log("F", -135.8, -182.9, -31.3), log("E", -152.3, -68.0, 80.3)), wheel())


def tower_where_it_stood() -> list[Place]:
    """The tower drawn right into the middle of the real pile, where the old one had stood."""
    walls = ("wall left", "wall right")
    return [place("wall left", -70, -155, 90, "edge"), place("wall right", -4, -155, 90, "edge"), place("back", -37, -187.5, 0, "edge", 25, walls),
            place("middle", -37, -156.5, 0, "edge", 25, walls), place("front", -37, -122.5, 0, "edge", 25, walls),
            place("roof", -52, -155, 90, "flat", 50, ("back", "middle", "front"))]


def row(n: int, gap: float, x: float = -60.0, z: float = -160.0) -> Desk:
    """`n` logs on edge side by side, pointing away from the arms, `gap` mm of air between them."""
    return Desk(tuple(log(str(i + 1), x + i * (15 + gap), z, 90, "edge") for i in range(n)), wheel())


def shelf(n: int, x: float = -120.0, z: float = -70.0) -> list[Place]:
    """`n` places for logs on edge, with room for a hand between them."""
    return [place(f"spot {i + 1}", x + 45 * i, z, 90, "edge") for i in range(n)]


def heaps() -> list[tuple[int, str, Desk]]:
    """Two hundred heaps from physics (make_heaps.py): logs dropped one by one, and little towers that somebody knocked over."""
    data = json.loads((Path(__file__).parent / "heaps.json").read_text(encoding="utf-8"))
    return [(h["seed"], h["how"], Desk(tuple(log(f"log {i + 1}", *v) for i, v in enumerate(h["logs"])), wheel() if h["wheel"] else ())) for h in data]
