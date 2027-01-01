"""The desk from above with the moves drawn in: what `--dry` shows.

    sand      a block, the darker the higher it lies; a thick rim = it stands on edge
    gray      what never moves, and stacks that are left alone
    green     where the drawing wants something, and the moves that bring it there
    violet    from one hand to the other
    orange    out of the way
    red       pushed, or drawn out with one finger; a red arrow on a block: which way it leans
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from duo.config import Config
from duo.plan.moves import Move
from duo.record import save_picture
from duo.world import LEANS as TILTED
from duo.world import Desk, Place, Solid, put, solid

SCALE, ROUND_IT, LINE = 2.2, 75.0, 24
"""pixels a mm; mm of desk shown round everything that matters; pixels for a line of text"""
INK, PAPER, FAINT, STILL = (60, 50, 40), (250, 250, 250), (200, 196, 190), (150, 130, 110)
LOW, HIGH, WANTED, LEANS = (165, 205, 235), (110, 165, 215), (120, 170, 90), (40, 40, 200)
"""blue green red, as OpenCV has it"""
BY_MOVE = {"carry": (90, 140, 40), "across": (170, 60, 150), "park": (40, 130, 230), "hook": (50, 50, 210), "shove": (50, 50, 210)}


def draw(desk: Desk, config: Config, goal: Sequence[Place] = (), moves: Sequence[Move] = (), lines: Sequence[str] = (), *,
         path: str | Path | None = None) -> np.ndarray:
    """(h, w, 3) uint8. `lines` = what is written below, one for each move. Saved as well when given a path."""
    shapes = [solid(config.kinds[it.kind], it) for it in (*desk.things, *goal, *(m.to for m in moves))] or list(desk.fixed)
    middles = np.array([(s.x, s.z) for s in shapes] or [(0.0, 0.0)])
    low, high = middles.min(0) - ROUND_IT, middles.max(0) + ROUND_IT
    wide, deep = (int(d) for d in np.ceil((high - low) * SCALE))
    sheet = np.full((deep + LINE * len(lines) + 16, max(wide, 700), 3), PAPER, np.uint8)

    def at(x: float, z: float) -> tuple[int, int]:
        return int((x - low[0]) * SCALE), int((z - low[1]) * SCALE)

    for s in desk.fixed:
        _box(sheet, at, s, FAINT, fill=True)
        _box(sheet, at, s, STILL)
    for t in sorted(desk.things, key=lambda t: t.foot):
        s, up = solid(config.kinds[t.kind], t), min(1.0, t.foot / 50.0)
        _box(sheet, at, s, tuple(int(a + (b - a) * up) for a, b in zip(LOW, HIGH, strict=True)), fill=True)
        _box(sheet, at, s, INK if t.sure >= 0.5 else STILL, thick=2 if t.up == "edge" else 1)
        if t.tilt > TILTED:
            cv2.arrowedLine(sheet, at(t.x, t.z), at(t.x + 14 * math.cos(t.tilt_to), t.z + 14 * math.sin(t.tilt_to)), LEANS, 2, cv2.LINE_AA)
    for p in goal:
        _box(sheet, at, solid(config.kinds[p.kind], p), WANTED, thick=2)
    now, numbers = {t.name: t for t in desk.things}, []
    for n, move in enumerate(moves, 1):
        t, colour = now[move.thing], BY_MOVE[move.kind]
        _box(sheet, at, solid(config.kinds[t.kind], move.to), colour)
        cv2.arrowedLine(sheet, at(t.x, t.z), at(move.to.x, move.to.z), colour, 2, cv2.LINE_AA, tipLength=0.08)
        numbers.append((str(n), at((t.x + 2 * move.to.x) / 3, (t.z + 2 * move.to.z) / 3), colour))
        now[move.thing] = put(t, move.to)
    for t in desk.things:
        x, y = at(t.x, t.z)
        _write(sheet, t.name.removeprefix("log ") + (f" {t.foot:.0f} up" if t.foot >= 1.0 else ""), (x - 8, y + 5), INK)
    for text, where, colour in numbers:
        _write(sheet, text, where, colour, 0.6)
    for n, text in enumerate(lines):
        _write(sheet, text, (8, deep + LINE * (n + 1) - 6), BY_MOVE[moves[n].kind] if n < len(moves) else INK)
    if path is not None:
        save_picture(path, sheet)
    return sheet


def _box(sheet: np.ndarray, at, s: Solid, colour: tuple[int, int, int], *, fill: bool = False, thick: int = 1) -> None:
    if s.round:
        cv2.circle(sheet, at(s.x, s.z), int(s.long / 2 * SCALE), colour, -1 if fill else thick, cv2.LINE_AA)
        return
    c, n, a, b = math.cos(s.yaw), math.sin(s.yaw), s.long / 2, s.wide / 2
    rim = np.array([at(s.x + c * u - n * v, s.z + n * u + c * v) for u, v in ((a, b), (a, -b), (-a, -b), (-a, b))])
    if fill:
        cv2.fillPoly(sheet, [rim], colour, cv2.LINE_AA)
    else:
        cv2.polylines(sheet, [rim], True, colour, thick, cv2.LINE_AA)


def _write(sheet: np.ndarray, text: str, where: tuple[int, int], colour: tuple[int, int, int], size: float = 0.42) -> None:
    """With a pale rim, so that it can be read on anything."""
    for thick, c in ((3, PAPER), (1, colour)):
        cv2.putText(sheet, text, where, cv2.FONT_HERSHEY_SIMPLEX, size, c, thick, cv2.LINE_AA)
