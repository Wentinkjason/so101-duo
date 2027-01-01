"""A turning holder with six pockets, between the two arms. A hand turns it by pushing with one finger in a notch on its rim; it
clicks at every stop. Which block sits in which pocket is read off their markers every time, never assumed."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from duo.config import Config
from duo.duo import Duo
from duo.eyes.look import Look
from duo.world import Place, Solid


@dataclass(frozen=True)
class Wheel:
    """How it stands now."""

    x: float
    z: float
    turn: float
    """rad; 0 = pocket 0 points along +x"""
    pockets: tuple[str, ...]
    """kind in each pocket, "" = empty, in the order of their yaw"""


def find(look: Look, config: Config) -> Wheel | None:
    """From the marker in its middle and the ones on the blocks. None = there is no wheel on this desk."""
    raise NotImplementedError


def solids(wheel: Wheel, config: Config) -> list[Solid]:
    """Disc and pocket walls, to keep clear of."""
    raise NotImplementedError


def turn_to(duo: Duo, wheel: Wheel, pocket: int, hand: str) -> Wheel:
    """Bring this pocket in front of this hand, the short way round, several clicks in one go. -> how it stands then"""
    raise NotImplementedError


def fetch(duo: Duo, kind: str, to: Place) -> None:
    """Out of its pocket, to there, by whichever hand has the shorter way."""
    raise NotImplementedError


def back(duo: Duo, kind: str) -> None:
    """From the desk into the nearest pocket it fits."""
    raise NotImplementedError


def perform(duo: Duo, *, kinds: Sequence[str] = ()) -> None:
    """Everything out in a row, then everything back in. kinds = only these."""
    raise NotImplementedError
