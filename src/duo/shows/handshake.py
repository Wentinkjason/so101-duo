"""Two hands meet in the middle: a fist bump, or the whole greeting. What the taps come from is that one fist closes in by a few
millimetres on purpose, with the reflex listening: the touch is felt, not assumed."""
from __future__ import annotations

from duo.duo import Duo


def perform(duo: Duo, *, short: bool = False) -> None:
    """The whole greeting; short=True: one bump and home."""
    raise NotImplementedError
