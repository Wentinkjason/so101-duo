"""What the two hands can do for an audience. Two sorts:

    drawings   tidy, tower, house, jenga: a function `drawing(desk, config, ...)` that gives back a list of places. duo.build
               does the rest. Nothing in such a file moves anything
    acts       jenga's push, wheel, handshake, dance, draw: a function `perform(duo, ...)` that says what both hands do, and when

`SHOWS` is what the command line offers: one line each, no numbers to type.
"""
from __future__ import annotations

SHOWS: dict[str, tuple[str, str]] = {
    "tidy": ("duo.shows.tidy", "every loose block to its own place, logs in rows at the back"),
    "tower": ("duo.shows.tower", "all the blocks on top of each other"),
    "house": ("duo.shows.house", "a log cabin with a roof"),
    "jenga": ("duo.shows.jenga", "one hand pushes a log out of the tower, the other one catches it"),
    "wheel": ("duo.shows.wheel", "blocks out of the turning holder and back in"),
    "handshake": ("duo.shows.handshake", "the two hands greet each other"),
    "dance": ("duo.shows.dance", "both arms to a beat"),
    "draw": ("duo.shows.draw", "a pen on paper"),
}
"""name -> (module, what it does)"""
