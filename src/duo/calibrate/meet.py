"""Where in the air both hands can hold a block: worked out, not flown."""
from __future__ import annotations

import numpy as np

from duo.calibrate import Measured
from duo.duo import Duo
from duo.plan.handover import LEAST_LONG, STORED, meeting_places, numbers
from duo.plan.room import Arms


def measure(duo: Duo) -> Measured:
    """plan.handover.meeting_places for every kind long enough for two hands, kept in the runs folder."""
    config, arms = duo.config, Arms(duo.config)
    found = {name: meeting_places(kind.size[0], arms, config) for name, kind in config.kinds.items()
             if kind.size[0] >= LEAST_LONG and not kind.round}
    config.runs.mkdir(parents=True, exist_ok=True)
    np.savez(config.runs / STORED, bases=numbers([arm.base for arm in config.arms.values()]), **found)
    words = ", ".join(f"{len(places)} places for a {name}, {places[0, 6]:.0f} mm between the claws at the best"
                      for name, places in found.items() if len(places))
    good = all(len(places) for places in found.values())
    return Measured("meet", {}, 0.0, "mm", good, words or "the two arms don't get to the same place in the air anywhere")
