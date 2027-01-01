"""Gates: two rides that cross, at any timing."""
from __future__ import annotations

import numpy as np
import pytest

from duo.pacing import DT
from duo.plan.together import gates, who_first

STEP = 5


def crossing(first: int, second: int, here: tuple[int, int], there: tuple[int, int]) -> np.ndarray:
    """A table with one bad patch: the first ride is in the way from place here[0] to here[1], and that matters to the second one from
    there[0] to there[1]."""
    bad = np.zeros((first, second), bool)
    bad[here[0]:here[1] + 1, there[0]:there[1] + 1] = True
    return bad


def fly(bad: np.ndarray, found, held_up: dict[int, int] = {}) -> tuple[bool, int, int]:
    """Two rides tick by tick, as the loop would: -> did they ever meet, when was the second one done, how long did it stand on its way.
    held_up = at which tick the first one stands still for how long."""
    a, b, t, stood, met = 0, 0, 0, 0, False
    last_a, last_b = (bad.shape[0] - 1) * STEP, (bad.shape[1] - 1) * STEP
    while b < last_b and t < 5000:
        shut = any(g.row == b and not (a > g.other_row or a == last_a) for g in found)
        wait = held_up.pop(t, 0)
        t += 1 + wait
        if b and shut:
            stood += 1
        b += 0 if shut else 1
        a = min(last_a, a + 1)
        met |= bool(bad[min(round(a / STEP), bad.shape[0] - 1), min(round(b / STEP), bad.shape[1] - 1)])
    return met, t, stood


def test_free_to_go() -> None:
    assert gates(np.zeros((20, 30), bool), STEP, "left") == ()


def test_never_when_the_first_one_comes_to_rest_in_the_way() -> None:
    assert gates(crossing(20, 20, (15, 19), (5, 8)), STEP, "left") is None


def test_the_second_one_sets_off_just_in_time_and_never_stands_on_its_way() -> None:
    bad = crossing(40, 40, (20, 29), (10, 14))
    found = gates(bad, STEP, "left")
    met, t, stood = fly(bad, found)
    assert not met and stood == 0
    late = 30 * STEP - 9 * STEP                                                 # past the patch, just when the second one gets to it
    assert found[0].row == 0 and found[0].other_row == late + round(0.05 / DT)
    assert t == pytest.approx(found[0].other_row + 39 * STEP, abs=2)


def test_they_never_meet_whoever_is_held_up() -> None:
    rng = np.random.default_rng(0)
    for _ in range(300):
        bad = np.zeros((rng.integers(20, 60), rng.integers(20, 60)), bool)
        for _ in range(rng.integers(1, 5)):
            i, j = rng.integers(0, bad.shape[0] - 6), rng.integers(1, bad.shape[1] - 3)
            bad[i:i + rng.integers(1, 6), j:j + rng.integers(1, 12)] = True
        found = gates(bad, STEP, "left")
        assert len(found) <= 5
        for held_up in ({}, {int(rng.integers(0, 200)): int(rng.integers(1, 100))}):
            met, _, _ = fly(bad, found, held_up)
            assert not met


def test_a_gate_finds_the_right_ride_of_a_job() -> None:
    bad = crossing(40, 40, (20, 29), (10, 14))
    one = gates(bad, STEP, "left")
    many = gates(bad, STEP, [("reach", 60), ("carry", 80), ("up", 60)])
    assert [g.row for g in one] == [g.row for g in many]
    start = {"reach": 0, "carry": 60, "up": 140}
    assert [g.other_row for g in one] == [start[g.other] + g.other_row for g in many]


def test_who_goes_first() -> None:
    bad = crossing(40, 40, (30, 35), (5, 8))                                    # the second one is through long before the first one comes
    assert who_first(bad, STEP, (2.0, 2.0)) == 1
    assert who_first(bad.T, STEP, (2.0, 2.0)) == 0
    stays = crossing(40, 40, (30, 39), (5, 8))
    assert who_first(stays, STEP, (1.0, 9.0)) == 1
