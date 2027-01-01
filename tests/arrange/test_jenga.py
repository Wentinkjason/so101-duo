"""Jenga: the tower, the turn, and the tower again. With the pretend hands of pretend.py."""
from __future__ import annotations

from dataclasses import replace

import pytest

from duo.errors import DuoError, NotSeen
from duo.plan.moves import Moves
from duo.plan.order import check
from duo.shows import jenga
from duo.world import Desk, Solid, near, put

from .conftest import wheel
from .desks import log, same_pile_later
from .pretend import Luck, PretendDuo
from .test_build import quiet, stands

STEADY = Luck(mm=1.0, misses=0.0, drops=0.0, nudges=0.0)


@pytest.fixture(scope="module")
def drawn(config):
    """The tower's drawing, on a desk with nothing but one far log on it."""
    return jenga.drawing(Desk((log("far", -150, -60, 0),), wheel()), config)


def standing(goal, *, more=(), **moved) -> Desk:
    """That tower, built by somebody very exact; moved = place -> how many mm its log is off to the right; None = it isn't there."""
    logs = []
    for p in goal:
        by = moved.get(p.name.replace(" ", "_"), 0.0)
        if by is not None:
            logs.append(put(log(p.name, 0, 0), replace(p, x=p.x + by)))
    return Desk((*logs, *more), wheel())


def test_out_of_the_middle_and_laid_aside(config, drawn):
    duo, at = PretendDuo(standing(drawn), config, luck=STEADY), {p.name: p for p in drawn}
    caught = jenga.turn(duo)
    assert caught.ok and caught.moved == () and caught.thing == "middle"
    assert duo.left.held is None and duo.right.held is None and duo.left.folded and duo.right.folded
    far, _ = duo.pushes[0]
    assert far == pytest.approx(at["far wall"].x + jenga.PAST - at["middle"].x, abs=2.5), "until its middle stands over the far wall"
    desk = duo.truth()
    assert near(desk.find("cue"), at["cue"], mm=5, deg=6), "the cue is back in line for the next one"
    star = desk.find("middle")
    assert star.up == "edge" and star.foot == 0
    bare = Moves(desk.without("roof"), config)
    move = bare.carry("middle", at["middle"])
    assert move is not None and move.hand == "left", "from there the hand that builds can bring it back"


def test_putting_it_back_takes_a_few_moves(config, drawn):
    """Roof off, middle in, roof on; and one or two more when the caught log has to be taken twice."""
    duo = PretendDuo(standing(drawn), config, luck=STEADY)
    said = []
    caught = jenga.perform(duo, turns=1, say=said.append)
    assert [c.ok for c in caught] == [True] and stands(duo, drawn, mm=8)
    assert 3 <= sum(s.lstrip()[:2] in ("1.", "2.", "3.", "4.", "5.", "6.") for s in said) <= 5, said


def test_a_tower_that_stands_beside_its_drawing_is_nobody_elses(config):
    """After a turn all of it stands 8 mm nearer, and what came out lies apart. Drawn anew it would be somewhere else, and this one a stack."""
    goal = jenga.drawing(Desk((log("far", 0, -230, 0),), wheel()), config)
    x = goal[0].x + 200
    desk = standing(goal, middle=None)
    duo = PretendDuo(Desk((*(replace(t, z=t.z + 8.0) for t in desk.things), log("middle", x, -60, 20, "edge"), log("other", x, -130, 60, "edge")), wheel()), config, luck=STEADY)
    there = jenga._stand_it_up(duo, duo.look(), False, quiet, was=goal)
    assert stands(duo, there, mm=8) and stands(duo, [replace(p, z=p.z + 8.0) for p in goal], mm=12)


def test_a_tower_that_is_not_as_it_should_be_is_left_alone(config, drawn):
    for desk, words in ((standing(drawn, roof=None), "'roof' is missing"),
                        (standing(drawn, middle=-5.0, near_wall=2.0, far_wall=2.0, back=2.0, front=2.0, roof=2.0), "of the far wall under its end|'middle' is"),
                        (standing(drawn, more=[log("odd", drawn[5].x, drawn[5].z, 0, "flat", 65)]), "odd lies on the roof"),
                        (standing(drawn, front=12.0), "'front' is 12 mm off")):
        duo = PretendDuo(desk, config, luck=Luck(eyes=0.0))
        with pytest.raises(NotSeen, match=words):
            jenga.turn(duo)
        assert duo.clock == 0 and not duo.pushes, "nothing has moved"


def test_a_middle_one_that_lies_too_far_back_is_laid_anew(config, drawn):
    """By the tolerance of a build it is in its place. But pushed like this it would take the tower along."""
    duo = PretendDuo(standing(drawn, middle=-5.5, far_wall=2.5, more=[log("spare", -150, -60, 0, "edge")]), config, luck=STEADY)
    jenga.perform(duo, turns=1, say=quiet)
    assert duo.pushes and min(under for _, under in duo.pushes) >= 7.0 and "the push took the tower along" not in duo.events


def test_what_lies_beside_the_cue_is_laid_aside_first(config, drawn):
    """One end of it lies just where a finger has to come down that takes the cue."""
    cue = {p.name: p for p in drawn}["cue"]
    duo, said = PretendDuo(standing(drawn, more=[log("lost", cue.x - 26, cue.z - 56, 90)]), config, luck=STEADY), []
    caught = jenga.perform(duo, turns=1, say=said.append)
    assert caught[0].ok and any("first that has to go" in s for s in said) and stands(duo, drawn)
    lost = duo.truth().find("lost")
    assert abs(lost.z - cue.z) > 60 or abs(lost.x - cue.x) > 60


def test_where_the_left_hand_cannot_push_the_right_one_does(config):
    """A tray lies there for good, all over the left side. The left hand can't pick a cue up anywhere, but it can still catch over the tray."""
    tray = Solid("the tray", 0.0, -170.0, 0.0, 470.0, 280.0, 0.0, 20.0)
    desk = Desk(tuple(log(str(i), 300 + 30 * i, -250 + 12 * (i % 2), 90, "edge" if i < 5 else "flat") for i in range(7)), (tray,))
    goal = jenga.drawing(desk, config)
    at = {p.name: p for p in goal}
    assert check(goal, config) == [] and at["far wall"].x < at["middle"].x < at["near wall"].x < at["cue"].x
    duo = PretendDuo(Desk(standing(goal).things, (tray,)), config, luck=STEADY)
    assert jenga.turn(duo).ok and duo.pushes[0][0] < 0
    assert near(duo.truth().find("cue"), at["cue"], mm=5, deg=6)


def test_too_few_logs(config):
    duo = PretendDuo(Desk(tuple(log(str(i), -140 + 40 * i, -150, 90) for i in range(5)), wheel()), config)
    with pytest.raises(DuoError, match="the tower doesn't stand: nobody can fill"):
        jenga.perform(duo, say=quiet)


def test_from_the_pile_to_three_turns_with_clumsy_hands(config):
    """Nobody puts anything right in between: not the grab that closes on nothing, not the roof that is 4 mm off. How often a catch closes on
    nothing is a matter of luck here; the tower has to stand again either way."""
    duo, said = PretendDuo(same_pile_later(), config, seed=1), []
    caught = jenga.perform(duo, turns=3, say=said.append)
    assert len(caught) == 3 and any(c.ok for c in caught), said
    assert "the push took the tower along" not in duo.events
    assert stands(duo, jenga.drawing(duo.look(), config)), "ready for the next one"
    assert duo.left.folded and duo.right.folded
