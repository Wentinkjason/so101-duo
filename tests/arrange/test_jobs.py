"""What the commands answer, with pretend hands: is it done, and what is the last thing said?"""
from __future__ import annotations

import math
import os
import time
from dataclasses import replace

import pytest

from duo import jobs
from duo.errors import Bumped, ConfigError, DuoError, Missed
from duo.shows import house, jenga, tower
from duo.world import Desk, put

from .conftest import wheel
from .desks import log
from .pretend import Luck, PretendDuo
from .test_build import stands

STEADY = Luck(mm=1.0, misses=0.0, drops=0.0, nudges=0.0)


def ask(duo: PretendDuo, do: str, **more) -> tuple[bool, list[str]]:
    said: list[str] = []
    return jobs.do(duo, {"do": do, **more}, said.append), said


def built(goal, *without: str, more=()) -> Desk:
    """That drawing, as somebody very exact has built it, but for these places; `more` = what lies about."""
    there = [p for p in goal if p.name not in without]
    return Desk((*(put(log(f"log {n}", 0, 0), p) for n, p in enumerate(there, 1)), *more), wheel())


@pytest.mark.parametrize("show", (house, tower))
def test_what_stands_already_is_done(config, show):
    """The high part of it is no stack of somebody else's, to be gone round."""
    logs = Desk(tuple(log(str(k), -150 + 25 * k, -60, 90) for k in range(8)), wheel())
    goal = show.drawing(logs, config)
    duo = PretendDuo(built(goal), config, luck=STEADY)
    done, said = ask(duo, show.__name__.rpartition(".")[2])
    assert done and said[-1] == "It stands." and duo.clock == 0


@pytest.mark.parametrize("do", ("look", "house"))
def test_what_a_look_is_not_good_for_is_said(config, do):
    duo, doubt = PretendDuo(Desk((log("1", -60, -150, 0),), wheel()), config, luck=STEADY), "The light over the desk has a colour."
    look = duo.eyes.look

    def doubting(*how, **more):
        seen = look(*how, **more)
        seen.doubts = (doubt,)
        return seen

    duo.eyes.look = doubting
    assert ask(duo, do)[1].count(doubt) == 1


@pytest.fixture
def jenga_tower(config):
    """As it stands, and the one far log it was drawn beside."""
    far = log("far", -150, -60, 0)
    return built(jenga.drawing(Desk((far,), wheel()), config), more=[far])


def test_a_jenga_without_a_catch_is_not_done(config, jenga_tower):
    for misses, good in ((0.0, True), (1.0, False)):
        duo = PretendDuo(jenga_tower, config, luck=STEADY)
        push = duo.push_and_catch

        def pushing(*how, duo=duo, push=push, misses=misses, **more):
            duo.luck = replace(STEADY, misses=misses)
            try:
                return push(*how, **more)
            finally:
                duo.luck = STEADY

        duo.push_and_catch = pushing
        done, said = ask(duo, "jenga", turns=2)
        assert done == good and (good or "0 of 2 times" in said[-1]), said


def test_a_miss_or_a_touch_costs_one_turn_and_not_all_of_them(config, jenga_tower):
    """Somebody brushes the cue aside as the hand comes for it; or leans on an arm that holds it."""
    for wrong, held in ((Missed("the left jaws closed on nothing where cue should have been"), False), (Bumped("the left arm met something", "left", "lift"), True)):
        duo, pushes = PretendDuo(jenga_tower, config, luck=STEADY), []
        push = duo.push_and_catch

        def first_wrong(cue, star, *, duo=duo, push=push, pushes=pushes, wrong=wrong, held=held, **more):
            pushes.append(1)
            if len(pushes) > 1:
                return push(cue, star, **more)
            if held:
                duo.left.pick(cue)
            raise wrong

        duo.push_and_catch = first_wrong
        done, said = ask(duo, "jenga", turns=3)
        assert not done and len(pushes) == 3 and "2 of 3 times" in said[-1] and duo.left.folded and duo.right.folded and duo.left.held is None


def test_a_jenga_tower_is_not_drawn_into_a_house(config):
    """What stands in a stack is no building material, and no building site either; with `stacks` it may be used."""
    drawn = house.drawing(Desk(tuple(log(str(k), -150 + 25 * k, -60, 90) for k in range(7)), wheel()), config)
    duo = PretendDuo(built(drawn), config, luck=STEADY)
    with pytest.raises(DuoError, match="belong to a stack"):
        ask(duo, "jenga", turns=0)
    assert duo.clock == 0
    assert ask(duo, "jenga", turns=0, stacks=True)[0]


def test_a_word_that_is_no_kind_is_told_before_anything_is_looked_at(config):
    duo = PretendDuo(Desk((log("log 1", -60, -150, 20),), wheel()), config, luck=STEADY)
    duo.eyes.look = None
    for do, words in (("tidy", ["logs"]), ("tidy", ["log 1"]), ("tower", ["cubes", "slab"])):
        with pytest.raises(ConfigError, match=f"{words[0]}.*cube"):
            ask(duo, do, what=words)


def test_log_7_is_the_one_that_was_log_7_in_the_list(config, tmp_path):
    """Somebody has looked with another program, and that one counted from the other side. The eyes keep the names they are told."""
    config = replace(config, runs=tmp_path)
    duo = PretendDuo(Desk((log("log 1", -90, -150, 20), log("log 2", 20, -130, 90)), wheel()), config, luck=STEADY)
    listed = Desk((replace(duo.things[0], name="log 2"), replace(duo.things[1], name="log 1")), wheel(), kinds=tuple(config.kinds.values()))
    told, look = [], duo.eyes.look
    duo.eyes.look = lambda before=None, **how: told.append(before) or look(before, **how)
    listed.save(tmp_path / "look.json")
    ask(duo, "pass", what=["log 1"])
    assert {(t.name, round(t.x)) for t in told[0].things} == {("log 2", -90), ("log 1", 20)}
    duo.desk, old = Desk(), time.time() - 2 * jobs.AS_LISTED
    os.utime(tmp_path / "look.json", (old, old))
    told.clear()
    ask(duo, "pass", what=["log 1"])
    assert told[0].things == (), "that was too long ago"


def test_a_pass_says_that_it_belongs_to_a_stack(config):
    duo = PretendDuo(Desk((log("log 1", -90, -150, 20), log("log 2", 20, -130, 90, "flat", 60)), wheel()), config, luck=STEADY)
    done, said = ask(duo, "pass", what=["log 2"])
    assert not done and said == ["log 2 is left alone: log 2 belongs to a stack"] and duo.clock == 0


def tidied(duo: PretendDuo, *names: str) -> bool:
    """Do these lie straight now?"""
    return all(abs(math.sin(2 * duo.real(name).yaw)) < 0.2 for name in names)


CROOKED = (log("log 1", -120, -170, 35), log("log 2", -40, -150, 60, "edge"), log("log 3", 40, -120, 30))


def test_a_tidy_says_what_it_leaves(config):
    """Two of them no hand gets at. The desk is tidier then, and not tidy."""
    far = (log("log 4", 100, -420, 35), log("log 5", -190, -330, 20))
    duo = PretendDuo(Desk((CROOKED[0], *far), wheel()), config, luck=STEADY)
    done, said = ask(duo, "tidy")
    assert not done and tidied(duo, "log 1") and "log 4, no hand can pick it up" in said[-1] and "log 5" in said[-1]
    done, said = ask(PretendDuo(Desk(far, wheel()), config, luck=STEADY), "tidy")
    assert not done and "log 4" in said[-1]
    assert ask(PretendDuo(Desk((CROOKED[0], replace(far[0], yaw=0.0)), wheel()), config, luck=STEADY), "tidy")[0], "it is out of reach and lies well"


@pytest.mark.parametrize("off_the_desk", (True, False))
def test_a_log_that_is_taken_away_needs_no_row(config, off_the_desk):
    """And when it only lies out of reach now, the others are put in their rows all the same."""
    duo = PretendDuo(Desk(CROOKED, wheel()), config, luck=STEADY)
    place, taken = duo.left.place, []

    def and_one_is_taken(where):
        landed = place(where)
        if not taken:
            taken.append(next(t.name for t in reversed(duo.things) if not tidied(duo, t.name)))
            there = duo.real(taken[0])
            duo.things.remove(there)
            duo.things += [] if off_the_desk else [replace(there, x=420.0, z=-400.0)]
        return landed

    duo.left.place = and_one_is_taken
    done, said = ask(duo, "tidy")
    assert done == off_the_desk and taken and tidied(duo, *(t.name for t in duo.things if t.name not in taken)), said


def with_a_glued_one(config, *things, fixed=()) -> PretendDuo:
    """Log 2 won't come off the desk."""
    duo = PretendDuo(Desk(things, fixed), config, luck=STEADY)
    for hand in (duo.left, duo.right):
        def glued(thing, *, hold=None, pick=hand.pick):
            if thing.name == "log 2":
                raise Missed("the left jaws closed to 1 mm where log 2 should have been")
            return pick(thing, hold=hold)

        hand.pick = glued
    return duo


def test_a_place_that_lies_under_one_that_stays_is_drawn_anew(config):
    """Log 1 was to go where a part of log 2 lies, and that one won't come. So it goes somewhere else in the row."""
    duo = with_a_glued_one(config, *(log(f"log {k + 1}", -130 + 55 * k, -150 - 30 * (k % 2), 30 + 20 * k, "edge" if k % 2 else "flat") for k in range(5)))
    done, said = ask(duo, "tidy")
    assert not done and tidied(duo, "log 1", "log 3", "log 5") and any("log 2 wouldn't come" in s for s in said), said


def test_one_log_that_does_not_come_keeps_nobody_from_tidying_the_others(config):
    """It is glued to the desk. It is tried three times, and then left."""
    duo = with_a_glued_one(config, *CROOKED, fixed=wheel())
    done, said = ask(duo, "tidy")
    assert not done and tidied(duo, "log 1", "log 3") and any("log 2 wouldn't come" in s for s in said), said
    assert duo.real("log 1").up == duo.real("log 3").up == "flat", "nobody is turned over to take its place in the row"


def test_half_a_house_is_finished(config):
    """A stop came between the two halves of the roof. Two logs are left, and nothing that stands is touched."""
    goal = house.drawing(Desk(tuple(log(str(k), -150 + 25 * k, -60, 90) for k in range(7)), wheel()), config)
    at = {p.name: p for p in goal}["left wall"]
    duo = PretendDuo(built(goal, "right roof", "ridge", more=[log("log 8", at.x - 50, at.z + 60, 20), log("log 9", at.x - 60, at.z - 10, 70)]), config, luck=STEADY)
    done, said = ask(duo, "house")
    assert done and stands(duo, goal) and not any(f"log {n}" in s for n in range(1, 6) for s in said), said
