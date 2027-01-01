"""What of a look may be believed, and what is left alone: stacks, blocks in the holder, heights the eyes have guessed."""
from __future__ import annotations

from dataclasses import replace

import pytest

from duo.build import build
from duo.plan.order import arrange
from duo.shows import jenga, tidy, tower
from duo.trust import Trust, first_look
from duo.world import Desk, Place, Solid, Thing

from .desks import log, place, same_pile_later
from .pretend import Luck, PretendDuo
from .test_build import STEADY, quiet, stands

HOLDER = Solid("wheel", 147.6, -173.6, 0.0, 205.0, 205.0, 0.0, 29.8, True)
"""the turning holder as the eyes report it: one round thing, as high as the walls of its pockets"""


def stack(name: str, x: float, z: float, logs: int) -> list[Thing]:
    """Flat logs on top of each other. The eyes only see the top one."""
    return [log(name, x, z, 30, "flat", 15.0 * (logs - 1))]


def test_a_stack_is_gone_round(config):
    desk = Desk((*stack("top", -60, -170, 8), log("1", -60, -90, 0), log("2", -140, -90, 90)), (HOLDER,))
    trust = Trust(config)
    seen = trust.of(desk)
    assert {t.name for t in seen.things} == {"1", "2"} and "top belongs to a stack" in trust.words()
    column = seen.fixed[-1]
    assert column.foot == 0 and column.high == 120 and column.long == 75 + 40, "from the desk up, with room round it"
    for goal in (tower.crosswise(seen, config), tidy.drawing(seen, config)):
        plan = arrange(seen, goal, config, think=0.5)
        assert plan.whole and all(m.thing != "top" for m in plan.moves)


def test_once_a_stack_always_a_stack(config):
    """The next look says that it lies on the desk. It doesn't."""
    trust = Trust(config)
    trust.of(Desk(tuple(stack("top", -60, -170, 8))))
    low = Desk((log("top", -61, -169, 30),))
    assert trust.of(low).things == () and len(trust.of(low).fixed) == len(trust.of(Desk()).fixed)
    other_name = Desk((log("log 7", -61, -169, 30),))
    assert trust.of(other_name).things == ()


def test_a_job_may_ask_for_what_is_in_a_stack(config):
    desk = Desk((log("under", -60, -150, 0, "edge"), log("top", -60, -150, 90, "edge", 25), log("roof", -60, -150, 0, "flat", 50)))
    assert Trust(config).of(desk).things == () and len(Trust(config, stacks=True).of(desk).things) == 3
    duo = PretendDuo(desk, config, luck=STEADY)
    goal = [place("a", -140, -90, 0)]
    left = build(duo, goal, say=quiet)
    assert not left.finished and "belong to a stack" in left.why and duo.clock == 0
    taken = build(duo, goal, say=quiet, stacks=True)
    assert taken.finished and [d.move.thing for d in taken.moves] == ["roof"]


def test_one_look_that_is_wrong_makes_no_stack(config):
    """A log on the desk, and one look in three has it 75 mm up. And the top of a real stack, which one look in three has on the desk."""
    desk = Desk((log("1", -60, -150, 0), log("top", -140, -110, 90, "flat", 105)))
    for wrong in range(3):
        duo = PretendDuo(desk, config, luck=STEADY)
        look, n = duo.eyes.look, iter(range(9))

        def odd(before=None, *, look=look, n=n, wrong=wrong, **how):
            seen = look(None, **how)
            if next(n) == wrong:
                seen.desk = replace(seen.desk, things=tuple(replace(t, foot=75.0 if t.name == "1" and wrong else 0.0) for t in seen.desk.things))
            return seen

        duo.eyes.look = odd
        seen = Trust(config).of(first_look(duo))
        assert [(t.name, t.foot) for t in seen.things] == [("1", 0)] and seen.fixed[-1].name == "the stack with top"


def test_what_stands_in_the_drawing_is_no_stack(config):
    """The roof of a jenga tower is 50 mm up. Somebody has put a log on top of it: that one has to go, and the tower stays."""
    goal = jenga.drawing(Desk((log("far", -150, -60, 0),), (HOLDER,)), config)
    there = [replace(log(p.name, 0, 0), x=p.x, z=p.z, yaw=p.yaw, foot=p.foot, up=p.up) for p in goal]
    odd = log("odd", goal[5].x, goal[5].z, 0, "flat", 65)
    seen = Trust(config, goal).of(Desk((*there, odd), (HOLDER,)))
    assert len(seen.things) == len(there) + 1
    assert len(Trust(config).of(Desk((*there, odd), (HOLDER,))).things) == 1, "without the drawing only the cue isn't part of it"


def test_what_our_own_hands_have_built_is_no_stack(config):
    """Somebody has nudged it, so it stands where no drawing has it. All the same it isn't somebody else's."""
    tower = Desk((log("1", -93, -170, 90, "edge"), log("2", -39, -170, 90, "edge"), log("3", -66, -170, 0, "edge", 25), log("4", -66, -170, 90, "flat", 50)))
    nudged = replace(tower, things=tuple(replace(t, x=t.x + 14) for t in tower.things))
    trust = Trust(config)
    trust.laid("3", place("", -66, -170, 0, "edge", 25))
    assert len(trust.of(nudged).things) == 4 and not trust.words()
    assert Trust(config).of(nudged).things == ()


def test_the_one_two_stories_below_is_not_the_one_that_was_asked_about(config):
    """In a tower it lies in the same place and is turned the same way, and the eyes know it by its name."""
    low, across, high = log("low", -60, -150, 0), log("across", -60, -150, 90, "flat", 15), log("high", -60, -150, 0, "flat", 30)
    trust = Trust(config)
    trust.of(Desk((low, across, high)))
    assert trust.told(("high",), Desk((low, across, high))) == {"high": 30}
    assert trust.told(("high",), Desk((low, across, replace(high, name="log 9")))) == {"high": 30}, "a new name, because nobody has told them"


def test_blocks_in_the_holder_stay_there(config):
    cube, slab = Thing("cube", "cube 1", 180.0, -114.0, 0.3, 13.0), Thing("slab", "slab 1", 81.0, -174.0, 0.0, 13.0)
    loose = Thing("cube", "cube 2", -60.0, -120.0, 0.0)
    seen = Trust(config).of(Desk((cube, slab, loose, log("1", -100, -170), log("2", -20, -170), log("3", -60, -70), log("4", -130, -100)), (HOLDER,)))
    assert [t.name for t in seen.things if t.sure >= 0.5] == ["cube 2", "1", "2", "3", "4"]
    assert {p.kind for p in tower.drawing(seen, config)} == {"log"}, "one block is no tower, so it is built of logs"


def test_a_guessed_height_needs_two_looks_that_agree(config):
    """The eyes say 25; the second time, not told that, 25 again. Or they say 25, then 0, then 15 and 15."""
    def says(foot: float) -> Desk:
        return Desk((log("log 9", -61, -150, 0, "flat", foot),))

    def new() -> Trust:
        trust = Trust(config)
        trust.of(Desk((t, log("2", 40, -150))))
        return trust

    t = log("1", -60, -150, 0, "flat", 25)
    trust = new()
    assert trust.unclear(t) == ("1",) and trust.unclear(log("2", 40, -150)) == (), "what lies on the desk lies on the desk"
    assert trust.told(("1",), says(24)) == {"1": 24} and trust.unclear(t) == ()
    trust = new()
    assert [trust.told(("1",), says(high)) for high in (0, 15, 16)] == [None, None, {"1": 16}]
    assert trust.unclear(t) and not trust.unclear(replace(t, foot=16.0)), "two against one"
    trust = new()
    trust.told(("1",), says(25))
    trust.missed(t)                               # a hand was there, and closed on nothing: that can happen
    assert trust.unclear(t) and trust.told(("1",), says(25)) == {"1": 25}
    trust.missed(t)                               # but not twice
    assert trust.of(Desk((t,))).things[0].sure < 0.5 and "how high 1 lies" in trust.words()
    assert trust.of(Desk((replace(t, foot=15.0),))).things[0].sure == 1.0, "another height, another chance"


def test_what_the_eyes_only_guess_themselves_is_gone_round(config):
    """The top of a tower looks like a log that lies a little higher than another one does, and the eyes can say that twice."""
    def guessed(name: str, x: float, foot: float) -> Thing:
        return replace(log(name, x, -150, 90, "flat", foot), foot_sure=0.6)

    low, top, over, held, under = guessed("low", -150, 0), guessed("top", -100, 30), guessed("over", -50, 15), guessed("held", 0, 25), log("under", 0, -150, 0, "edge")
    trust = Trust(config)
    sure = {t.name: t.sure >= 0.5 for t in trust.of(Desk((low, top, over, held, under))).things}
    assert sure == {"low": False, "top": False, "over": True, "held": True, "under": True}
    assert "how high low, top lie" in trust.words() and trust.unclear(over) == ("over",), "the others are looked at once more, as ever"
    trust.laid("top", place("", -100, -150, 90, "flat", 30))
    assert trust.of(Desk((top,))).things[0].sure == 1.0 and not trust.words(), "where our own hand has laid it"


def test_two_logs_cannot_be_in_the_same_place(config):
    """Both are said to lie on the desk, one across the other. One of them is higher, and nobody knows which, however often that is said."""
    trust, desk = Trust(config), Desk((log("1", -60, -150, 0), log("2", -60, -150, 90), log("3", 40, -150, 90)))
    assert [trust.unclear(t) for t in trust.of(desk).things] == [("1", "2"), ("1", "2"), ()]
    assert trust.told(("1", "2"), desk) is None and trust.told(("1", "2"), desk) is None
    right = replace(desk, things=(desk.things[0], replace(desk.things[1], foot=15.0), desk.things[2]))
    assert trust.told(("1", "2"), right) is None and trust.told(("1", "2"), right) == {"1": 0, "2": 15}
    assert [trust.unclear(t) for t in trust.of(right).things] == [(), (), ()]


def test_our_own_hands_know_how_high_they_have_laid_something(config):
    trust = Trust(config)
    trust.laid("1", Place(-60.0, -150.0, 0.0, 25.0, "edge"))
    assert trust.of(Desk((log("1", -62, -149, 0, "edge", 0),))).things[0].foot == 25, "the eyes say it is on the desk, and they are guessing"
    assert trust.of(Desk((log("1", -40, -149, 0, "edge", 0),))).things[0].foot == 0, "but it isn't where it was laid"
    assert trust.of(Desk((log("1", -62, -149, 0, "flat", 0),))).things[0].foot == 0, "but it has fallen over"


def test_no_grab_without_it(config):
    """Two logs lie on others, and the eyes have three in four of their heights wrong. Nobody goes there before two looks have said the same,
    one of them without having been told."""
    desk = Desk((log("1", -60, -160, 0, "edge"), log("2", -60, -160, 90, "flat", 25), log("3", -140, -110, 0), log("4", -140, -110, 90, "flat", 15)))
    goal, finished = [place("a", -30, -70, 90), place("b", 20, -100, 90)], 0
    for seed in range(6):
        duo, said = PretendDuo(desk, config, luck=Luck(mm=1, misses=0, drops=0, nudges=0, wrong_heights=0.75), seed=seed), []
        look, pick = duo.eyes.look, duo.left.pick

        def listen(before=None, *, look=look, said=said, **how):
            told = {t.name for t in before.things} if before else set()
            seen = look(before, **how)
            said += [(t.name, t.foot, t.name in told) for t in seen.desk.things]
            return seen

        def check(thing, *, pick=pick, said=said, **how):
            same = [told for name, foot, told in said if name == thing.name and abs(foot - thing.foot) < 4]
            assert thing.foot < 1 or len(same) >= 2 and not all(same)
            return pick(thing, **how)

        duo.eyes.look, duo.left.pick = listen, check
        report = build(duo, goal, say=quiet)
        assert report.finished or report.why
        finished += report.finished and stands(duo, goal)
    assert finished >= 3


@pytest.mark.parametrize("seed", (1, 2))
def test_the_real_pile_when_every_second_height_is_wrong(config, seed):
    """(With some seeds two grabs in a row miss a log by bad luck. Then nobody believes its height any more, and what lies under it stays there.)"""
    duo = PretendDuo(same_pile_later(), config, luck=Luck(wrong_heights=0.5), seed=seed)
    goal = jenga.drawing(Trust(config).of(duo.look()), config)
    report = build(duo, goal, say=quiet)
    assert report.finished and stands(duo, goal), report.why
