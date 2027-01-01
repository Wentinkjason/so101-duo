"""The order of things, found by itself: small desks that are each about one difficulty, and one real pile."""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from duo.errors import OutOfReach
from duo.plan import handover
from duo.plan.claws import Memory
from duo.plan.moves import Moves, turns_over
from duo.plan.order import arrange, check, match
from duo.shows import house, jenga, tower
from duo.world import Desk, Kind, Place, Solid, Thing, corners, near, put

from .conftest import wheel
from .desks import log, place, real_pile, row, same_pile_later, shelf, tower_where_it_stood
from .replay import replay


@pytest.fixture(scope="module", autouse=True)
def warm(config):
    """Whatever has to be compiled is compiled before the clock runs."""
    arrange(row(2, 8), shelf(2), config)


def solved(desk, goal, config, *, think=2.0):
    """A whole plan, made in time and possible in the eyes of somebody else."""
    began = time.perf_counter()
    plan = arrange(desk, goal, config, think=think)
    assert time.perf_counter() - began < think + 0.3
    assert plan.whole, plan.stuck
    assert plan.seconds == pytest.approx(sum(m.seconds for m in plan.moves))
    after, done = replay(desk, plan.moves, config)
    if done == len(plan.moves):
        for p in goal:
            assert any(near(t, p, mm=6, deg=8, kind=config.kinds[p.kind]) for t in after.things), f"{p.name} is empty"
    return plan


def kinds(plan):
    return [m.kind for m in plan.moves]


# ------------------------------------------------------------------ the desks of docs/DESIGN.md, 9.5
def test_the_real_pile(config):
    desk = real_pile()
    plan = solved(desk, jenga.drawing(desk, config), config)
    assert len(plan.moves) <= 13 and plan.seconds < 75, "by hand it took a quarter of an hour"


def test_the_real_pile_with_the_tower_drawn_into_the_middle_of_it(config):
    plan = solved(real_pile(), tower_where_it_stood(), config)
    assert len(plan.moves) <= 13


def test_the_same_pile_as_it_was_left_by_hand(config):
    desk = same_pile_later()
    plan = solved(desk, jenga.drawing(desk, config), config)
    assert plan.seconds < 55 and kinds(plan).count("across") == 1, "four stand on edge already, one has to be turned"


def test_pinned_between_a_flat_one_and_a_wall(config):
    desk = Desk((log("flat", -82, -160, 90), log("pinned", -60, -160, 90, "edge"), log("wall", -43, -160, 90, "edge")), wheel())
    plan = solved(desk, [place("a", -120, -70, 0, "edge"), place("b", -30, -70, 0, "edge"), place("c", -10, -228)], config)
    assert plan.moves[0].kind in ("hook", "shove") and plan.moves[0].thing == "pinned" and plan.moves[0].look


def test_two_side_by_side(config):
    plan = solved(row(2, 8), shelf(2), config)
    assert kinds(plan) == ["shove", "carry", "carry"] or kinds(plan) == ["hook", "carry", "carry"]


def test_four_side_by_side(config):
    plan = solved(row(4, 4), shelf(4), config)
    assert kinds(plan).count("carry") == 4 and len(plan.moves) <= 7


def test_beside_something_fixed(config):
    """No room for a finger between it and the turning holder, so no hand can take it where it is."""
    plan = solved(Desk((log("1", 36.5, -165, 88, "edge"),), wheel()), shelf(1), config)
    assert kinds(plan) in (["hook", "carry"], ["shove", "carry"])


def test_one_on_another(config):
    desk = Desk((log("1", -60, -160, 10), log("2", -60, -160, 80, "flat", 15)), wheel())
    plan = solved(desk, [place("low", -60, -75, 90), place("high", -60, -75, 0, "flat", 15, ("low",))], config)
    assert [m.thing for m in plan.moves] == ["2", "1"], "never from under something"


def test_nothing_is_lifted_through_a_bridge(config):
    """A flat log between two walls, and one across the walls over it. There are 10 mm of air between the two, and it is in the way all the same."""
    desk = Desk((log("low", -60, -150, 90), log("w1", -100, -150, 90, "edge"), log("w2", -20, -150, 90, "edge"), log("bridge", -60, -150, 0, "edge", 25)), wheel())
    plan = solved(desk, [place("there", -60, -60, 0)], config)
    assert [m.thing for m in plan.moves][-2:] == ["bridge", "low"] or plan.moves[-1].thing != "low"


def test_a_wall_that_tips_onto_its_neighbour(config):
    """Left open when this was designed: what holds it up is itself held by a flat one on its other side."""
    desk = Desk((log("tips", -38, -160, 90, "edge", tilt=14, tilt_to=180), log("pinned", -58, -160, 90, "edge"), log("flat", -79, -160, 90)), wheel())
    plan = solved(desk, [*shelf(2), place("c", -10, -228)], config)
    assert plan.moves[0].look, "nobody knows how it comes down"


# ------------------------------------------------------------------ what a plan promises
def test_what_stands_in_its_place_stays_there(config):
    desk = Desk((log("1", -118, -72, 93, "edge"), log("2", -75, -70, -90, "edge"), log("3", -60, -160, 0, "edge")), wheel())
    plan = solved(desk, shelf(3), config)
    assert [m.thing for m in plan.moves] == ["3"] and plan.fills == {"spot 1": "1", "spot 2": "2", "spot 3": "3"}
    assert arrange(desk, shelf(2), config).moves == ()


def test_the_same_desk_gives_the_same_plan(config):
    desk = same_pile_later()
    goal = jenga.drawing(desk, config)
    a, b = (arrange(desk, goal, config, think=1.0) for _ in range(2))
    assert a.moves == b.moves and a.fills == b.fills
    mixed = replace(desk, things=desk.things[::-1])
    assert arrange(mixed, goal, config, think=1.0).seconds == pytest.approx(a.seconds, rel=0.1)


def test_what_goes_on_top_is_aimed_at_what_is_below(config):
    """Both walls stand 4 mm to the right of the drawing. What lies on them goes 4 mm to the right as well."""
    walls = [place("w1", -93, -90, 90, "edge"), place("w2", -27, -90, 90, "edge")]
    desk = Desk((log("1", -89, -90, 90, "edge"), log("2", -23, -90, 90, "edge"), log("3", -60, -170, 0, "edge")), wheel())
    plan = solved(desk, [*walls, place("across", -60, -90, 0, "edge", 25, ("w1", "w2"))], config)
    assert plan.moves[0].to.x == pytest.approx(-56) and plan.moves[0].to.name == "across"


def test_nothing_is_parked_where_a_later_move_needs_room(config):
    """Every move of a plan is checked with everything that was parked before it in place; here with room for a hand beside it."""
    desk = Desk((log("1", -60, -150, 0, "edge"), log("2", -60, -150, 90, "flat", 25), log("3", -60, -185, 0, "edge"), log("4", -95, -115, 45)), wheel())
    goal = [place("a", -60, -150, 90, "edge"), place("b", -20, -150, 90, "edge")]
    plan = solved(desk, goal, config)
    now = desk
    for i, move in enumerate(plan.moves):
        now = now.moved(move.thing, move.to)
        if move.kind == "park":
            for later in plan.moves[i + 1:]:
                assert math.hypot(later.to.x - move.to.x, later.to.z - move.to.z) > 30 or later.thing == move.thing


def test_a_cube_is_not_carried_to_and_fro(config):
    """It lay so that no one hold fits at both ends, and was laid down elsewhere to be taken another way. But a cube looks the same when it is
    turned by a quarter, and the eyes then called it turned the way it had been before: twenty times over."""
    under, it = Thing("cube", "under", 20.7, -72.6, 2.826), Thing("small", "it", -102.5, -95.0, 0.292)
    goal = [Place(20.7, -72.6, 2.826, 0.0, "flat", "cube", "below"), Place(20.7, -72.6, 2.826, 40.0, "flat", "small", "there", ("below",))]
    desk, moved = Desk((it, under)), 0
    while (plan := arrange(desk, goal, config)).moves:
        to, moved = plan.moves[0].to, moved + 1
        desk = desk.moved("it", replace(to, yaw=(to.yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4))      # as the eyes would say it
        assert moved < 4
    assert plan.whole or "'there'" in plan.stuck


def on_a_table(config, *outline):
    """The same arms on another table, with nothing fixed on it."""
    return replace(config, desk=replace(config.desk, outline=outline, fixed=(), places={}))


def hangs_over(thing, config) -> bool:
    """By every corner and every side of a desk without dents, the slow way."""
    edge, inside = config.desk.outline, []
    for x, z in corners(config.kinds[thing.kind], thing):
        turns = [(bx - ax) * (z - az) - (bz - az) * (x - ax) for (ax, az), (bx, bz) in zip(edge, edge[1:] + edge[:1])]
        inside.append(all(t >= 0 for t in turns) or all(t <= 0 for t in turns))
    return not all(inside)


def test_nothing_is_pushed_over_the_edge_of_the_desk(config):
    """Three on edge with no room for a finger, 4 cm from the end of a small table. The first thought was to push one outward."""
    small = on_a_table(config, (-150.0, -300.0), (440.0, -300.0), (440.0, 100.0), (-150.0, 100.0))
    desk = Desk(tuple(log(str(i + 1), 398.5, -81.5 + 23.5 * i, 23, "edge") for i in range(3)))
    plan = arrange(desk, [place(f"spot {i}", 240 + 45 * i, -170, 90, "edge") for i in range(3)], small)
    assert plan.whole
    now = Moves(desk, small)
    assert all(not hangs_over(put(desk.find(m.thing), m.to), small) for m in plan.moves)
    for t in desk.things:
        assert all(not hangs_over(put(t, m.to), small) for m in now.hooks(t.name) + now.shoves(t.name))
    at_the_edge = Desk((log("1", 430, -60, 90, "edge"),))
    assert Moves(at_the_edge, small).shoves("1"), "it can still be pushed along there, and inward"


def test_a_place_over_the_edge_is_no_place(config):
    """`check` says so, `arrange` says so, and nobody hands a log across to there."""
    there = place("there", -236, -30, 90, "edge")                              # the desk ends at x = -225
    bare = on_a_table(config, *config.desk.outline)
    assert check([there], bare) == ["'there' would stand over the edge of the desk"]
    plan = arrange(Desk((log("1", 230, -120, 15),)), [there], bare, think=0.5)
    assert not plan.whole and plan.moves == () and "the edge of the desk is in the way" in plan.stuck
    with pytest.raises(OutOfReach, match="over the edge"):
        handover.find(Desk((log("1", 230, -120, 15),)), "1", there, bare, {name: arm.home for name, arm in bare.arms.items()})


def test_nothing_is_parked_over_a_corner_that_is_cut_off(config):
    cut = on_a_table(config, (-225.0, 150.0), (-225.0, -100.0), (-50.0, -260.0), (668.0, -260.0), (668.0, 150.0))
    spots = Memory(cut).parking("log", "flat", "left", 3.0)
    assert len(spots) > 300
    assert not any(hangs_over(Place(x, z, yaw), cut) for x, z, yaw in spots)


@pytest.mark.parametrize("size", [(56.0, 28.0, 14.0), (60.0, 30.0, 15.0), (70.0, 25.0, 15.0), (75.0, 25.0, 15.0), (90.0, 25.0, 15.0)])
def test_a_shorter_block_goes_across_as_well(config, size):
    """Two claws fit on 56 mm. What a plan took for the taker's hold was at home on a log of 75, and nothing under 71 was ever passed."""
    bare = on_a_table(replace(config, kinds={"log": Kind("log", size)}), *config.desk.outline)
    desk, there = Desk((log("1", 230, -170, 23),)), place("there", 60, -180, 17, "edge")
    plan = arrange(desk, [there], bare, think=0.5)
    assert plan.whole and kinds(plan) == ["across"]
    assert handover.find(desk, "1", there, bare, {name: arm.home for name, arm in bare.arms.items()}).giver == plan.moves[0].hand
    assert not turns_over(Kind("log", (55.0, 25.0, 15.0)), "flat", "edge")


def test_what_nobody_is_sure_of_is_gone_round(config):
    desk = Desk((log("1", -60, -160, 90, "edge"), log("2", -37, -160, 90, "edge", sure=0.3)), wheel())
    plan = solved(desk, shelf(1), config)
    assert all(m.thing != "2" for m in plan.moves)
    alone = arrange(Desk((desk.things[1],), wheel()), shelf(1), config)
    assert not alone.whole and alone.moves == ()


def test_a_hand_that_cannot_reach_hands_it_on(config):
    """A log in front of the right arm, a place in front of the left one."""
    plan = solved(Desk((log("1", 390, -120, 0),), wheel()), [place("there", -120, -100, 0)], config)
    assert kinds(plan)[-1] in ("across", "carry") and plan.moves[0].hand == "right"


# ------------------------------------------------------------------ and when it can't
def test_too_few_logs_is_said_plainly(config):
    plan = arrange(Desk((log("1", -60, -160, 0), log("2", -60, -100, 0)), wheel()), shelf(3), config)
    assert not plan.whole and "nobody can fill" in plan.stuck and "a log a hand can reach" in plan.stuck


def test_out_of_reach_is_said_plainly(config):
    plan = arrange(Desk((log("1", -60, -400, 0),), wheel()), [place("there", -60, -160, 0)], config)
    assert not plan.whole and plan.moves == () and "'there'" in plan.stuck


def test_a_place_that_is_taken_for_good_is_said_plainly(config):
    plan = arrange(Desk((log("1", -60, -160, 0),), wheel()), [place("there", 20, -230, 0)], config)
    assert not plan.whole and plan.moves == () and "the wheel is in the way" in plan.stuck


def test_too_close_to_something_fixed_is_said_plainly(config):
    """A log on edge in the notch between two crates. Nobody gets a finger in, and it can't be drawn out to either side."""
    crates = tuple(Solid(f"crate {i}", x, -190, 0, 100, 160, 0, 80) for i, x in enumerate((-119, 3)))
    plan = arrange(Desk((log("1", -58, -190, 90, "edge"),), crates), [place("there", -120, -60, 0, "edge")], config, think=0.5)
    assert not plan.whole and "get hold of 1 (1 lies too close to crate 0 and crate 1" in plan.stuck


def test_a_knot_is_said_plainly(config):
    """Seven flat ones shoulder to shoulder and end to end: no finger gets in anywhere but at the rim, and nothing may be pushed into anybody."""
    desk = Desk(tuple(log(str(i), -110 + 25.5 * (i % 4), -165 + 76 * (i // 4), 90) for i in range(8)), wheel())
    plan = arrange(desk, [place("there", 60, -220, 0, "end")], config)
    assert not plan.whole and plan.stuck


def test_an_upright_one_cannot_be_laid_down(config):
    plan = arrange(Desk((log("1", -60, -160, 0, "end"),), wheel()), [place("there", -60, -100, 0)], config)
    assert not plan.whole and "lying flat" in plan.stuck


# ------------------------------------------------------------------ drawings
def test_a_first_guess_takes_the_nearest_and_the_right_way_up(config):
    desk = Desk((log("far", -100, -200, 90, "edge"), log("flat", -75, -90, 90), log("near", -60, -130, 90, "edge")), wheel())
    assert match(desk, [place("there", -60, -70, 90, "edge")], config) == {"there": "near"}


def test_check_finds_what_is_wrong_with_a_drawing(config):
    good = [place("a", -60, -100, 0), place("b", -60, -100, 90, "flat", 15, ("a",))]
    assert check(good, config) == []
    assert "same place" in check([good[0], place("c", -50, -95, 0)], config)[0]
    assert "no such place" in check([place("b", -60, -100, 90, "flat", 15, ("x",))], config)[0]
    assert "doesn't say what it stands on" in check([place("b", -60, -100, 90, "flat", 15)], config)[0]
    assert "doesn't touch" in check([good[0], place("b", -60, -100, 90, "flat", 40, ("a",))], config)[0]
    assert "fall off" in check([good[0], place("b", -60, -70, 0, "flat", 15, ("a",))], config)[0]
    assert "no hand reaches" in check([place("a", -60, -400, 0)], config)[0]
    assert check([place(str(i), -140 + 45 * i, -120, 90, "edge") for i in range(4)], config) == []
    shut = [*(place(f"{i} {k}", -100 + 15.5 * i, -180 + 76 * k, 90, "edge") for i in range(4) for k in range(2))]
    assert "let go" in check(shut, config)[0]


def test_every_drawing_can_stand_and_can_be_built(config):
    desk = real_pile()
    for goal in (jenga.drawing(desk, config), house.drawing(desk, config), tower.crosswise(desk, config)):
        assert check(goal, config) == []


def test_the_jenga_tower_goes_where_both_hands_reach_it(config):
    """The place that had been worked out by hand, over several evenings, was (-37, -155)."""
    goal = {p.name: p for p in jenga.drawing(real_pile(), config)}
    assert goal["middle"].x == pytest.approx(-37, abs=8) and goal["near wall"].z == pytest.approx(-155, abs=8)
    assert goal["cue"].x < goal["near wall"].x < goal["roof"].x < goal["middle"].x < goal["far wall"].x


def test_a_drawing_is_laid_over_what_stands_already(config):
    """A tower with its roof off is mended where it is, and not built anew somewhere else."""
    desk = Desk((), wheel())
    goal = jenga.drawing(Desk((log("1", -150, -60, 0),), wheel()), config)
    stands = tuple(replace(put(log(p.name, 0, 0), p), name=p.name) for p in goal if p.name != "roof")
    desk = replace(desk, things=(*stands, log("loose", -150, -60, 0)))
    again = jenga.drawing(desk, config)
    assert np.allclose([(p.x, p.z) for p in again], [(p.x, p.z) for p in goal], atol=0.1)
    plan = solved(desk, again, config)
    assert [m.to.name for m in plan.moves] == ["roof"] and plan.moves[0].thing == "loose"
