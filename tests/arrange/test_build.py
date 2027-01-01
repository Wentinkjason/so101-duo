"""The closed loop: one move, a look, think again. With hands that are 3 mm off and miss one grab in ten (pretend.py)."""
from __future__ import annotations

import math
import multiprocessing
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import duo.build as building
from duo.build import build, surprises
from duo.errors import Bumped, Missed, NotSafe, NoWay, Stopped
from duo.plan.moves import Keep, Moves
from duo.plan.order import arrange
from duo.shows import house, jenga, tower
from duo.trust import Trust
from duo.world import Desk, Place, Solid, near

from .conftest import in_a_hurry, read_config, wheel
from .desks import heaps, log, place, real_pile, row, shelf
from .pretend import Luck, PretendDuo
from .replay import carried

STEADY = Luck(mm=1.5, misses=0.0, drops=0.0, nudges=0.0)
WORKERS = 4


def quiet(_: str) -> None:
    pass


def stands(duo: PretendDuo, goal, mm: float = 14.0) -> bool:
    """Really: every place filled, and none of it in the air."""
    config = duo.config
    filled = [next((t for t in duo.things if near(t, p, mm=mm, deg=14, kind=config.kinds[p.kind])), None) for p in goal]
    return all(t is not None and carried(config, t, [o for o in duo.things if o.name != t.name], 0.0) for t in filled)


# ------------------------------------------------------------------ one thing at a time
def test_dry_moves_nothing(config):
    duo, said = PretendDuo(row(2, 8), config, luck=STEADY), []
    before = duo.truth()
    report = build(duo, shelf(2), dry=True, say=said.append)
    assert duo.truth() == before and duo.clock == 0 and not duo.was_ready and report.moves == ()
    assert len(said) == 5 and said[0].startswith("1. left hand") and "(then look again)" in said[0] and "s of arm time" in said[3]
    assert (config.runs / "plan.png").stat().st_size > 5000


def test_a_steady_hand_needs_no_second_plan_but_after_a_push(config):
    duo = PretendDuo(row(2, 8), config, luck=STEADY, seed=4)
    report = build(duo, shelf(2), say=quiet)
    assert report.finished and stands(duo, shelf(2)) and duo.was_ready and [d.move.kind for d in report.moves][1:] == ["carry", "carry"]
    assert duo.left.folded and duo.right.folded and report.why == ""
    assert report.arm_seconds == pytest.approx(duo.clock, abs=3.5) and all(d.ok for d in report.moves)


def test_nothing_to_do(config):
    duo = PretendDuo(Desk((log("1", -120, -70, 90, "edge"),), wheel()), config, luck=STEADY)
    report = build(duo, shelf(1), say=quiet)
    assert report.finished and report.moves == () and not duo.was_ready, "nobody has to wake up for that"


def test_what_cannot_be_done_is_not_begun(config):
    duo, said = PretendDuo(row(2, 30), config, luck=STEADY), []
    report = build(duo, shelf(3), say=said.append)
    assert not report.finished and report.moves == () and "nobody can fill" in report.why and said == [f"I give up: {report.why}"]


def test_the_same_thing_three_times_wrong_is_the_end(config):
    """A log that is glued to the desk."""
    duo = PretendDuo(row(1, 30), config, luck=replace(STEADY, misses=1.0))
    report = build(duo, shelf(1), say=quiet)
    assert not report.finished and len(report.moves) == 3 and "tried 3 times" in report.why and "closed to 1 mm" in report.why
    assert duo.left.folded
    holds = {(d.move.hand, d.move.hold.along, d.move.hold.side) for d in report.moves}
    assert len(holds) == 3, "every time it is held another way"


def test_a_hand_that_still_holds_it_puts_it_down(config):
    """It bumps into something on the way, and the block is still in the jaws."""
    duo = PretendDuo(row(1, 30), config, luck=STEADY)
    place_, calls = duo.left.place, []

    def bumps(where):
        calls.append(where)
        if len(calls) == 1:
            raise Bumped("the left arm met something with its elbow on the way with 1, and holds it", "left", "elbow")
        return place_(where)

    duo.left.place = bumps
    report = build(duo, shelf(1), say=quiet)
    assert report.finished and duo.left.held is None and len(calls) == 2 and not report.moves[0].ok


def test_what_can_be_put_down_nowhere_is_put_down_somewhere(config):
    """Neither where it was to go nor where it came from: the hand can't go on with it in its jaws."""
    duo = PretendDuo(row(1, 30), config, luck=STEADY)
    place_, calls = duo.left.place, []

    def refuses(where):
        calls.append(where)
        if len(calls) <= 3:
            raise NoWay("the left hand has no clear way")
        return place_(where)

    duo.left.place = refuses
    report = build(duo, shelf(1), say=quiet)
    assert report.finished and stands(duo, shelf(1)) and duo.left.held is None and not report.moves[0].ok and report.moves[-1].ok


def test_a_ride_that_the_loop_refuses_is_flown_another_way(config):
    """It says so with a ValueError, and before anything has moved. While something does fly nobody may go on as if nothing were."""
    duo = PretendDuo(row(1, 30), config, luck=STEADY)
    pick, holds = duo.left.pick, []

    def refused_once(thing, *, hold=None):
        holds.append(hold)
        if len(holds) == 1:
            raise ValueError("this ride takes the left arm's wrist out of its range")
        return pick(thing, hold=hold)

    duo.left.pick = refused_once
    report = build(duo, shelf(1), say=quiet)
    assert report.finished and "out of its range" in report.moves[0].why and holds[0] != holds[1]
    duo = PretendDuo(row(1, 30), config, luck=STEADY)
    duo.left.pick = refused_once
    duo.body.state = lambda: SimpleNamespace(t=0.0, flying={"left": "reach", "right": ""})
    holds.clear()
    with pytest.raises(ValueError, match="out of its range"):
        build(duo, shelf(1), say=quiet)


def test_what_no_hand_can_fly_is_not_begun(config, monkeypatch):
    """Half of all holds have no clear way, and the plan doesn't know: another one is taken at once. Log 1 can't be flown at all, and another log
    will do as well. When there is no other one, that is the end, and no arm has moved."""
    good = lambda moves, move: move.thing != "1" and move.hold.side > 0 and move.hold.along <= 0
    nobody_flies(monkeypatch, lambda move: "" if good(None, move) else "leave")
    duo = PretendDuo(row(2, 30), config, luck=STEADY)
    report = build(duo, shelf(1), say=quiet)
    assert report.finished and stands(duo, shelf(1)) and len(report.moves) == 1 and good(None, report.moves[0].move)
    duo = PretendDuo(row(1, 30), config, luck=STEADY)
    report = build(duo, shelf(1), say=quiet)
    assert not report.finished and "neither hand finds a clear way" in report.why and report.moves == () and duo.clock == 0


def nobody_flies(monkeypatch, barred) -> None:
    """The long look, as if the desk were full of bottles. barred(move) -> "take" = no hand gets to that block, "leave" = none gets there with it"""
    def refused(moves, move):
        t, no = moves.desk.find(move.thing), move.hold is not None and barred(move)
        lies = Place(t.x, t.z, t.yaw, t.foot, t.up, t.kind)
        return replace(move, seconds=math.inf, to=lies if no == "take" else move.to) if no else None

    monkeypatch.setattr(Moves, "refused", refused, raising=False)
    monkeypatch.setattr(Moves, "route_ok", lambda moves, move: refused(moves, move) is None)


def test_a_log_is_not_carried_to_and_fro(config, monkeypatch):
    """No hand gets it to its place from anywhere, and every other spot on the desk is free. Somebody else who would do gets the place; else that is
    the end, before a single hand has moved."""
    nobody_flies(monkeypatch, lambda move: "leave" if move.thing == "1" and move.to.name else "")
    duo, goal = PretendDuo(Desk((log("1", -60, -160, 90, "edge"),), wheel()), config, luck=STEADY), [place("there", -120, -70, 0, "edge")]
    report = build(duo, goal, say=quiet)
    assert not report.finished and report.moves == () and "nobody can fill 'there'" in report.why, report.why
    duo = PretendDuo(row(2, 40), config, luck=STEADY)
    report = build(duo, goal, say=quiet)
    assert report.finished and "2" in [d.move.thing for d in report.moves] and len(report.moves) < 4


def test_who_cannot_be_taken_is_not_planned_to_go_elsewhere(config, monkeypatch):
    """He lies where the other one is to go, and no hand gets down to him. That has nothing to do with where he was to be put, so nobody tries one
    spot after the other: he is pushed."""
    nobody_flies(monkeypatch, lambda move: "take" if move.thing == "1" else "")
    duo = PretendDuo(Desk((log("1", -120, -90, 90), log("2", -40, -160, 90, "edge")), wheel()), config, luck=STEADY)
    report = build(duo, [place("there", -120, -90, 90, "edge")], say=quiet)
    assert report.finished and report.plans < 6 and any(d.move.kind in ("hook", "shove") for d in report.moves), report.why


def test_half_a_building_that_is_pushed_along_is_finished_where_it_stands(config):
    """Somebody brushes against it while the hand fetches the next log: 18 mm, and nothing has fallen."""
    duo, said, pushed = PretendDuo(Desk((*row(2, 39, x=-90, z=-110).things, log("3", -150, -170, 0), log("4", -60, -190, 0), log("5", 20, -100, 60)), wheel()), config,
                                   luck=STEADY), [], []
    goal = [place("west", -93, -110, 90, "edge"), place("east", -39, -110, 90, "edge"), place("front", -66, -88, 0, "flat", 25, ("west", "east")),
            place("back", -66, -134, 0, "flat", 25, ("west", "east")), place("top", -66, -110, 90, "flat", 40, ("front", "back"))]
    for hand in (duo.left, duo.right):
        def pick(thing, *, hold=None, really=hand.pick):
            held = really(thing, hold=hold)
            on = [t for t in duo.things if any(near(t, p, mm=8, deg=8, kind=config.kinds["log"]) for p in goal)]
            if len(on) == 4 and not pushed:
                pushed.extend(t.name for t in on)
                duo.things = [replace(t, x=t.x + 18.0) if t in on else t for t in duo.things]
            return held
        hand.pick = pick
    report = build(duo, goal, say=said.append)
    there = [replace(p, x=p.x + 18.0) for p in goal]
    assert pushed and report.finished and stands(duo, there, mm=8) and any("all of it stands" in s for s in said), (report.why, said)
    assert len(report.moves) <= 5, "nothing is taken down"


def test_out_of_the_way_is_in_many_places(config):
    """Where no hand gets it to one of them, the next plan takes another one."""
    desk = row(1, 30)
    keep = Keep(desk, [], config, Moves(desk, config).memory)
    first = Moves(desk, config).parks("1", keep, 1)[0]
    other = Moves(desk, config, wary=[first]).parks("1", keep, 1)[0]
    assert math.hypot(other.to.x - first.to.x, other.to.z - first.to.z) >= 20.0


def test_a_push_that_moves_nothing_is_no_success(config):
    """The log stands close beside the next one and has to be pushed out. It weighs a ton, and nobody feels it."""
    duo = PretendDuo(row(2, 8), config, luck=STEADY)
    for hand in (duo.left, duo.right):
        hand.shove = hand.hook = lambda thing, how: thing
    report = build(duo, shelf(2), say=quiet)
    assert not report.finished and len(report.moves) < 12 and not any(d.ok for d in report.moves) and "it hasn't moved" in report.why


def test_a_catch_that_misses_says_nothing_about_the_height(config):
    """The giver had it, twice. So it does lie where the eyes have it, and is tried again."""
    duo, missed = PretendDuo(Desk((log("1", -60, -150, 0), log("2", -60, -150, 90, "flat", 15)), wheel()), config, luck=STEADY), []
    across = duo.pass_across

    def misses(thing, to, *, giver=None):
        if len(missed) < 2:
            missed.append(thing.name)
            raise Missed("the right jaws closed on nothing in the air; it is where it was", in_the_air=True)
        return across(thing, to, giver=giver)

    duo.pass_across = misses
    report = build(duo, [place("edge", 20, -90, 90, "edge"), place("flat", -130, -90, 90)], say=quiet)
    assert report.finished and len(missed) == 2, report.why


def test_a_stop_is_a_stop(config):
    duo = PretendDuo(row(1, 30), config, luck=STEADY)

    def stopped(*_, **__):
        raise Stopped("somebody asked for a stop")

    duo.left.pick = stopped
    with pytest.raises(Stopped):
        build(duo, shelf(1), say=quiet)
    assert not duo.left.folded or duo.clock == 0, "nobody drives the arms home after a stop"


def test_a_hand_over_the_desk_is_waited_for(config, monkeypatch):
    """Somebody asks before every move and before the way home, however short the pause was. And when the hand never goes away the job ends, and
    nobody drives home past it."""
    duo, starts = PretendDuo(row(2, 30), config, luck=STEADY), []
    asks = [False]
    duo.body.look_first = duo.body.clear = lambda: asks.__setitem__(0, True) or True

    def watched(name, really):
        def start(*how, **more):
            starts.append((name, asks[0]))
            asks[0] = False
            if len(starts) == stays:
                raise NotSafe("Something moves over the desk. The arms hold still.")
            return really(*how, **more)
        return start

    stays = 0
    for hand in (duo.left, duo.right):
        monkeypatch.setattr(hand, "pick", watched("pick", hand.pick))
    monkeypatch.setattr(duo, "home", watched("home", duo.home))
    assert build(duo, shelf(2), say=quiet).finished and starts == [("pick", True), ("pick", True), ("home", True)]

    duo.things[:] = row(2, 30).things
    starts.clear()
    stays = 2
    with pytest.raises(NotSafe, match="moves over the desk"):
        build(duo, shelf(2), say=quiet)
    assert [name for name, _ in starts] == ["pick", "pick"] and len(duo.things) == 2 and not (duo.left.folded and duo.right.folded), "after the first move"


@pytest.mark.parametrize("while_it_thinks", (False, True))
def test_what_a_hand_has_put_down_is_seen_before_the_next_move(config, monkeypatch, while_it_thinks):
    """While the arms wait for it to go, or while nobody was watching: a log lies now where the first one was to go."""
    duo, said, visits = PretendDuo(row(2, 30), config, luck=STEADY, seed=2), [], []
    duo.camera, goal = "the camera", [place("here", -120, -90, 0)]

    def clear():
        if not visits:
            visits.append(1)
            duo.things.append(log("somebody's", -118, -92, 80))
            return while_it_thinks
        return True

    duo.body.clear = clear
    monkeypatch.setattr(building, "FRESH", 0.0 if while_it_thinks else 1e9)
    report = build(duo, goal, say=said.append)
    assert report.finished and stands(duo, goal) and any("somebody has changed something" in s for s in said)
    assert not any("moved" in s for s in said), "nobody flew into it"


def test_what_has_no_name_is_gone_round_as_soon_as_it_is_there(config, monkeypatch):
    """A telephone is put down right where the log was to go, after the look that the plan was made from. No block has changed."""
    duo, said = PretendDuo(row(1, 30), config, luck=STEADY), []
    duo.camera, goal = "the camera", [place("here", -120, -90, 0)]

    def clear():
        duo.fixed = (*wheel(), Solid("something 1", -120, -90, 0.0, 80.0, 150.0, 0.0, 160.0))
        return False

    duo.body.clear = clear
    report = build(duo, goal, say=said.append)
    assert not report.finished and not report.moves and duo.clock == 0, said


def test_somebody_moves_a_log_meanwhile(config):
    """While the first log is carried a person puts the other one somewhere else."""
    duo, said = PretendDuo(row(2, 40), config, luck=STEADY), []
    pick = duo.left.pick

    def pick_and_meddle(thing, *, hold=None):
        held = pick(thing, hold=hold)
        other = next(t for t in duo.things if t.name != thing.name)
        if other.z < -150:
            duo.things[duo.things.index(other)] = replace(other, x=10.0, z=-110.0, yaw=0.3)
        return held

    duo.left.pick = pick_and_meddle
    report = build(duo, shelf(2), say=said.append)
    assert report.finished and stands(duo, shelf(2)) and report.plans == 2 and any("moved by" in s for s in said)


def hovering(duo: PretendDuo, slips) -> None:
    """Right after a put-down the claw is over it and over all it stands on: the eyes keep all that as the hand says it is. slips(name) is
    asked at that moment: what really happens to it."""
    look, told = duo.eyes.look, {}

    def placing(hand, place):
        def placed(where):
            name = hand.held.name
            landed = place(where)
            under = [t for t in duo.things if t.foot < where.foot and math.hypot(t.x - where.x, t.z - where.z) < 50]
            told.clear()
            told.update({t.name: t for t in (*under, replace(landed.thing, x=where.x, z=where.z, foot=where.foot))})
            slips(name)
            return landed
        return placed

    def seen(before=None, **how):
        found = look(before, **how)
        over = told if not (duo.left.folded and duo.right.folded) and not (duo.left.held or duo.right.held) else {}
        return SimpleNamespace(desk=replace(found.desk, things=tuple(over.get(t.name, t) for t in found.desk.things)), frames=(), hidden=tuple(over), doubts=())

    duo.eyes.look = seen
    for hand in (duo.left, duo.right):
        hand.place = placing(hand, hand.place)


def lies(duo: PretendDuo, name: str, **where) -> None:
    duo.things = [replace(t, **where) if t.name == name else t for t in duo.things]


BRIDGE = [place("west", -93, -170, 90, "edge"), place("east", -39, -170, 90, "edge"), place("across", -66, -170, 0, "flat", 25, ("west", "east"))]


def test_what_the_claw_hides_is_looked_at_before_it_is_called_done(config):
    """The last log slides off the two walls it was laid on, just as the hand goes up."""
    duo, slid, said = PretendDuo(Desk((log("w", -93, -170, 90, "edge"), log("e", -39, -170, 90, "edge"), log("1", 20, -110, 60)), wheel()), config, luck=STEADY), [], []

    def slides(name):
        if not slid:
            slid.append(name)
            lies(duo, name, x=-66.0, z=-110.0, foot=0.0)

    hovering(duo, slides)
    report = build(duo, BRIDGE, say=said.append)
    assert report.finished and slid == ["1"] and stands(duo, BRIDGE) and len(report.moves) == 2
    assert report.moves[0].off > 50 and report.moves[1].off < 9, "both as seen with the arms out of the way"
    duo = PretendDuo(Desk((log("w", -93, -170, 90, "edge"), log("e", -39, -170, 90, "edge"), log("1", 20, -110, 60)), wheel()), config, luck=STEADY)
    hovering(duo, lambda name: lies(duo, name, x=560.0, z=100.0, foot=0.0))
    report = build(duo, BRIDGE, say=quiet)
    assert not report.finished and "nobody can fill 'across'" in report.why and duo.left.folded, "out of anybody's reach"


def test_nothing_is_laid_on_a_wall_that_nobody_has_seen(config):
    """It is pushed aside as the hand that set it down goes up. The next hand sees it when it has its own log, and takes that one back."""
    duo, slid = PretendDuo(Desk((log("w", -93, -170, 90, "edge"), log("1", 10, -100, 90, "edge"), log("2", -160, -100, 60)), wheel()), config, luck=STEADY), []

    def slides(name):
        if not slid:
            slid.append(name)
            lies(duo, name, x=-10.0)

    hovering(duo, slides)
    report = build(duo, BRIDGE, say=quiet)
    assert slid == ["1"] and "which it was to lie on" in report.moves[1].why and report.finished and stands(duo, BRIDGE)
    assert not any("fell" in e for e in duo.events), "nothing was laid into the air"


def test_who_brushes_against_an_arm_on_its_way_home_does_not_end_the_report(config):
    for times in (1, 9):
        duo, home, touched = PretendDuo(row(1, 30), config, luck=STEADY), None, []
        home = duo.home

        def brushed(home=home, touched=touched, times=times):
            touched.append(1)
            if len(touched) <= times:
                raise Bumped("the left arm met something with its lift on the way home", "left", "lift")
            home()

        duo.home = brushed
        report = build(duo, shelf(1), say=quiet)
        assert len(report.moves) == 1 and len(touched) == 2 and report.finished == (times == 1)
        assert times == 1 or "not both arms are home" in report.why


def test_an_arm_goes_home_before_the_other_one_comes(config):
    """PretendHand refuses to move while the other arm is out."""
    desk = Desk((log("1", 390, -120, 0), log("2", -60, -160, 0)), wheel())
    goal = [place("left", -120, -90, 0), place("right", 380, -60, 0)]
    duo = PretendDuo(desk, config, luck=STEADY)
    report = build(duo, goal, say=quiet)
    assert report.finished and {d.move.hand for d in report.moves} == {"left", "right"}


def test_an_arm_that_is_out_is_remembered_when_a_pass_is_refused(config):
    """Before anything has moved. The arm that was to give is still where it was after its last move, and comes home before the other one goes
    out: PretendHand would refuse."""
    duo = PretendDuo(Desk((log("1", 390, -150, 90), log("2", 330, -90, 0), log("3", -60, -160, 90)), wheel()), config, luck=STEADY)

    def refuses(thing, to, *, giver=None):
        raise NoWay("there is no place in the air where both hands get hold of it")

    duo.pass_across = refuses
    with ThreadPoolExecutor(1) as ahead:
        job = building._Job(duo, [], 3, quiet, ahead, Trust(config), False)
        seen = job._look()
        moves = Moves(seen, config)
        duo.ready()
        job._fly(moves.carry("1", place("right", 390, -60, 90)), seen)
        with pytest.raises(NoWay):
            job._fly(moves.across("2", place("over there", -140, -80, 90, "edge")), seen)
        assert not duo.right.folded
        job._fly(moves.carry("3", place("left", -60, -60, 90)), seen)
    assert duo.right.folded and not duo.left.folded


def test_a_pass_that_has_no_way_goes_the_other_way_round(config):
    """The hands look it up themselves, before they set off. Nothing has moved then, so nothing has failed, and the same hand needn't try again."""
    duo, givers = PretendDuo(Desk((log("1", 140, -190, 0),)), config, luck=STEADY), []
    across = duo.pass_across

    def refuses(thing, to, *, giver=None):
        givers.append(giver)
        if giver == givers[0]:
            raise NoWay("there is no place in the air where both hands get hold of it")
        return across(thing, to, giver=giver)

    duo.pass_across = refuses
    report = build(duo, [place("there", 140, -110, 0, "edge")], say=quiet)
    assert report.finished and sorted(givers) == ["left", "right"], (report.why, givers)


def test_surprises(config):
    desk = PretendDuo(row(3, 30), config).truth()
    assert surprises(desk, desk, ["1"]) == []
    a_bit = desk.moved("1", replace(shelf(1)[0], x=desk.find("1").x + 5, z=desk.find("1").z, yaw=desk.find("1").yaw))
    assert surprises(desk, a_bit, ["1"]) == [], "5 mm off is where a hand puts things"
    assert [c.name for c in surprises(desk, a_bit, ["2"])] == ["1"], "but nobody should have touched it"
    assert [c.what for c in surprises(desk, desk.without("3"), ["1"])] == ["gone"]


def test_the_real_pile_with_clumsy_hands(config):
    """What took a quarter of an hour and eight programs by hand."""
    duo = PretendDuo(real_pile(), config, seed=0)
    goal = jenga.drawing(duo.look(), config)
    report = build(duo, goal, say=quiet)
    assert report.finished and stands(duo, goal), report.why
    assert report.arm_seconds < 200


# ------------------------------------------------------------------ and the heaps
def finish(part: int) -> list[dict]:
    """A share of the heaps, in a process of its own."""
    config = read_config(Path(tempfile.mkdtemp()))
    arrange(row(2, 8), shelf(2), config)
    in_a_hurry(setattr)
    found = []
    for seed, _, desk in heaps()[:13][part::WORKERS]:
        draw = tower.crosswise if len(desk.things) < 7 else (jenga.drawing, house.drawing, tower.crosswise)[seed % 3]
        try:
            goal = draw(desk, config)
        except NoWay:
            continue
        if arrange(desk, goal, config, think=8.0).whole:
            duo, said = PretendDuo(desk, config, seed=seed), []
            report = build(duo, goal, say=said.append, stacks=True)               # a fallen tower is a heap, however high
            found.append({"seed": seed, "finished": report.finished, "stands": stands(duo, goal), "moves": len(report.moves),
                          "wrong": sum(not d.ok for d in report.moves), "why": report.why, "said": said[-8:]})
    return found


def test_it_finishes_heaps_with_clumsy_hands():
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        found = [r for part in pool.map(finish, range(WORKERS)) for r in part]
    assert len(found) > 5
    done = [r for r in found if r["finished"]]
    print(f"\n{len(done)} of {len(found)} heaps built, {sum(r['moves'] for r in found) / len(found):.1f} moves each, {sum(r['wrong'] for r in found) / len(found):.1f} of them gone wrong")
    lies = [r["seed"] for r in done if not r["stands"]]
    assert not lies, f"said to be finished, and isn't: {lies}"
    assert all(r["why"] for r in found if not r["finished"])
    assert len(done) >= 0.7 * len(found), "\n".join(f"{r['seed']}: {r['why']}" for r in found if not r["finished"])
