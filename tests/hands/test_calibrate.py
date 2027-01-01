"""Arms in the simulator that aren't what the config says: the calibrations find out."""
from __future__ import annotations

from dataclasses import replace
from math import cos, hypot, pi, radians, sin
from pathlib import Path

import numpy as np
import pytest

from duo import calibrate
from duo.calibrate import hand as by_hand
from duo.calibrate import jaws as by_jaws
from duo.calibrate import meet as by_meet
from duo.calibrate import touch as by_touch
from duo.config import Config, load
from duo.duo import Duo
from duo.errors import Bumped, ConfigError, Dropped, NotSafe, NotSeen, NoWay, Stopped
from duo.eyes.camera import Frame
from duo.grip import Hold, grip
from duo.hand import Hand
from duo.kinematics import Base, fk
from duo.plan import handover
from duo.record import Record
from duo.sim.arms import Truth
from duo.world import Place, Solid, Thing

SHORT = (0.0, radians(-2.27), radians(2.46), radians(1.93), 0.0)
"""what the numbers say is wrong with one real right arm, whose hand comes down a centimetre short: docs/DESIGN.md, doubt 1"""
CUBE = Thing("small", "small 1", 330, -170, 0.3)


def elsewhere(config: Config, x: float, z: float, turn: float) -> Config:
    """The same desk, but the right arm stands somewhere else."""
    right = config.arm("right")
    return replace(config, arms={**config.arms, "right": replace(right, base=Base(right.base.x + x, right.base.z + z, right.base.y, turn))})


def landings(simulate, config: Config, really: Config, truth: Truth, n: int = 6) -> list[float]:
    """mm that the right hand puts a block down from where it was meant to."""
    sim, rng, off = simulate([CUBE], config=config, really=really, truth=truth), np.random.default_rng(5), []
    for _ in range(n):
        way, out = rng.uniform(-0.9, 0.9), rng.uniform(135, 240)
        place = Place(288.5 + out * sin(way), 30.4 - out * cos(way), rng.uniform(-pi, pi), kind="small")
        sim.right.pick(sim.see().find("small 1"))
        sim.right.place(place)
        it = sim.world.desk().find("small 1")
        off.append(hypot(it.x - place.x, it.z - place.z))
    return off


def test_where_the_desk_is_when_the_arm_gives(config: Config) -> None:
    """Eighteen touches of a real, printed arm: when the feeler was sure, its joints had turned on by 8 mm with the finger on the wood. What
    they were told on the way down and what they read says where the wood began. One of them caught on something: it is named and left out."""
    base = config.arm("left").base
    ways = [[q[np.isfinite(q[:, 0])] for q in way] for way in np.load(Path(__file__).with_name("touches.npy")).astype(float)]
    pressed = np.median([by_touch.tip_height(read, base).min() for _, read in ways])
    touches = [by_touch.contact(told, read, base) for told, read in ways]
    found = by_touch._judged(touches, config.arm("left"), 18)
    assert pressed < -7.0 and abs(found.values["base"]["y"] - base.y) < 0.5
    assert found.good and found.left_over < 1.5 and "17 touches" in found.words and found.words.endswith("mm higher at x -87, z -160")


def test_an_arm_that_gives_and_one_that_doesnt(config: Config) -> None:
    """The same with made-up arms: how much they give makes no difference, and one that the desk never held up has felt nothing."""
    arm, rng = config.arm("right"), np.random.default_rng(1)
    told = by_touch._way_down(arm, 330.0, -180.0, 0.17)
    told = np.stack([np.interp(np.linspace(0, 26, 260), np.arange(27), told[:, j]) for j in range(5)], 1)
    desk = int(np.abs(by_touch.tip_height(told, arm.base)).argmin())
    for gives in (0.0, 0.3, 0.6):
        read = told.copy()
        read[desk:] = told[desk] + gives * (told[desk:] - told[desk])
        found = by_touch.contact(told[:desk + 60], read[:desk + 60] + rng.normal(0, 1e-3, (desk + 60, 5)), arm.base)
        assert abs(found.y) < 0.4, gives
    assert by_touch.contact(told, told + rng.normal(0, 1e-3, told.shape), arm.base) is None


@pytest.mark.parametrize("what", ["touch", "jaws"])
def test_a_bump_on_the_way_home_costs_no_result(simulate, config: Config, tmp_path, monkeypatch, what: str) -> None:
    (tmp_path / "duo.toml").write_text(config.file.read_text(encoding="utf-8"), encoding="utf-8")
    things = [Thing("log", "log 1", 330, -170, 0.3), Thing("log", "log 2", 240, -190, 1.3, up="edge"), Thing("small", "small 1", 400, -160, 0.1)]
    sim = simulate(things, config=replace(config, file=tmp_path / "duo.toml"))
    felt = by_touch.touches_all_over(sim.duo, "right", 5) if what == "touch" else []
    assert all(abs(t.y) < 0.6 for t in felt) and {it for _, it in sim.touched} <= {"desk"}      # it is where it should be, and no block in the way
    monkeypatch.setattr(by_touch, "touches_all_over", lambda duo, arm, n, bumps: felt)

    def goes_wrong(hand: Hand) -> None:
        raise why

    monkeypatch.setattr(Hand, "home", goes_wrong)
    why = Bumped("the right arm met something with its wrist on the way home")
    found, = calibrate.run(sim.duo, what, arm="right")
    assert found.good and "isn't folded up again: the right arm met something" in found.words
    assert f"{what}. " in (tmp_path / "duo.measured.toml").read_text(encoding="utf-8")      # and it is written down
    if what == "touch":                           # a stop is a stop; but the numbers are in the record
        why = Stopped("somebody said stop")
        with Record(tmp_path, "calibrate") as sim.body.record, pytest.raises(Stopped):
            calibrate.run(sim.duo, what, arm="right")
        assert [note["calibration"] for note in sim.body.record._notes if note["what"] == "measured"] == [what]


def test_touches_say_how_high_the_arm_stands(simulate, config: Config) -> None:
    on_a_board = replace(config, arms={**config.arms, "right": replace(config.arm("right"), base=replace(config.arm("right").base, y=14.0))})
    sim = simulate([CUBE], really=on_a_board)
    found = by_touch.measure(sim.duo, "right", 5)
    assert found.values["base"]["y"] == pytest.approx(14.0, abs=0.5) and found.left_over < 1.0 and "Left out" not in found.words
    assert set(found.values["base"]) == {"y"}, "where the arm stands was typed in, and no touch has anything to say about that"
    was_measured = replace(config, origin=config.origin | {"arms.right.base.x": "duo.measured.toml, 2026-12-29 21:14, left over 0.8: hand. fine"})
    sim.duo.config = was_measured                 # the table is written as a whole, so what `hand` found goes along
    assert set(by_touch._only_what_was_felt(sim.duo, "right", {"base": {"x": 288.5, "z": 0.0, "y": 14.0, "turn": 0.0}})["base"]) == {"x", "y"}


def test_a_touch_keeps_clear_of_a_tower_all_the_way_down(simulate) -> None:
    """Over this spot there is room, and 45 mm round it the desk is bare. But the claw leans, and lower down its thumb would be in the tower."""
    tower = [Thing("log", f"log {n + 1}", 287.0, -126.0, 1.27 + n % 2 * pi / 2, foot=15.0 * n) for n in range(5)]
    sim = simulate(tower)
    assert by_touch.bare(sim.duo, 265.3, -215.2, by_touch.BARE)
    with pytest.raises(NoWay, match="stands too near"):
        by_touch.touch(sim.duo, "right", 265.3, -215.2, float(by_touch.LEANS[2]))
    assert not sim.touched and sim.body.state().t < 3


@pytest.mark.parametrize("what", ["hand", "touch", "jaws"])
def test_a_calibration_goes_round_what_is_fenced_off(simulate, config: Config, what: str) -> None:
    """One of them knocked somebody's tower over, because it was fenced off in another program only. What stands in duo.toml is gone round."""
    fence = Solid("his towers", 385.0, -195.0, 0.0, 110.0, 130.0, 0.0, 140.0)
    fenced = replace(config, desk=replace(config.desk, fixed=(*config.desk.fixed, fence)))
    sim = simulate([Thing("small", "small 1", 300, -150, 0.3), Thing("log", "log 1", 230, -170, 0.4), Thing("log", "log 2", 180, -130, 1.3, up="edge"),
                    Thing("cube", "cube 1", 350, -60, 0.2)], config=fenced)
    {"hand": by_hand.measure, "jaws": by_jaws.measure}.get(what, by_touch.measure)(sim.duo, "right")
    assert sim.body.state().t > 20 and not {who for who in sim.touched if fence.name in who}


def test_a_cup_is_met_three_times_and_no_more(simulate, config: Config) -> None:
    """The eyes know blocks, and this is none. Every time the arm has met it, it goes home and looks again; then it is enough, and the result says what
    was in the way."""
    sim = simulate(fixed=[Solid("a cup", 330.0, -170.0, 0.0, 70.0, 70.0, 0.0, 90.0, round=True)])
    sim.world.fixed = config.desk.fixed           # it stands there, and the eyes don't say so
    found = by_touch.measure(sim.duo, "right", 18)
    assert "3 times something was in the way, the last time so: the right arm met something" in found.words, found.words


def test_a_bump_with_a_block_in_the_jaws(simulate, config: Config) -> None:
    """What comes next begins where the arm should be by then, and it isn't there."""
    sim = simulate([CUBE], fixed=[Solid("a cup", 260.0, -130.0, 0.0, 70.0, 70.0, 0.0, 95.0, round=True)])
    sim.world.fixed = config.desk.fixed
    sim.see()
    with pytest.raises(Bumped, match="with small 1 in its jaws") as met:
        by_hand.five_looks(sim.duo, "right", 190.0, -105.0, 0.0)
    assert by_touch.afresh(sim.duo, met.value) and sim.right.held is None       # it may meet the cup once more when it sets off


@pytest.mark.parametrize("cup", [(380.0, -225.0), (330.0, -105.0)])
def test_a_cup_in_the_way_of_the_carries(simulate, config: Config, monkeypatch, cup: tuple[float, float]) -> None:
    """Beside the block itself every reach ends at it: so after three that is enough. Elsewhere it costs a carry or two, and a bump in the put-downs
    that come after the fit leaves no arm out over the desk. The result says what was met, and that the cup was met at all."""
    monkeypatch.setattr(by_hand, "TOUCHES", 6)
    sim = simulate([Thing("small", "small 1", 330, -170, 0.3)], fixed=[Solid("a cup", *cup, 0.0, 70.0, 70.0, 0.0, 95.0, round=True)])
    sim.world.fixed = config.desk.fixed
    met = []
    monkeypatch.setattr(Hand, "bumped", lambda hand, *how, bumped=Hand.bumped: met.append(bumped(hand, *how)) or met[-1])
    found = by_hand.measure(sim.duo, "right")
    near = cup[0] == 380.0
    assert found.good != near and (len(met) == 3 if near else 1 <= len(met) < 9), (found.words, met)
    assert "met something" in found.words and "nowhere" not in found.words
    assert near or "the roll's zero may be up to 6 degrees off all the same" in found.words, "no carry tells, so it is said"
    assert all(np.abs(np.degrees(hand.q - hand.arm.home))[:4].max() < 3 for hand in sim.duo.hands) and sim.right.held is None


def test_numbers_that_nobody_has_tried_say_so(simulate, monkeypatch) -> None:
    """The fit is done, and then no put-down works, nor the way home."""
    sim = simulate([CUBE])
    sim.see()
    good = calibrate.Measured("hand", {}, 0.3, "mm", True, "fine")
    monkeypatch.setattr(by_hand, "touches_all_over", lambda *_: [None] * 6)
    monkeypatch.setattr(by_hand, "sort_out", lambda touches, base: (touches, []))
    monkeypatch.setattr(by_hand, "_carries", lambda *_: [None] * 12)
    numbers = {**by_hand.starting_from(sim.duo.config, "right"), **dict.fromkeys((*by_hand.JOINTS, *by_hand.LANDING), 0.0)}
    monkeypatch.setattr(by_hand, "judge", lambda *_: (good, numbers))

    def goes_wrong(*_, **__):
        raise Bumped("the right arm met something with its wrist")

    monkeypatch.setattr(Hand, "pick", goes_wrong)
    monkeypatch.setattr(Duo, "home", goes_wrong)
    found = by_hand.measure(sim.duo, "right")
    assert found.good and "nobody has put anything down with these numbers yet: the right arm met something" in found.words
    assert "the right arm isn't folded up" in found.words and "`duo home`" in found.words


def test_what_slips_is_dropped(simulate) -> None:
    sim = simulate([CUBE])
    sim.see()
    hold, lost = Hand.carry, []

    def loosely(hand: Hand, way, held):
        lost.append(hand.body.jaws(hand.name, 60.0))                         # somebody takes it out of its jaws before they are off
        return hold(hand, way, held)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Hand, "carry", loosely)
        with pytest.raises(Dropped, match="small 1 slipped out of the right jaws"):
            by_hand.five_looks(sim.duo, "right", 400.0, -150.0, 0.0)
    assert lost and sim.right.held is None


def test_one_blind_look_costs_one_carry(simulate, config: Config, monkeypatch) -> None:
    """A block that isn't seen once is looked for again. A carry of which nothing was seen says nothing, and another one is made for it."""
    seen, hidden, q = np.array([300.0, -170.0, 0.1]), np.full(3, np.nan), np.zeros(5)
    good = by_hand.FiveLooks(seen, seen, seen, seen, seen, q, q, q, 60.0, 30.0, 15.0)
    script = [NotSeen("gone"), good, replace(good, closed=hidden, lifted=hidden, down=hidden, after=hidden), NotSeen("gone"), good, good]
    looked = []

    def next_look(*_, **__):
        it = script.pop(0)
        if isinstance(it, Exception):
            raise it
        return it

    monkeypatch.setattr(by_hand, "five_looks", next_look)
    monkeypatch.setattr(by_hand, "afresh", lambda duo, why: looked.append(why) or True)
    places = iter([(300.0, -170.0, 0.0)] * 20)
    assert len(by_hand._carry_about(None, "right", places, 3, np.zeros(5), [])) == 3 and len(looked) == 2 and not script
    script[:] = [NotSeen("gone"), NotSeen("gone for good")]
    with pytest.raises(NotSeen, match="for good"):
        by_hand._carry_about(None, "right", places, 3, np.zeros(5), [])
    script[:] = [Bumped("a cup")] * 9
    assert by_hand._carry_about(None, "right", places, 3, np.zeros(5), []) == [] and len(script) == 9 - by_touch.BUMPS


def test_heights_that_grow_with_the_lean(config: Config) -> None:
    """The wrist's zero is 5.5 degrees off, or a little of everything is: both make the hand lower the more it leans. Only the first is the wrist
    alone, and the touches know it, because the base lies on the desk."""
    arm, rng = config.arm("right"), np.random.default_rng(3)
    spots = [(330, -170), (250, -200), (360, -120), (300, -220), (220, -150), (400, -160), (288, -110), (340, -210), (270, -160), (380, -90),
             (240, -110), (310, -140)]
    for off, found in (((0.0, 0.0, 5.5), True), ((0.0, 0.0, -4.0), True), ((0.0, 6.0, 0.0), False), ((-0.7, 3.6, 2.5), False), ((-2.3, 2.5, 1.9), False)):
        touches, wrong = [], np.array([0.0, *np.radians(off), 0.0])
        for k, spot in enumerate(spots):
            way = by_touch._way_down(arm, *map(float, spot), float(by_touch.LEANS[k % 3]))
            there = np.array([np.interp(0.0, -by_touch.tip_height(way, arm.base), way[:, j]) for j in range(5)])      # it truly stands on the desk
            q = there - wrong                                                 # and that is what the joints read then
            touches.append(by_touch.Touch(q, float(by_touch.tip_height(q, arm.base)[0]) + rng.normal(0, 0.4)))
        measured = by_touch._judged(touches, arm, len(spots))
        assert ("zero" in measured.values) is found, off
        if found:
            assert measured.values["zero"][3] == pytest.approx(arm.zero[3] - off[2] * 4096 / 360, abs=8) and "wrist's zero is" in measured.words
            assert measured.values["base"]["y"] == pytest.approx(arm.base.y, abs=1.0)
        else:
            assert "calibrate hand" in measured.words


def test_the_landing_map_goes_with_the_fault_it_was_learned_from(simulate, config: Config, tmp_path, monkeypatch) -> None:
    """That real arm had learned to reach 9 mm farther out, because of its wrist. Once the zero is right, the map would be the fault: it goes
    back to 0 with the same write, that says why, and the next block lands where it should."""
    for name, text in (("duo.toml", config.file), ("duo.measured.toml", config.file.with_name("duo.measured.toml"))):
        (tmp_path / name).write_text(text.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(by_touch, "touches_all_over", lambda duo, arm, n, bumps, all_over=by_touch.touches_all_over: all_over(duo, arm, 7, bumps))
    before, truth = load(tmp_path / "duo.toml"), Truth(friction_pads=0.6, zero_off={"right": (0.0, 0.0, 0.0, radians(5.5), 0.0)})
    assert before.arm("right").landing[2] == -9.1
    found, = calibrate.run(simulate([CUBE], config=before, truth=truth).duo, "touch", arm="right")
    after = load(tmp_path / "duo.toml")
    assert found.values["zero"][3] == pytest.approx(before.arm("right").zero[3] - 5.5 * 4096 / 360, abs=8)
    assert not after.arm("right").landing.any() and "The landing map goes back to 0" in found.words
    assert "The landing map goes back to 0: it was learned while" in after.origin["arms.right.landing"]
    assert max(landings(simulate, after, before, truth, 2)) < 2.5
    kept = replace(after, arms={**after.arms, "right": replace(after.arm("right"), landing=before.arm("right").landing)})
    assert landings(simulate, kept, before, truth, 1)[0] > 6.0                # what it would have been like

    small = calibrate.Measured("touch", {"base": {"x": 288.5, "z": 0.0, "y": 3.0, "turn": 0.0, "tip_x": 0.0, "tip_z": 0.0}}, 0.3, "mm", True, "ok")
    assert calibrate._without_old_landing(before.arm("right"), small) is small      # a height alone moves no block sideways


def test_the_hand_that_comes_down_short(simulate, config: Config, tmp_path, monkeypatch) -> None:
    """Three zeros are off by about two degrees, and the arm stands 3 mm and one degree from where it was typed in. Found, written down,
    read again: and the hand lands where it should."""
    monkeypatch.setattr(by_hand, "TOUCHES", 7)
    monkeypatch.setattr(by_hand, "CARRIES", 6)
    monkeypatch.setattr(by_hand, "CHECKS", 1)
    (tmp_path / "duo.toml").write_text(config.file.read_text(encoding="utf-8"), encoding="utf-8")
    measured = config.file.with_name("duo.measured.toml").read_text(encoding="utf-8")
    (tmp_path / "duo.measured.toml").write_text(measured.replace("landing = [-1.2, -1.0, -9.1, -0.4]", "landing = [0, 0, 0, 0]"), encoding="utf-8")
    before = load(tmp_path / "duo.toml")
    truth, really = Truth(friction_pads=0.6, zero_off={"right": SHORT}), elsewhere(before, 2.0, -2.5, radians(1.0))
    assert np.median(landings(simulate, before, really, truth, 2)) > 7.0
    sim = simulate([CUBE, Thing("log", "log 1", 200, -230, 0.3)], config=before, really=really, truth=truth, eyes=0.7)
    found, = calibrate.run(sim.duo, "hand", arm="right")
    assert found.good, found.words
    after = load(tmp_path / "duo.toml")
    assert max(landings(simulate, after, really, truth, 4)) < 2.0
    assert np.abs(after.arm("right").zero - (before.arm("right").zero - 4096 / (2 * pi) * np.array(SHORT)))[1:4].max() < 6      # half a degree
    assert "one and the same" in found.words                                 # the pan's zero and the turn: it says what it can't know


def test_what_the_jaws_read(simulate, config: Config) -> None:
    """Jaws whose servo sits 30 counts from where the config has it, and that open less for every count."""
    table = config.arm("right").jaws
    built = replace(table, counts=(1655.0, 1704.0, 1811.0, 1853.0, 1950.0), mm=(0.0, 15.0, 25.0, 30.0, 40.0))
    really = replace(config, arms={**config.arms, "right": replace(config.arm("right"), jaws=built)})
    things = [Thing("log", "log 1", 330, -170, 0.3), Thing("log", "log 2", 240, -190, 1.3, up="edge"), Thing("small", "small 1", 400, -160, 0.1)]
    sim = simulate(things, really=really)
    found = by_jaws.measure(sim.duo, "right")
    assert found.good, found.words
    read = dict(zip(found.values["jaws"]["mm"], found.values["jaws"]["counts"]))
    assert all(read[mm] == pytest.approx(counts, abs=6) for counts, mm in zip(built.counts, built.mm) if mm in (15, 25, 30))
    assert found.values["jaws"]["empty"] < read[15] - 30
    it = sim.world.desk().find("log 1")
    assert hypot(it.x - 330, it.z + 170) < 4.0 and sim.right.held is None       # they were only closed on, not carried off


def test_a_log_that_was_tipped_over_makes_no_table() -> None:
    """An arm that comes down short tips a flat log onto its edge and closes on the other side of it. Two of these four tables were measured like that
    in the simulator, and wider did read higher in both; the others are two real arms'."""
    nothing = np.full(3, 1685.0)
    for counts, good in (((1723, 1724, 1855), False), ((1815, 1817, 1855), False), ((1724, 1819, 1857), True), ((1760, 1846, 1903), True)):
        read = {mm: np.full(3, float(c)) for mm, c in zip((15.0, 25.0, 30.0), counts)}
        found = by_jaws._table("right", read, nothing)
        assert found.good is good and ("tipped one of the two over" in found.words) is not good


def test_two_widths_make_no_table(simulate, config: Config) -> None:
    sim = simulate([Thing("log", "log 1", 330, -170, 0.3)])
    assert not by_jaws.measure(sim.duo, "right").good


def test_ordinary_jobs_teach_how_a_block_lands(simulate, config: Config, tmp_path) -> None:
    """Put-downs on record, each with the look after it: letting go moves the block 1.5 mm off the finger and 1 mm outward."""
    sim = simulate([CUBE])
    truth, rng = np.array([-1.5, 0.0, 1.0, 0.0]), np.random.default_rng(0)
    hand = sim.right
    for job in range(3):
        with Record(tmp_path, f"job {job}") as record:
            for _ in range(10):
                way, out = rng.uniform(-0.9, 0.9), rng.uniform(135, 240)
                place = Place(288.5 + out * sin(way), 30.4 - out * cos(way), 0.0, kind="small")
                q = grip(place, config.kinds["small"], Hold(side=int(rng.choice([1, -1]))), hand.arm.base).joints(hand.arm)[0]
                claw = fk(q)
                moves = by_hand.landing({"x": 288.5, "z": 0.0, **dict(zip(by_hand.LANDING, truth))}, place.x, place.z, claw.R[0])
                seen = np.array([place.x, place.z]) + moves + rng.normal(0, 0.8, 2)
                record.note("put down", arm="right", thing="small 1", to=place, q=q, landing=np.zeros(4), zero=hand.arm.zero, base=hand.arm.base)
                record.note("look", things={"small 1": (*seen, 0.0, 0.0, "flat")})
    sim.duo.config = replace(config, runs=tmp_path)
    found = by_hand.learn(sim.duo, "right")
    assert found.good and np.abs(np.array(found.values["landing"]) - truth).max() < 0.5
    assert not by_hand.learn(sim.duo, "left").good
    other = replace(hand.arm, zero=hand.arm.zero - [0, 0, 0, 62.6, 0])        # once its wrist has been put right, those don't count any more
    sim.duo.config = replace(sim.duo.config, arms={**config.arms, "right": other})
    assert not by_hand.learn(sim.duo, "right").good


def test_where_both_hands_can_meet(simulate, config: Config, tmp_path) -> None:
    sim = simulate([])
    sim.duo.config = replace(config, runs=tmp_path)
    found = by_meet.measure(sim.duo)
    assert found.good, found.words
    log = config.kinds["log"]
    first = next(handover.places(log, sim.duo.config))
    assert 20 < len(first) < 400 and ((first[:, 0] > -60) & (first[:, 0] < 350)).all()      # between the two arms
    assert len(next(handover.places(log, config))) != len(first)                # another desk doesn't use it


def test_a_new_arm_is_measured_from_its_stops(simulate, config: Config, tmp_path, monkeypatch) -> None:
    """Nothing but the stops is known, and how somebody held the folded arm: lift, elbow and wrist are 5, 6 and 4 degrees off, the pan 3, and the hand
    comes down 3 cm beside every block. It feels its way with touches, and takes the first block all the same."""
    monkeypatch.setattr(by_hand, "TOUCHES", 9)
    monkeypatch.setattr(by_hand, "CARRIES", 6)
    monkeypatch.setattr(by_hand, "CHECKS", 1)
    text = config.file.with_name("duo.measured.toml").read_text(encoding="utf-8")
    zero = config.arm("left").zero + 4096 / 360 * np.array([2.9, 5.0, -6.0, -3.7, 5.0])
    text = text.replace("zero = [1995, 1999.2, 2048, 2021, 922]", f"zero_about = {zero.round(1).tolist()}").replace("landing = [-0.3, -1.3, 2.1, 0.8]", "")
    (tmp_path / "duo.toml").write_text(config.file.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "duo.measured.toml").write_text(text, encoding="utf-8")
    before = load(tmp_path / "duo.toml")
    assert np.allclose(before.arm("left").zero, zero, atol=0.1) and not before.knows("arms.left.zero")
    sim = simulate([replace(CUBE, x=40.0)], config=before, really=config, eyes=0.7)
    found, = calibrate.run(sim.duo, "hand", arm="left")
    assert found.good, found.words
    after = load(tmp_path / "duo.toml")
    off = (after.arm("left").zero - config.arm("left").zero) * 360 / 4096
    assert np.abs(off[1:4]).max() < 0.7 and abs(off[4]) < 3 and after.knows("arms.left.zero")
    assert np.degrees(after.arm("left").base.turn) == pytest.approx(2.9, abs=0.3)      # the pan: to a camera the same as an arm that stands turned


class Grey:
    """A camera over a light desk on which nothing moves."""

    t = 0.0

    def frame(self, *, after: float | None = None) -> Frame:
        self.t = max(self.t + 0.05, after or 0.0)
        return Frame(np.full((1080, 1920, 3), 140, np.uint8), self.t)


class SomebodyReachesIn(Grey):
    """From the tenth second on a hand moves over the desk."""

    def __init__(self, sim) -> None:
        self.sim = sim

    def frame(self, *, after: float | None = None) -> Frame:
        frame = super().frame(after=after)
        if self.sim.body.state().t > 10.0:
            u = 1000 + int(150 * sin(7 * self.t))
            frame.image[400:560, u:u + 110] = 210
        return frame


@pytest.mark.parametrize("what", ["touch", "hand", "jaws", "lag"])
def test_who_reaches_in_is_seen_in_the_middle_of_it(simulate, what: str) -> None:
    """These take minutes. The ride that the arm is on is flown to its end; after that it waits, and holds still when the hand doesn't go."""
    sim = simulate([CUBE, Thing("log", "log 1", 400, -160, 0.3), Thing("log", "log 2", 240, -190, 1.3, up="edge")])
    sim.duo.camera, sim.duo.world, begun = SomebodyReachesIn(sim), None, []
    submit = sim.body.loop.submit
    sim.body.loop.submit = lambda arm, ride: begun.append(sim.body.state().t) or submit(arm, ride)
    with pytest.raises(NotSafe, match="moves over the desk. The arms hold still"):
        calibrate.run(sim.duo, what, arm="right")
    assert max(begun) < 10.0 + {"touch": 5.0, "hand": 25.0, "jaws": 15.0, "lag": 0.0}[what]


def test_a_calibration_asks_for_nothing_that_it_finds(simulate, config: Config) -> None:
    """Of an arm that has only been swept by hand neither zeros nor jaws are measured. A job doesn't begin with that, and a calibration does, one after
    the other. Folded up by its stops alone it may seem 9 degrees off."""
    origin = {name: where for name, where in config.origin.items() if not name.startswith(("arms.left.zero", "arms.left.jaws"))}
    left = config.arm("left")
    fresh = replace(config, origin=origin, arms={**config.arms, "left": replace(left, zero=left.zero - 9 * 4096 / 360 * np.array([0, 0, 1, 0, 0]))})
    duo = simulate([CUBE], config=fresh, really=config).duo
    for hand in duo.hands:
        duo.body.loop.pilots[hand.name].awake = False                        # as they are when somebody has folded them up
    duo.camera, duo.world = Grey(), None
    with pytest.raises(NotSafe, match="measured arms.left.zero yet.*arms.left.jaws.counts"):
        duo.ready()
    duo.ready(measured=False)
    with pytest.raises(NotSafe, match="`touch` needs what `hand` finds. First `duo calibrate hand --arm left`"):
        calibrate.run(duo, "touch", arm="right")


def test_nobody_is_left_with_the_port_when_the_arms_cant_be_opened(config: Config, monkeypatch) -> None:
    started = []
    monkeypatch.setattr("duo.driver.Driver", lambda config: started.append(1))

    def no_eyes(camera, config):
        raise ConfigError("there is something wrong with the camera")

    monkeypatch.setattr("duo.eyes.look.Eyes", no_eyes)
    with pytest.raises(ConfigError):
        Duo.open(config)
    assert not started
