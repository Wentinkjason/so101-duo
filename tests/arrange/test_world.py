"""What is on the desk: heights, outlines, who stands on whom, and what has changed."""
import math
from dataclasses import replace

import numpy as np
import pytest

from duo.errors import NotSeen
from duo.world import Desk, Kind, Place, Solid, Thing, corners, height, level_at, near, outline, overlap, put, rests, slices, solid, turned

LOG = Kind("log", (75.0, 25.0, 15.0))
CUBE = Kind("cube", (40.0, 40.0, 40.0))
TALL = Kind("tall", (60.0, 30.0, 30.0))
DISC = Kind("round", (40.0, 40.0, 30.0), round=True)
KINDS = (LOG, CUBE, TALL, DISC)


def log(name, x, z, yaw=0.0, foot=0.0, up="flat", **more):
    return Thing("log", name, x, z, math.radians(yaw), foot, up, **more)


def desk(*things, fixed=()):
    return Desk(tuple(things), tuple(fixed), 0.0, KINDS)


def test_how_high_and_how_wide():
    assert [height(LOG, up) for up in ("flat", "edge", "end")] == [15, 25, 75]
    assert [outline(LOG, up) for up in ("flat", "edge", "end")] == [(75, 25), (75, 15), (25, 15)]


def test_corners_turn_from_x_toward_z():
    c = corners(LOG, log("a", 10, -100, 90))
    assert np.allclose(sorted(c[:, 0]), [-2.5, -2.5, 22.5, 22.5])
    assert np.allclose(sorted(c[:, 1]), [-137.5, -137.5, -62.5, -62.5])
    assert np.allclose(corners(LOG, log("a", 10, -100, 90), 3).min(0), [-5.5, -140.5])


def test_find_without_moved():
    d = desk(log("a", 0, 0), log("b", 50, 0))
    assert d.find("b").x == 50
    with pytest.raises(NotSeen, match="'c'.*a, b"):
        d.find("c")
    assert [t.name for t in d.without("a").things] == ["b"]
    there = d.moved("a", Place(9, -9, 1.0, 25, "edge")).find("a")
    assert (there.x, there.z, there.yaw, there.foot, there.up, there.kind) == (9, -9, 1.0, 25, "edge", "log")
    assert d.find("a").x == 0, "a desk never changes"


def test_on_top_of_sees_only_what_touches_from_above():
    d = desk(log("wall", 0, 0, 90, up="edge"), log("other wall", 60, 0, 90, up="edge"), log("across", 30, -20, 0, 25, "edge"),
             log("roof", 30, 0, 90, 50), log("beside", 0, 30, 0))
    assert [t.name for t in d.on_top_of("wall")] == ["across"]
    assert [t.name for t in d.on_top_of("across")] == ["roof"]
    assert d.on_top_of("roof") == () == d.on_top_of("beside")


def test_one_end_up_counts_as_standing_on_it():
    """A log that lies with one end on another one, its low end on the desk."""
    d = desk(log("low", 0, 0, 90), log("over", 45, 0, 0, tilt=math.radians(12), tilt_to=0.0), log("beside", 45, 30, 0))
    assert [t.name for t in d.on_top_of("low")] == ["over"]
    assert d.on_top_of("over") == () == d.on_top_of("beside")


def test_on_top_of_says_what_it_is_missing():
    with pytest.raises(ValueError, match="how big a 'log' is"):
        Desk((log("a", 0, 0), log("b", 0, 0, foot=15))).on_top_of("a")


def test_leaning_on():
    tipping = log("t", 0, 0, 0, up="edge", tilt=math.radians(20), tilt_to=math.radians(90))        # its top leans toward +z
    d = desk(tipping, log("prop", 5, 18, 0, up="edge"), log("behind", 0, -20, 0, up="edge"), log("far", 0, 50, 0))
    assert [t.name for t in d.leaning_on("prop")] == ["t"]
    assert d.leaning_on("behind") == () == d.leaning_on("far")
    assert desk(replace(tipping, tilt=0.02), log("prop", 5, 16, 0, up="edge")).leaning_on("prop") == ()


def test_a_leaning_one_takes_more_room():
    s = solid(LOG, log("t", 0, 0, 0, up="edge", tilt=math.radians(30), tilt_to=math.radians(90)))
    assert s.wide == pytest.approx(15 * math.cos(math.radians(30)) + 12.5) and s.long == pytest.approx(75)
    assert s.high == pytest.approx(25 * math.cos(math.radians(30)) + 7.5)


def test_one_end_up_is_a_slope_and_no_wall():
    """Checked against the block itself: every point of it is in one of the slices, and the low end is low."""
    tilt = math.radians(20)
    t = log("t", 10, -20, 30, tilt=tilt, tilt_to=math.radians(30))        # its top leans along its length: the end at +yaw is the low one
    whole, parts = solid(LOG, t), slices(LOG, t)
    u = np.stack(np.meshgrid(np.linspace(-37.5, 37.5, 40), np.linspace(-7.5, 7.5, 5), indexing="ij"), -1).reshape(-1, 2)
    along, up = u[:, 0] * math.cos(tilt) + u[:, 1] * math.sin(tilt), u[:, 1] * math.cos(tilt) - u[:, 0] * math.sin(tilt) + whole.high / 2
    c, s = math.cos(t.yaw), math.sin(t.yaw)
    for a, y in zip(along, up):
        at = [p for p in parts if abs((p.x - t.x) * c + (p.z - t.z) * s - a) <= p.long / 2 + 0.01]
        assert any(p.foot - 0.5 <= y <= p.foot + p.high + 0.5 for p in at), (a, y)
    assert parts[-1].foot + parts[-1].high < 25 < 35 < parts[0].foot + parts[0].high
    assert slices(LOG, log("level", 0, 0)) == [solid(LOG, log("level", 0, 0))]
    assert len(desk(t, log("level", 50, 50)).solids()) == 5


def test_a_sloping_one_is_taken_where_its_underside_is():
    t = log("t", 0, 0, 0, foot=15, tilt=math.radians(12), tilt_to=0.0)            # its +x end is the low one
    low, middle, high = (level_at(LOG, t, a).foot for a in (23.5, 0, -23.5))
    assert 15 <= low < middle < high and high - low == pytest.approx(47 * math.tan(math.radians(12)), abs=2.5)
    assert middle == pytest.approx(15 + 37.5 * math.sin(math.radians(12)) - 8 * math.tan(math.radians(12)), abs=0.5)
    assert level_at(LOG, t, 0).tilt == 0 and level_at(LOG, log("l", 0, 0), 16) == log("l", 0, 0)


def test_near_counts_end_for_end_as_the_same():
    place = Place(0, 0, math.radians(90), 0, "edge")
    assert near(log("a", 3, -3, -88, up="edge"), place)
    assert not near(log("a", 3, -3, -80, up="edge"), place)
    assert not near(log("a", 4, -4, 90, up="edge"), place)
    assert not near(log("a", 0, 0, 90), place), "flat isn't on edge"
    assert not near(log("a", 0, 0, 90, 15, "edge"), place), "it stands on something"
    assert not near(log("a", 0, 0, 90, up="edge", tilt=0.3), place), "it is tipping over"
    assert not near(Thing("cube", "c", 0, 0, 0), Place(0, 0, 0)), "another kind"


def test_square_and_round_ones_look_the_same_sooner():
    place = Place(0, 0, 0, kind="cube")
    assert near(Thing("cube", "c", 0, 0, math.pi / 2, up="edge"), place, kind=CUBE)
    assert not near(Thing("cube", "c", 0, 0, math.pi / 4), place, kind=CUBE)
    assert near(Thing("round", "r", 0, 0, 0.7), Place(0, 0, 0, kind="round"), kind=DISC)
    assert near(Thing("tall", "t", 0, 0, 0, up="edge"), Place(0, 0, 0, kind="tall"), kind=TALL), "30 by 30 across: either way"
    assert turned(log("a", 0, 0, 179), log("b", 0, 0, 1)) == pytest.approx(math.radians(2))


def test_changes():
    a = desk(log("still", 0, 0), log("moved", 50, 0), log("turned", 100, 0), log("fell", 150, 0, up="edge"), log("gone", 200, 0))
    b = desk(log("still", 2, 2, 3), log("moved", 50, 30), log("turned", 101, 0, 20), log("fell", 152, 9), log("new", 250, 0))
    found = {c.name: c for c in a.changes(b)}
    assert {n: c.what for n, c in found.items()} == {"moved": "moved", "turned": "turned", "fell": "fell over", "gone": "gone", "new": "new"}
    assert found["moved"].mm == pytest.approx(30) and found["turned"].deg == pytest.approx(20)
    assert a.changes(a) == []


def test_a_round_one_never_turns():
    a = desk(Thing("round", "r", 0, 0, 0.0))
    assert a.changes(desk(Thing("round", "r", 0, 0, 1.0))) == []


def test_solids_know_their_tops():
    lamp = Solid("lamp", 200, 0, 0, 90, 90, 0, 400, True)
    d = desk(log("a", 0, 0, foot=25, up="edge"), Thing("round", "r", 50, 0, 0), fixed=[lamp])
    a, r, last = d.solids(KINDS)
    assert (a.foot, a.high, a.round) == (25, 25, False) and r.round and last is lamp
    assert [s.name for s in d.solids(KINDS, skip=["a"])] == ["r", "lamp"]


def test_overlap_agrees_with_points():
    """Against the plain way: lots of points in one outline, is any of them in the other?"""
    rng = np.random.default_rng(1)
    u = np.stack(np.meshgrid(np.linspace(-1, 1, 41), np.linspace(-1, 1, 41)), -1).reshape(-1, 2)

    def points(s, edge=0.0):
        p = u[np.hypot(*u.T) <= 1] if s.round else u
        p = p * [s.long / 2, s.wide / 2]
        c, n = math.cos(s.yaw), math.sin(s.yaw)
        return p @ np.array([[c, n], [-n, c]]) + [s.x, s.z]

    def inside(s, p):
        d = p - [s.x, s.z]
        if s.round:
            return np.hypot(*d.T) < s.long / 2
        c, n = math.cos(s.yaw), math.sin(s.yaw)
        return (abs(d @ [c, n]) < s.long / 2) & (abs(d @ [-n, c]) < s.wide / 2)

    def one():
        disc = rng.random() < 0.3
        size = rng.uniform(10, 80, 2)
        return Solid("s", *rng.uniform(-50, 50, 2), rng.uniform(-3, 3), size[0], size[0] if disc else size[1], 0, 10, disc)

    both = 0
    for _ in range(400):
        a, b = one(), one()
        by_points = bool(inside(a, points(b)).any() or inside(b, points(a)).any())
        if by_points:
            assert overlap(a, b), (a, b)
            both += 1
        elif overlap(a, b):
            assert not overlap(a, b, -3), (a, b)          # only a sliver, smaller than the points are apart
    assert 100 < both < 350


def test_saved_and_loaded(tmp_path):
    d = desk(log("a", 1.25, -2.5, 33, 15, "edge", sure=0.4, tilt=0.1, tilt_to=1.0), fixed=[Solid("lamp", 1, 2, 0.5, 9, 9, 0, 40, True)])
    d.save(tmp_path / "desk.json")
    back = Desk.load(tmp_path / "desk.json")
    assert back.fixed[0].round and back.kinds == KINDS and back.find("a").up == "edge"
    assert back.find("a").yaw == pytest.approx(math.radians(33)) and back.find("a").tilt == pytest.approx(0.1, abs=1e-4)
    assert d.changes(back, mm=0.01, deg=0.01) == []


def test_a_height_that_is_a_guess_says_so(tmp_path):
    """Told on the high side, with where it lies most likely. Once a hand has set it down somewhere, that is no guess any more."""
    top, sure = replace(log("a", 0, 0, 0, 100.0), foot_guess=(75.0, 50.0)), replace(log("b", 90, 0, 0, 15.0), foot_guess=(15.0, 15.0))
    assert top.height_in_words == "most likely 75 mm up, 50 at the least" and sure.height_in_words == "" == log("c", 0, 0).height_in_words
    desk(top, sure).save(tmp_path / "desk.json")
    assert Desk.load(tmp_path / "desk.json").find("a") == top
    assert put(top, Place(5, 5, 0)).height_in_words == ""


def test_put_stands_it_straight():
    assert put(log("a", 0, 0, tilt=0.3, tilt_to=1), Place(5, 5, 0)).tilt == 0


def test_rests_when_its_middle_is_over_what_carries_it():
    on = [solid(LOG, log("left", -33, 0, 90, up="edge")), solid(LOG, log("right", 33, 0, 90, up="edge"))]
    assert rests(solid(LOG, log("across", 0, 20, 0, 25, "edge")), on), "between two walls there is air, and it stays up"
    assert rests(solid(LOG, log("at the end", 0, 34, 0, 25, "edge")), on)
    assert not rests(solid(LOG, log("too far", 0, 36, 0, 25, "edge")), on), "its middle is 1.5 mm from the end of the walls"
    assert rests(solid(LOG, log("pushed", 32, 0, 0, 25, "edge")), on[1:]), "alone on one wall, over its middle"
    assert not rests(solid(LOG, log("pushed too far", 39, 0, 0, 25, "edge")), on[1:])
    assert not rests(solid(LOG, log("in the air", 100, 0, 0, 25, "edge")), on)
    assert rests(solid(CUBE, Thing("cube", "c", 0, 0, 0.5)), [solid(DISC, Thing("round", "r", 5, 5, 0))])


def test_rests_agrees_with_points():
    """Against the plain way: points of the outline that have ground under them, and is the middle between them?"""
    rng = np.random.default_rng(3)
    u = np.stack(np.meshgrid(np.linspace(-1, 1, 61), np.linspace(-1, 1, 61)), -1).reshape(-1, 2)
    both = 0
    for _ in range(300):
        me = solid(LOG, log("me", *rng.uniform(-30, 30, 2), rng.uniform(0, 180), 15, rng.choice(["flat", "edge"])))
        below = [solid(LOG, log("b", *rng.uniform(-50, 50, 2), rng.uniform(0, 180))) for _ in range(rng.integers(1, 4))]
        c, s = math.cos(me.yaw), math.sin(me.yaw)
        p = (u * [me.long / 2, me.wide / 2]) @ np.array([[c, s], [-s, c]])
        ground = np.zeros(len(p), bool)
        for b in below:
            d, cb, sb = p + [me.x - b.x, me.z - b.z], math.cos(b.yaw), math.sin(b.yaw)
            ground |= (abs(d @ [cb, sb]) < b.long / 2) & (abs(d @ [-sb, cb]) < b.wide / 2)
        ways = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        reach = (p[ground] @ np.stack([np.cos(ways), np.sin(ways)])).max(0, initial=-1e9).min() if ground.any() else -1e9      # how far in from the edge the middle is
        if abs(reach - 3.0) > 1.5:
            assert rests(me, below) == (reach > 3.0), (me, below, reach)
            both += reach > 3.0
    assert 60 < both < 240
