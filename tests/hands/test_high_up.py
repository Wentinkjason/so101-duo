"""On top of a tower, high up and far out: how far a hand gets there, what it says when it doesn't, and how a log gets there all
the same."""
from __future__ import annotations

from dataclasses import replace
from math import hypot, pi, radians

import pytest

from duo.config import Config
from duo.errors import NoWay, OutOfReach
from duo.grip import Hold, grip
from duo.plan.ends import let_go
from duo.world import Place, Thing, turned

OUT, UP = 230.0, 90.0
"""mm: six layers"""


def tower(x: float, z: float, layers: int) -> list[Thing]:
    """Three logs a layer, the ones on top pointing at the arm."""
    yaws = [pi / 2 if (layers - s) % 2 else 0.0 for s in range(layers)]
    return [Thing("log", f"layer {s + 1}, {k + 2}", x + (25.5 * k if yaw else 0.0), z + (0.0 if yaw else 25.5 * k), yaw, 15.0 * s)
            for s, yaw in enumerate(yaws) for k in (-1, 0, 1)]


def test_it_says_what_is_in_the_way_up_there(config: Config) -> None:
    """One may let go 105 mm up and 252 out with a claw that leans 17 degrees, and not with one that leans 11: that is what has to be said, and not
    that it "can't back off"."""
    arm, log = config.arm("right"), config.kinds["log"]
    place = Place(arm.base.x, 30.4 - 252.0, pi / 2, 105.0, "flat", "log")
    assert let_go(None, grip(place, log, Hold(lean=0.3), arm.base), arm)
    with pytest.raises(OutOfReach, match=r"can't let go 2\d\d mm out from its axle, 10\d mm up: (the arm is too short|its \w+ is at the end of its range).*"
                                         r"leaning 11 degrees, from \d+ to 2[34]\d mm out; leaning 26 degrees, from \d+ to (29|30|31)\d mm out") as no:
        let_go(None, grip(place, log, Hold(lean=0.2), arm.base), arm)
    assert 5.0 < no.value.short < 25.0


@pytest.mark.parametrize("beyond", [False, True], ids=["the first one", "the second one"])
def test_a_log_is_pushed_to_its_place_on_a_high_tower(simulate, config: Config, beyond: bool) -> None:
    """Across the arm's reach no claw can lay a log down so far out and so high up: leaning that much, one of its fingers would pass over it. So it lies
    down nearer to the arm and is pushed out, the first one over the three below, the second one against the first."""
    arm = config.arm("right")
    x, z = arm.base.x, 30.4 - OUT
    first = [Thing("log", "first", x, z - 25.5, 0.0, UP)] if beyond else []
    below, to = [*tower(x, z, 6), *first], Place(x, z - (0.0 if beyond else 25.5), 0.0, UP)
    sim = simulate([*below, Thing("log", "it", x + 120, -130, 0.9)])
    sim.world._watchers.clear()                   # (it touches what it pushes against)
    sim.right.pick(sim.right.desk.find("it"), to=to)
    with pytest.raises((NoWay, OutOfReach)):
        sim.right.plan_place(to)
    landing = sim.right.slide_in(to)
    sim.right.home()
    now = sim.world.desk()
    it = now.find("it")
    assert hypot(it.x - to.x, it.z - to.z) < 3.0 and turned(it, to) < radians(5.0) and it.foot == pytest.approx(UP, abs=1.0)
    assert landing.thing == sim.right.desk.find("it") and sim.right.held is None
    assert all(hypot(now.find(t.name).x - t.x, now.find(t.name).z - t.z) < 1.5 for t in below), "and the tower stands as it stood"


def test_where_it_cannot_slide_either_nothing_moves(simulate, config: Config) -> None:
    """The place nearest to the arm: nearer still it would fall off the tower."""
    arm = config.arm("right")
    x, z = arm.base.x, 30.4 - OUT
    others = [Thing("log", f"top {k}", x, z + 25.5 * k, 0.0, UP) for k in (-1, 0)]
    sim = simulate([*tower(x, z, 6), *others, Thing("log", "it", x + 120, -130, 0.9)])
    sim.right.pick(sim.right.desk.find("it"))
    before = sim.body.state().t
    with pytest.raises((NoWay, OutOfReach)):
        sim.right.slide_in(Place(x, z + 25.5, 0.0, UP))
    assert sim.right.held is not None and sim.body.state().t == before
