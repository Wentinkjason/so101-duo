"""Both hands in the simulator: a block goes from one to the other in the air; and both get home from anywhere."""
from __future__ import annotations

from dataclasses import replace
from math import hypot, pi, radians

import numpy as np
import pytest

from duo.config import Config
from duo.duo import Duo
from duo.errors import Bumped, Dropped, Missed, NotSafe, NoWay, OutOfReach, Stopped
from duo.eyes.camera import Frame
from duo.kinematics import fk
from duo.motion import Ride
from duo.pacing import pace
from duo.record import Record
from duo.shows import jenga
from duo.sim.arms import Truth
from duo.world import Desk, Place, Solid, Thing, same_way_up, turned

from .conftest import somewhere

LOG = Thing("log", "log 1", 330, -190, 0.3)
THERE = Place(-60, -190, 0.4, up="edge")


def folded(sim, *names: str) -> bool:
    return all(np.abs(sim.hand(n).q - sim.hand(n).arm.home)[:4].max() < radians(1.0) for n in names or ("left", "right"))


def is_where(sim, there: Thing | Place, mm: float = 2.0) -> bool:
    it = sim.world.desk().find("log 1")
    return hypot(it.x - there.x, it.z - there.z) < mm and it.up == there.up and abs(it.foot - there.foot) < 1.0


def test_passes_from_anywhere_to_anywhere(simulate, config: Config) -> None:
    """From anywhere one hand reaches to anywhere the other one does, turned onto its other side on the way."""
    rng, off = np.random.default_rng(3), []
    for n in range(5):
        giver, taker = ("left", "right") if n % 2 else ("right", "left")
        lies, stands = rng.permutation(["flat", "edge"])
        (x, z), (to_x, to_z) = (somewhere(rng, config.arm(name), 150, 240) for name in (giver, taker))
        thing = Thing("log", "log 1", x, z, rng.uniform(-pi, pi), up=str(lies))
        to = Place(to_x, to_z, rng.uniform(-pi, pi), up=str(stands))
        sim = simulate([thing])
        sim.target = "log 1"
        landing = sim.duo.pass_across(thing, to, giver=giver)
        it = sim.world.desk().find("log 1")
        assert same_way_up(it, to, config.kinds["log"]) and turned(it, to, config.kinds["log"]) < radians(3.0)
        off.append(hypot(it.x - to.x, it.z - to.z))
        assert folded(sim, giver) and sim.duo.left.held is sim.duo.right.held is None
        assert landing.seconds < 8.0 and sim.duo.desk.find("log 1").up == stands
        assert not sim.touched
    assert max(off) < 2.0


def test_a_block_that_stands_on_others_goes_onto_others(simulate, config: Config) -> None:
    """Off the top of one tower, onto the top of another: both hands keep clear of them."""
    def tower(x: float, z: float, name: str) -> list[Thing]:
        return [Thing("log", f"{name} {k}", x + dx, z, pi / 2, foot=25.0 * (k // 2), up="edge") for k, dx in enumerate((-25, 25, -25, 25))]

    thing = Thing("log", "log 1", 330, -190, 0.0, foot=50.0)
    sim = simulate([*tower(330, -190, "here"), *tower(-60, -165, "there"), thing])
    sim.target = "log 1"
    to = Place(-60, -165, 0.0, foot=50.0, up="edge")
    sim.duo.pass_across(thing, to)
    assert is_where(sim, to) and not sim.touched
    assert all(hypot(a.x - b.x, a.z - b.z) < 1.0 for a, b in zip(sim.world.desk().things[:8], sim.duo.desk.things[:8]))


def test_the_giver_finds_nothing(simulate) -> None:
    sim = simulate([replace(LOG, x=300, z=-120)])
    sim.duo.desk = replace(sim.duo.desk, things=(LOG,))
    with pytest.raises(Missed, match="right jaws closed to"):
        sim.duo.pass_across(LOG, THERE)
    assert folded(sim) and sim.right.held is None


def test_the_taker_finds_nothing(simulate) -> None:
    """Its zeros are so far off that it closes its jaws beside the block: the giver takes it back to where it was."""
    sim = simulate([LOG], truth=Truth(friction_pads=0.6, zero_off={"left": (0.0, 0.0, 0.0, radians(-14.0), 0.0)}))
    with pytest.raises((Missed, Bumped), match="is where it was"):
        sim.duo.pass_across(LOG, THERE)
    assert folded(sim) and is_where(sim, LOG, 4.0) and sim.duo.desk.find("log 1") == LOG


def test_it_slips_out_in_the_air(simulate) -> None:
    sim = simulate([LOG])
    was = sim.world.desk().find("log 1").foot

    def snatch(world) -> None:
        if world.desk().find("log 1").foot > was + 60:
            joint = world.model.joint(int(world.model.body("log 1").jntadr[0]))
            world.data.qpos[joint.qposadr[0]] += 0.6                          # somebody takes it out of the jaws
    sim.world.every(0.01, snatch)
    with pytest.raises(Dropped):
        sim.duo.pass_across(LOG, THERE)
    assert folded(sim) and sim.left.held is sim.right.held is None


def test_somebody_stands_in_the_takers_way(simulate) -> None:
    sim = simulate([LOG], fixed=[Solid("a wall", 70, -60, 0.0, 120, 20, 0, 260)])
    with pytest.raises(Bumped) as bump:
        sim.duo.pass_across(LOG, THERE)
    assert bump.value.arm == "left"
    assert is_where(sim, LOG, 4.0) and sim.right.held is None


def test_a_touch_at_speed_while_it_is_to_change_hands(simulate) -> None:
    """The arm is fast then and swings on by 5 degrees after it has stopped. Its way back begins where it was told to hold, and the log comes
    back to its place all the same."""
    sim = simulate([LOG])
    sim.somebody_touches("left", "meet", 0.5, (0, 0, 20))
    with pytest.raises(Bumped, match="is where it was") as bump:
        sim.duo.pass_across(LOG, THERE)
    assert bump.value.arm == "left" and folded(sim) and is_where(sim, LOG, 4.0)


def test_a_touch_of_the_giver_after_it_has_let_go(simulate) -> None:
    """Nobody flies on as if nothing had happened: it is told, and the taker stands there with the log."""
    sim = simulate([LOG])
    sim.somebody_touches("right", "back", 0.3, (0, 20, 0))
    with pytest.raises(Bumped, match="the left hand holds log 1") as bump:
        sim.duo.pass_across(LOG, THERE)
    assert bump.value.arm == "right" and sim.left.held.name == "log 1" and sim.left.squeezes
    sim.duo.home()
    assert folded(sim) and sim.world.desk().find("log 1").foot < 1.0


def test_a_taker_that_is_touched_keeps_the_log(simulate) -> None:
    """It has moved another log before, and that one's old place has nothing to do with this one."""
    other = Thing("log", "log 2", 90, -150, 1.2)
    sim = simulate([LOG, other])
    sim.left.pick(other)
    sim.left.place(Place(-150, -90, 0.0))
    sim.left.home()
    sim.somebody_touches("left", "carry", 0.45, (0, 20, 0))
    with pytest.raises(Bumped, match="and holds it"):
        sim.duo.pass_across(LOG, THERE)
    assert sim.left.held.name == "log 1" and sim.world.desk().find("log 1").foot > 20
    assert [(t.name, t.x) for t in sim.duo.desk.things] == [("log 2", -150)]


def test_a_pass_begins_when_both_hands_can_fly_all_of_it(simulate, monkeypatch) -> None:
    """The loop refused the taker's last ride with the giver already on its way, and the next pass found its arm in the middle of nowhere."""
    sim, really, jobs = simulate([LOG]), Duo._both_jobs, []

    def one_bad_ride(duo, *how):
        give, take = really(duo, *how)
        q = take.rides[-1].q.copy()
        q[-1, 3] = duo.hand(take.arm).arm.high[3] + 0.3
        jobs.append(replace(take, rides=(*take.rides[:-1], replace(take.rides[-1], q=q))))
        return give, jobs[-1]

    monkeypatch.setattr(Duo, "_both_jobs", one_bad_ride)
    with pytest.raises(NoWay, match="wrist out of its range"):
        sim.duo.pass_across(LOG, THERE)
    assert folded(sim) and not any(sim.body.state().flying.values()) and sim.world.t < 0.1
    with pytest.raises(ValueError, match="wrist out of its range"):           # and one hand alone does all of a job or nothing
        sim.left.fly(jobs[0])
    assert not any(sim.body.state().flying.values())


def test_two_hands_do_not_fit_on_a_cube(simulate) -> None:
    sim = simulate([Thing("cube", "cube 1", 330, -190, 0.3)])
    with pytest.raises(OutOfReach, match="two hands don't fit"):
        sim.duo.pass_across(sim.duo.desk.find("cube 1"), Place(-60, -190, 0.4, kind="cube"))


def test_home_from_anywhere(simulate, config: Config) -> None:
    """Both out over the desk, one of them with a block: that is set down first, then both fold up and go limp."""
    rng = np.random.default_rng(1)
    for _ in range(2):
        sim = simulate([Thing("log", "log 1", -80, -190, 0.3)])
        sim.target = "log 1"
        sim.left.pick(sim.duo.desk.find("log 1"))
        for name, side in (("left", -1), ("right", 1)):
            arm = config.arm(name)
            q = arm.home + rng.uniform(0.5, 0.9) * (np.array([side * rng.uniform(0.1, 0.8), 0.2, 0.3, 0.5, arm.home[4]]) - arm.home)
            sim.body.wait(sim.body.ride(name, Ride(pace(np.array([sim.hand(name).q, q]), arm.speed / 2, arm.push / 2))))
        sim.duo.home()
        it = sim.world.desk().find("log 1")
        assert folded(sim) and not any(sim.body.state().awake.values())
        assert it.foot < 1.0 and it.up == "flat" and sim.left.held is None


def test_home_with_something_in_the_jaws_that_nobody_knows_of(simulate, config: Config) -> None:
    """As after a crash: the jaws still squeeze it, and the program that closed them is gone."""
    sim = simulate([Thing("cube", "cube 1", -80, -190, 0.3)])
    sim.left.pick(sim.duo.desk.find("cube 1"))
    again = Duo(config, sim.body, sim.duo.eyes, world=sim.world)
    again.home()
    it = sim.world.desk().find("cube 1")
    assert folded(sim) and it.foot < 1.0 and hypot(it.x + 80, it.z + 190) < 25.0


def test_no_job_begins_with_something_unknown_in_the_jaws(simulate, config: Config) -> None:
    """As after a crash, and then another job than `duo home`: its first pick would open the jaws on the way, and throw what they hold."""
    sim = simulate([Thing("cube", "cube 1", -80, -190, 0.3)])
    sim.left.pick(sim.duo.desk.find("cube 1"))
    sim.duo.ready()                                                           # this one knows what it holds
    again = Duo(config, sim.body, sim.duo.eyes, world=sim.world)
    with pytest.raises(NotSafe, match="left jaws still hold something"):
        again.ready()
    again.home()
    again.ready()


def test_looking_says_what_an_arm_was_in_front_of(simulate) -> None:
    """The eyes keep such a thing where it was believed to be, and nobody may take that for having seen it."""
    sim = simulate([LOG])
    eyes = sim.duo.eyes.look
    sim.duo.eyes.look = lambda *how, **more: replace(eyes(*how, **more), hidden=("log 1",))
    assert sim.duo.look().things and sim.duo.unseen == ("log 1",)
    sim.duo.eyes.look = eyes
    sim.duo.look()
    assert sim.duo.unseen == ()


def test_home_when_what_it_holds_fits_nowhere(simulate, config: Config, monkeypatch) -> None:
    """Straight down it goes, and both arms come home all the same."""
    sim = simulate([Thing("log", "log 1", -60.0, -190.0, 0.4)], fixed=())
    sim.left.pick(sim.see().find("log 1"))

    def nowhere(*_, **__):
        raise NoWay("no way there")

    monkeypatch.setattr(sim.left, "plan_place", nowhere)
    sim.duo.home()
    assert folded(sim) and sim.left.held is None and is_where(sim, Thing("log", "log 1", -60.0, -190.0, 0.4), mm=6.0)


def test_looking_leaves_out_what_a_hand_holds(simulate) -> None:
    sim = simulate([Thing("log", "log 1", -80, -190, 0.3), Thing("log", "log 2", 40, -210, 1.0)], eyes=1.0)
    sim.left.pick(sim.duo.desk.find("log 1"))
    assert [t.name for t in sim.duo.look().things] == ["log 2"]


def test_open_in_the_simulator(config: Config) -> None:
    desk = Desk((LOG,), config.desk.fixed, kinds=tuple(config.kinds.values()))
    with Duo.open(config, sim=desk) as duo:
        duo.ready()
        assert [t.name for t in duo.look().things] == ["log 1"]
        duo.right.pick(duo.desk.find("log 1"))
        duo.right.place(Place(300, -170, 0.0))
    assert not any(duo.body.state().awake.values())                           # all went well: both folded up, motors off


TOWER = [Thing("log", "near wall", -83, -140, pi / 2, 0.0, "edge"), Thing("log", "far wall", -17, -140, pi / 2, 0.0, "edge"),
         Thing("log", "back", -50, -172, 0.0, 25.0, "edge"), Thing("log", "middle", -48, -142, 0.0, 25.0, "edge"),
         Thing("log", "front", -50, -108, 0.0, 25.0, "edge"), Thing("log", "roof", -65, -140, pi / 2, 50.0, "flat"), Thing("log", "cue", -140, -142, 0.0)]


@pytest.mark.parametrize("arm, ride, share, cue", [("left", "reach", 0.5, None), ("left", "bring", 0.6, "cue"), ("right", "come", 0.5, None)])
def test_a_touch_before_the_push_stops_all_of_it(simulate, arm: str, ride: str, share: float, cue: str | None) -> None:
    """Whichever hand is touched, and on whichever ride: the log stays in the row, both hands go off it, and it is told."""
    sim = simulate(TOWER, eyes=0.3)
    sim.somebody_touches(arm, ride, share, (0, 20, 0))
    with pytest.raises(Bumped) as bump:
        sim.duo.push_and_catch(TOWER[6], TOWER[3])
    assert bump.value.arm == arm and sim.right.held is None
    assert (sim.left.held and sim.left.held.name) == cue
    desk = sim.world.desk()
    assert all(hypot(desk.find(t.name).x - t.x, desk.find(t.name).z - t.z) < 1.0 for t in TOWER[:6])
    sim.duo.home()
    assert folded(sim)


def test_a_touch_while_the_log_is_drawn_out(simulate) -> None:
    """It is in the jaws already: there it stays, and isn't let go of in mid-air."""
    sim = simulate(TOWER, eyes=0.3)
    sim.somebody_touches("right", "draw", 0.7, (0, 20, 0))
    with pytest.raises(Bumped) as bump:
        sim.duo.push_and_catch(TOWER[6], TOWER[3])
    assert bump.value.arm == "right" and sim.right.held.name == "middle" and sim.left.held.name == "cue"
    assert sim.right.squeezes and sim.world.desk().find("middle").foot > 50


def test_a_log_is_pushed_out_of_a_tower_and_caught(simulate, config: Config) -> None:
    """Two walls on edge, three across, a roof: the middle one comes out, and the rest stays where it is."""
    tower = TOWER
    sim = simulate(tower, eyes=0.3)
    caught = sim.duo.push_and_catch(tower[6], tower[3])
    assert caught.ok and not caught.moved and caught.thing == "middle"
    assert sim.left.held.name == "cue" and sim.right.held.name == "middle"
    desk = sim.world.desk()
    assert all(hypot(desk.find(t.name).x - t.x, desk.find(t.name).z - t.z) < 3.0 and abs(desk.find(t.name).foot - t.foot) < 1.0 for t in tower[:3] + tower[4:6])
    assert desk.find("middle").foot > 50
    sim.duo.home()                                                            # lays both down first, wherever there is room
    desk = sim.world.desk()
    assert folded(sim) and all(desk.find(name).foot < 1.0 for name in ("middle", "cue")) and desk.find("middle").up == "edge"


def test_the_catcher_waits_for_a_pusher_that_is_held_up(simulate, config: Config) -> None:
    """A tower close to one arm, so that the other one has to reach across. Both set off at once, and the one with the cue stands still at
    the start for 1.2 s, as long as it takes to wake a joint that sleeps: the two arms met."""
    things = [Thing("log", p.name, p.x + 331, p.z - 58, p.yaw, p.foot, p.up) for p in jenga._parts(config, -1.0)]
    sim = simulate(things)
    pilot, late, nearest = sim.body.loop.pilots["right"], [120], [1e3]
    fly = pilot.fly

    def sleepy(*how):
        if late[0] and pilot.flight.name.endswith("reach"):
            late[0] -= 1
            pilot.stay()
            return None
        return fly(*how)

    def watch(_) -> None:
        q = sim.body.state().q
        nearest[0] = min(nearest[0], sim.duo._arms.between(q["left"], q["right"], open_left=30.0, open_right=30.0)[0])

    pilot.fly = sleepy
    sim.world.every(0.05, watch)
    caught = sim.duo.push_and_catch(sim.duo.desk.find("cue"), sim.duo.desk.find("middle"))
    assert late == [0] and caught.ok and nearest[0] > 10.0


def test_both_hands_at_once(simulate) -> None:
    """Each fetches a log from its own side and sets it down in the middle, where the other one works as well."""
    def things() -> list[Thing]:
        return [Thing("log", "log 1", -120, -140, 0.3), Thing("log", "log 2", 400, -140, 1.2)]

    def jobs(name: str, to: Place):
        def work(hand) -> None:
            hand.pick(hand.desk.find(name))
            hand.place(to)
        return work

    left, right = Place(105, -190, 1.4), Place(165, -185, 1.5)
    sim = simulate(things())
    began = sim.world.t
    jobs("log 1", left)(sim.left)
    sim.left.home()
    jobs("log 2", right)(sim.right)
    one_by_one = sim.world.t - began

    sim = simulate(things())
    began = sim.world.t
    def left_one(hand) -> None:
        jobs("log 1", left)(hand)
        hand.home()                                                           # or it would hover where the other one wants to go
    sim.duo.both(left_one, jobs("log 2", right))
    together = sim.world.t - began
    desk = sim.world.desk()
    assert hypot(desk.find("log 1").x - left.x, desk.find("log 1").z - left.z) < 2.0
    assert hypot(desk.find("log 2").x - right.x, desk.find("log 2").z - right.z) < 2.0
    assert together < 0.8 * one_by_one
    assert not any(a.startswith(("left ", "right ")) and b.startswith(("left ", "right ")) for a, b in sim.touched)
    assert sim.left.body is sim.duo.body


def test_what_goes_wrong_in_one_of_two_programs_comes_out(simulate) -> None:
    sim = simulate([Thing("log", "log 1", -120, -140, 0.3)])
    with pytest.raises(Missed):
        sim.duo.both(lambda hand: hand.pick(Thing("log", "a ghost", -60, -200, 0.3)), lambda hand: hand.home())


def test_passes_by_way_of_the_desk(simulate, config: Config) -> None:
    """Flat to flat and edge to edge: both palms would want the same side of the block, so there is no place for it in the air. One hand lays it
    down between the two arms, and the other one takes it on from there while the first one folds up."""
    log, to = Thing("log", "log 1", 300, -170, 2.0, up="edge"), Place(-60, -180, 0.2, up="edge", kind="log")
    sim = simulate([log, Thing("log", "log 2", 144, -175, 1.5)])               # and one that lies where it would like to
    sim.target = "log 1"
    began = sim.world.t
    landing = sim.duo.pass_across(log, to, giver="right")
    it = sim.world.desk().find("log 1")
    assert hypot(it.x - to.x, it.z - to.z) < 2.0 and it.up == "edge" and not sim.touched
    assert landing.seconds == pytest.approx(sim.world.t - began, abs=0.1) and landing.seconds < 12.0
    assert folded(sim, "right") and sim.left.held is None


def test_home_after_a_miss_beside_something_tall(simulate) -> None:
    """The jaws open again after they have closed on nothing, and now the thumb stands in the room that is kept round a loudspeaker."""
    speaker = Solid("a speaker", 292.6, -135.9, 2.196, 90, 70, 0, 250)
    sim = simulate([Thing("log", "log 9", 420, -150, 0.0)], fixed=[speaker])
    ghost = Thing("log", "log 1", 216.0, -103.4, -1.879)
    sim.duo.desk = Desk((*sim.duo.desk.things, ghost), (*sim.duo.desk.fixed, speaker), kinds=sim.duo.desk.kinds)
    with pytest.raises(Missed):
        sim.right.pick(ghost)
    sim.duo.home()
    assert folded(sim) and not sim.touched


# ------------------------------------------------------------------ home after a stop
TOWER = [Thing("log", "near wall", -83, -140, pi / 2, 0.0, "edge"), Thing("log", "far wall", -17, -140, pi / 2, 0.0, "edge"),
         Thing("log", "back", -50, -172, 0.0, 25.0, "edge"), Thing("log", "middle", -48, -142, 0.0, 25.0, "edge"),
         Thing("log", "front", -50, -108, 0.0, 25.0, "edge"), Thing("log", "roof", -65, -140, pi / 2, 50.0, "flat"), Thing("log", "cue", -140, -142, 0.0)]


class Flag:
    """Somebody says stop when this arm has come so far (0 to 1) into that ride."""

    def __init__(self, sim, arm: str, ride: str, share: float) -> None:
        self.loop, self.at, self.up_now = sim.body.loop, (arm, ride, share), False
        self.loop.stop_flag = self

    def is_up(self) -> bool:
        arm, ride, share = self.at
        f = self.loop.pilots[arm].flight if arm else None
        self.up_now = self.up_now or f is not None and f.name.endswith(f": {ride}") and f.row >= share * (f.rows - 1)
        return self.up_now

    def why(self) -> str:
        return "duo stop"

    def down(self) -> None:
        self.at, self.up_now = ("", "", 0.0), False


def stopped(sim, arm: str, ride: str, share: float, job) -> Desk:
    """Do this until somebody says stop. -> the desk as it is then. What the arms touch is counted from there on."""
    flag = Flag(sim, arm, ride, share)
    with pytest.raises(Stopped):
        job()
    for _ in range(40):
        sim.body.loop.tick()
    flag.down()
    sim.touched.clear()
    return sim.world.desk()


def arm_on_arm(sim) -> bool:
    return any(a.startswith(("left ", "right ")) and b.startswith(("left ", "right ")) for a, b in sim.touched)


@pytest.mark.parametrize(("ride", "share"), [("open", 0.1), ("open", 0.25), ("back off", 0.3), ("back off", 0.7), ("up", 0.2), ("up", 0.8)])
def test_what_stands_where_it_was_to_go_is_left_there(simulate, ride: str, share: float) -> None:
    """On two walls; the stop comes while the hand lets go. It doesn't take the log off them again, nor anything else along."""
    walls = [Thing("log", f"wall {k}", 30 + dx, -190, pi / 2, 0.0, "edge") for k, dx in enumerate((-26, 26))]
    sim = simulate([Thing("log", "log 1", -90, -170, 0.3, up="edge"), *walls])
    sim.target, to = "log 1", Place(30, -190, 0.0, 25.0, "edge")

    def job() -> None:
        sim.left.pick(sim.duo.desk.find("log 1"))
        sim.left.place(to)

    was = stopped(sim, "left", ride, share, job)
    sim.duo.home()
    now = sim.world.desk()
    assert folded(sim) and sim.left.held is None and not sim.touched
    assert all(hypot(a.x - b.x, a.z - b.z, a.foot - b.foot) < 1.5 for a, b in zip(was.things, now.things))
    assert hypot(sim.duo.desk.find("log 1").x - to.x, sim.duo.desk.find("log 1").foot - to.foot) < 1.0, "and both hands know of it"


@pytest.mark.parametrize(("arm", "ride", "share"), [("left", "close", 0.1), ("right", "over", 0.5), ("right", "close", 0.1), ("right", "carry", 0.02),
                                                    ("left", "back", 0.3)])
def test_two_hands_at_one_block_let_go_of_each_other_first(simulate, arm: str, ride: str, share: float) -> None:
    """A stop at the hand-over. One of them opens and goes back the way it came, and only then the other one puts the log down."""
    sim = simulate([Thing("log", "log 1", -60, -190, 0.4)])
    sim.target, fastest = "log 1", [0.0]
    stopped(sim, arm, ride, share, lambda: sim.duo.pass_across(sim.duo.desk.find("log 1"), Place(330, -190, 0.3, up="edge"), giver="left"))
    speed = int(sim.world.model.joint(int(sim.world.model.body("log 1").jntadr[0])).dofadr[0])
    sim.world.every(0.005, lambda world: fastest.append(float(np.linalg.norm(world.data.qvel[speed:speed + 3]))))
    sim.duo.home()
    it = sim.world.desk().find("log 1")
    assert folded(sim) and not arm_on_arm(sim) and it.foot < 1.0 and max(fastest) < 1.5
    assert sim.left.held is sim.right.held is None and hypot(it.x - sim.duo.desk.find("log 1").x, it.z - sim.duo.desk.find("log 1").z) < 25.0


@pytest.mark.parametrize(("arm", "ride", "share"), [("left", "push", 0.5), ("right", "over", 0.5), ("right", "draw", 0.3)])
def test_a_stop_while_one_is_pushed_out_of_a_tower(simulate, arm: str, ride: str, share: float) -> None:
    """The cue is in the tower then, under the roof: it comes out again the way it went in."""
    sim = simulate(TOWER, eyes=0.3)
    was = stopped(sim, arm, ride, share, lambda: sim.duo.push_and_catch(TOWER[6], TOWER[3]))
    sim.duo.home(fresh=True)
    now = sim.world.desk()
    assert folded(sim) and now.find("cue").foot < 1.0
    assert all(hypot(was.find(n).x - now.find(n).x, was.find(n).z - now.find(n).z, was.find(n).foot - now.find(n).foot) < 3.0
               for n in ("near wall", "far wall", "back", "front", "roof"))


def test_home_goes_by_the_desk_as_it_is_now(simulate) -> None:
    """Somebody has laid a log right under the hand that was stopped, and the program has it somewhere else."""
    sim = simulate([Thing("log", "log 1", -130, -150, 0.3), Thing("log", "log 2", 190, -60, 1.7)])

    def job() -> None:
        sim.left.pick(sim.duo.desk.find("log 1"))
        sim.left.place(Place(90, -190, 0.5))

    sim.target = "log 1"
    stopped(sim, "left", "carry", 0.5, job)
    claw = fk(sim.left.q)
    under = sim.left.flown.held.where(claw.P[0], claw.R[0])
    joint = sim.world.model.joint(int(sim.world.model.body("log 2").jntadr[0]))
    sim.world.data.qpos[joint.qposadr[0]:joint.qposadr[0] + 2] += np.array([under.x - 190, -(under.z + 60)]) / 1000
    sim.body.loop.tick()
    was = sim.world.desk().find("log 2")
    assert hypot(was.x - under.x, was.z - under.z) < 5.0
    sim.duo.home(fresh=True)
    it = sim.world.desk().find("log 2")
    assert folded(sim) and not sim.touched and hypot(it.x - was.x, it.z - was.z) < 1.0


def test_a_look_is_kept_and_its_doubts_are_told_once(simulate, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Every picture a job goes by is in its record. And a camera that was pushed a little is told when it is noticed, not with every look."""
    sim, said, clock = simulate([LOG]), [], iter(range(0, 400, 20))
    look, pushed = sim.duo.eyes.look, "The camera has been pushed by about 3 mm: run `duo calibrate camera`."

    def with_a_picture(*how, **more):
        t = next(clock)
        return replace(look(*how, **more), frames=(Frame(np.full((40, 60, 3), 90, np.uint8), t),), doubts=(pushed,) if t >= 20 else ())

    monkeypatch.setattr(sim.duo.eyes, "look", with_a_picture)
    sim.duo.body.tell, sim.duo.body.record = said.append, Record(tmp_path, "looks")
    for _ in range(3):
        sim.duo.look()
    folder = sim.duo.body.record.close("done")
    sim.duo.body.record = Record(tmp_path, "one more")
    sim.duo.look()
    assert said == [pushed]
    assert sorted(f.name for f in folder.glob("*.jpg")) == ["look-01.jpg", "look-02.jpg", "look-03.jpg"]
    assert [f.name for f in sim.duo.body.record.close("done").glob("*.jpg")] == ["look-01.jpg"]
