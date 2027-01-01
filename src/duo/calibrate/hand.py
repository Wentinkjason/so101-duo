"""Is the hand where its joints say? In every direction, for both arms the same way.

A block with a marker is carried about, and the camera looks five times: before; closed on it; lifted; set down, still held; let
go. That tells apart what used to be lumped together:

    before -> closed       what the grip itself moves
    closed (joints say)    the joints' zeros and where the arm stands: the block hasn't moved yet, so the camera is right
    lifted                 the same high up; what disagrees between the two heights is the camera's height, not the arm
    down -> let go         what letting go moves

Twelve carries an arm, three minutes. The zeros, the arm's place and its turn are fitted to all of it together with the desk
touches. Whatever a put-down still misses by goes into the landing map, which is used for put-downs only. After the first four
carries it is fitted once, so that the others don't bat the block about; and in the end three ordinary put-downs show whether it is
true.

The touches alone leave a whole family of zeros that fit them equally well, and whose hands reach up to a centimetre more or less
far out. That is what the carries settle. An upright hand hides the marker of what it holds: there, only the looks before and after
count. They are enough, because the block goes from one place to the other with the claw; but only if the wrist is turned in between,
by half a turn if it can. An arm that stands turned takes the block off to one side and puts it down off to the same side, and as long
as the claw stands the same way to the arm both times, that looks as if nothing were wrong.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from math import atan2, cos, hypot, pi, sin
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from duo.calibrate import Measured
from duo.calibrate.touch import BUMPS, IN_THE_WAY, Touch, afresh, bare, gently, keep, nobody_reaches_in, sort_out, touches_all_over
from duo.config import COUNTS_PER_RAD, ArmConfig, Config
from duo.duo import Duo
from duo.errors import Bumped, Dropped, DuoError, Missed, NotSafe, NotSeen, NoWay, OutOfReach
from duo.eyes.camera import CameraMap, arms_in_picture
from duo.grip import Held, Hold, beside, ease, grip
from duo.hand import EXACTLY, Hand, Job, standing
from duo.kinematics import AXLE, Base, fk, heading
from duo.motion import Body, Outcome, Ride, State, Ticket, Until
from duo.pacing import DT, pace
from duo.plan.room import CLEAR
from duo.plan.routes import climb, reached, route
from duo.shape import lowest_tips
from duo.world import Kind, Place, Thing, corners, height, put

FIRST, CARRIES, TOUCHES, CHECKS = 4, 12, 15, 3
WIDE = 13.0
"""mm of air on either side of the block when the jaws come down round it: a hand nobody has calibrated may be a centimetre off"""
LIFTED = 60.0
"""mm"""
LEANING = 0.9
"""rad: what is wrong with the wrist shows in a claw that leans, and with some luck an overhead camera then sees the marker of what it
holds"""
UPRIGHT, LEANT = (130.0, 245.0), (205.0, 245.0)
"""mm from the pan axle: where a block can be put down and fetched again by a claw that points straight down, and by one that leans"""
ROUND_IT = 50.0
"""mm round a spot that have to be bare"""
MARKER = 0.75
"""a marker is at most so large, as a share of the side it is on"""
RESTS = 0.25
"""seconds the arm stands still before its joints are read and a picture is taken"""
# ---- the fit
JOINTS = ("lift", "elbow", "wrist", "roll")
LANDING = ("finger", "jaws", "ahead", "side")
ROLL = "the roll's zero may be up to 6 degrees off all the same: the jaws hold a block askew as firmly, and then it goes along with them"
"""what is said of every fit: a block that is carried turns as the claw turns, whatever the roll is called. Only as the jaws close does it lie flat
against the finger, and friction spares it that for the last degrees: with the roll 3 to 12 degrees wrong, 3 to 6 were left in the simulator. A
log then comes down 1 to 3 degrees turned, and not beside its place"""
NAMES = (*JOINTS, "x", "z", "turn", "y", "tip_x", "tip_z", "camera", *LANDING)
USUAL = np.array([0.05, 0.05, 0.05, 0.05, 10.0, 10.0, 0.08, 1.0, 0.008, 0.008, 0.04, 1.5, 1.5, 1.5, 1.5])
"""how far each of them may well be from where it starts: rad for joints and angles, mm for places, and the camera's height as a share.
That is all the fit has to go by where the data say nothing"""
SEES, TURNS, FEELS, FALLS = 0.8, 0.02, 0.5, 1.2
"""how exact a look is (mm), and its angle (rad); a touch (mm); and where a block comes to rest when it is let go of (mm)"""
GOOD_MEAN, GOOD_MOST, ACCIDENT = 1.2, 4.0, 3.5
"""mm that the fit may leave over: on average, and at any one spot; and from where on a carry has gone wrong"""


# ---- what ordinary jobs teach
BASE, SAME_ZERO, SAME_BASE = ("x", "z", "turn", "tip_x", "tip_z"), 3.0, np.array([0.5, 0.5, 0.005, 0.005, 0.005])
"""a put-down was made by the arm as it is now if its zeros were within so many counts of these, and its base within so many mm and rad"""
NEWEST, ENOUGH, STRAYS = 200, 20, 1.5
"""so many put-downs are looked at, and so many there have to be; and how far they usually land from each other, mm"""


@dataclass(frozen=True)
class FiveLooks:
    """One carry. Places are (x, z, yaw) by the camera: mm, desk frame, and rad; nan where the hand hid the marker. Joints as read at
    that moment."""

    before: np.ndarray
    closed: np.ndarray
    lifted: np.ndarray
    down: np.ndarray
    after: np.ndarray
    q_closed: np.ndarray
    q_lifted: np.ndarray
    q_down: np.ndarray
    lift: float
    """mm"""
    high: float
    """of the block, mm"""
    flush: float
    """where the block's middle is across the claw when its side lies against the finger, mm"""


# ------------------------------------------------------------------ one carry
def five_looks(duo: Duo, arm: str, x: float, z: float, lean: float, *, side: int = 0) -> FiveLooks:
    """Do it once: take the block with a marker from where it is and set it down at (x, z), square to the arm. `side` (0 to 3) = on which
    of its four sides the finger goes, if it can. Raises NotSeen, Missed, Dropped, Bumped, NoWay, OutOfReach."""
    nobody_reaches_in(duo)
    hand, thing = duo.hand(arm), marked(duo, arm)
    kind, before = duo.config.kinds[thing.kind], _see(duo, thing)
    if before is None:
        raise NotSeen(f"{thing.name} has gone from where it was")
    thing = replace(thing, x=before[0], z=before[1], yaw=before[2])
    held, there, rides = _take(hand, thing, kind, Place(x, z, 0.0, up=thing.up, kind=thing.kind), lean, side)
    _closed(hand, held, rides)
    hand.took(held)
    q_closed, closed = _still(hand), _see(duo, thing, hand)
    _fly(hand, climb(q_closed, LIFTED, hand.arm), held)
    q_lifted = _still(hand)
    lift = float((fk(q_lifted).P[0] - fk(q_closed).P[0]) @ hand.arm.base.axes[1])
    lifted = _see(duo, _in_the_air(held, q_lifted, thing), hand)
    aim = max((g for g in held.claw_for(there) if abs(g.lean - lean) < 0.2 and reached(g, hand.arm) is not None),
              key=lambda g: abs(g.joints(hand.arm)[0][4] - q_lifted[4]), default=None)      # the wrist turned as far as it goes: see above
    if aim is None:
        raise OutOfReach(f"the {arm} hand can't set {thing.name} down there")
    way = route(q_lifted, aim, hand.arm, hand.room(skip=(thing.name,)), held=held)
    _flown(hand, hand.carry(way, held), held)
    q_down, down = _still(hand), _see(duo, put(thing, there), hand)
    lay = hand.leaving(way, held, there, *hand.way_out(held, standing(held.grip, way.q[-1]), hand.room(skip=(thing.name,))))
    hand.body.wait(*hand.fly(replace(lay, rides=lay.rides[1:])))
    hand.held = None
    duo.desk = replace(duo.desk, things=(*duo.desk.things, put(thing, there)))
    hand.home()
    after = _see(duo, put(thing, there))
    hidden = np.full(3, np.nan)
    if after is not None:
        duo.desk = replace(duo.desk, things=tuple(replace(t, x=after[0], z=after[1], yaw=after[2]) if t.name == thing.name else t
                                                  for t in duo.desk.things))
    return FiveLooks(before, *(hidden if seen is None else seen for seen in (closed, lifted, down, after)), q_closed, q_lifted, q_down,
                     lift, height(kind, thing.up), float(held.sits[1][0]))


def _closed(hand: Hand, held: Held, rides: Sequence[Ride]) -> None:
    """Fly these, and the jaws have it. Raises Bumped when it met something on the way, and Missed when they closed on nothing."""
    *came, close = outcomes = hand.body.wait(*(hand.body.ride(hand.name, ride) for ride in rides))
    if (bump := next((k for k, o in enumerate(came) if o.why in ("bump", "stuck")), None)) is not None:
        met = hand.bumped(came[bump], f"on the way to {held.name}", rides[bump])
        hand.back_up(Job("pick", hand.name, tuple(rides)), outcomes, bump)
        raise met
    if close.why != "until":
        hand.jaws(held.grip.width + 2 * WIDE)
        _fly(hand, climb(hand.q, LIFTED, hand.arm), None)
        hand.home()
        raise Missed(f"the {hand.name} jaws closed to {close.jaws:.0f} mm where {held.name} should have been")


def marked(duo: Duo, arm: str) -> Thing:
    """The smallest block with a marker on a square top that this arm can fetch: there is the most room round it. Raises NotSeen."""
    base, found = duo.config.arm(arm).base, []
    for t in duo.desk.things:
        kind = duo.config.kinds[t.kind]
        x, _, z = base.to_arm(np.array([t.x, 0.0, t.z]))
        if kind.tag is not None and kind.size[0] == kind.size[1] and not kind.round and t.up == "flat" and t.foot < 2.0 \
                and UPRIGHT[0] - 15 < hypot(x, z - AXLE) < UPRIGHT[1] + 10:
            found.append((kind.size[1], t.name, t))
    if not found:
        raise NotSeen(f"put a block with a marker on its square top where the {arm} arm can fetch it: a small one is best")
    return min(found)[2]


def _take(hand: Hand, thing: Thing, kind: Kind, there: Place, lean: float, side: int) -> tuple[Held, Place, list[Ride]]:
    """How to take it, with the jaws wide open, so that it can be set down there again with the claw as it is: the hold, the place with its
    yaw, and the rides until the jaws have it."""
    beyond, free, own = [], hand.room(skip=(thing.name,)), hand.room()
    for quarter in range(4):
        it = replace(thing, yaw=thing.yaw + (side + quarter) * pi / 2)
        g = grip(it, kind, Hold(0.0, 1, lean), hand.arm.base)
        over, wide = beside(g, WIDE), g.width + 2 * WIDE
        if reached(g, hand.arm) is None or reached(over, hand.arm) is None or free.below(over.P, over.R, wide)[0] != CLEAR:
            continue
        held = Held(g, it, kind, hand.arm.base)
        square = replace(there, yaw=it.yaw + _out(hand.arm.base, there.x, there.z) - _out(hand.arm.base, it.x, it.z) if lean
                         else _out(hand.arm.base, there.x, there.z) + (side + quarter) * pi / 2)
        try:
            way = route(hand.q, over, hand.arm, own, open_mm=wide)
            if any(abs(c.lean - lean) < 0.2 and reached(c, hand.arm) is not None for c in held.claw_for(square)):
                return held, square, list(hand.taking(way, held, wide).rides[:3])
        except (NoWay, OutOfReach) as no:
            beyond.append(no)
    raise beyond[0] if beyond else OutOfReach(f"the {hand.name} hand can't take {thing.name} and set it down there, leaning like that")


def _out(base: Base, x: float, z: float) -> float:
    """Which way is straight away from the arm here, a yaw."""
    px, _, pz = base.to_arm(np.array([x, 0.0, z]))
    return float(heading(px, pz)) - pi / 2 + base.turn


def _in_the_air(held: Held, q: np.ndarray, thing: Thing) -> Thing:
    claw = fk(q)
    there = held.where(claw.P[0], claw.R[0])
    return replace(thing, x=there.x, z=there.z, foot=max(0.0, there.foot))


def _fly(hand: Hand, q: np.ndarray, held: Held | None) -> None:
    """Slowly along here, with this in the jaws or with nothing. Raises Dropped, Bumped."""
    slow = pace(q, hand.arm.speed * 0.6, hand.arm.push * 0.6)
    how = {"jaws": held.grip.width, "squeeze": ease(held.kind), "until": Until("lost", hand.gone(held.grip.width))} if held else {}
    _flown(hand, Ride(slow, feel=2.0, tol=EXACTLY, settle=0.5, **how), held)


def _flown(hand: Hand, ride: Ride, held: Held | None) -> None:
    """Fly this. Raises Dropped when it came without what it held, and Bumped, a few cm off what it has met: what comes next begins where the arm
    should be by now."""
    outcome, = hand.body.wait(hand.body.ride(hand.name, ride))
    if outcome.why == "until" and held is not None:
        hand.held = None
        raise Dropped(f"{held.name} slipped out of the {hand.name} jaws")
    if outcome.why in ("bump", "stuck"):
        met = hand.bumped(outcome, f"with {held.name} in its jaws" if held else "on its way up")
        hand.back_up(Job("carry", hand.name, (ride,)), [outcome], 0)
        raise met


def _still(hand: Hand) -> np.ndarray:
    """(5,) the joints, when the arm has come to rest."""
    return hand.body.wait(hand.body.ride(hand.name, Ride(np.repeat(hand.q[None], round(RESTS / DT), 0), feel=None, name="stand still")))[0].q


def _see(duo: Duo, thing: Thing, hand: Hand | None = None) -> np.ndarray | None:
    """(3,) where this block is by its marker: x, z, yaw. None = a hand is in front of it, or it isn't there."""
    if hand is not None:
        kind, where = duo.config.kinds[thing.kind], CameraMap(duo.config.camera.map)
        marker = np.array([thing.x, thing.z]) + MARKER * (np.array(corners(kind, thing)) - (thing.x, thing.z))
        top = where.to_pixel(marker, thing.foot + height(kind, thing.up))
        state = hand.body.state()
        mask = arms_in_picture({hand.name: state.q[hand.name]}, duo.config, pad=1.5, jaws={hand.name: state.jaws[hand.name]})
        (u0, v0), (u1, v1) = top.min(0).astype(int), top.max(0).astype(int) + 1
        part = mask[max(0, v0):v1, max(0, u0):u1]
        if not part.size or part.mean() > 0.02:
            return None
    seen = duo.eyes.check(thing)
    return None if seen is None else np.array([seen.x, seen.z, seen.yaw])


# ------------------------------------------------------------------ what it all says
def fit(looks: Sequence[FiveLooks], touches: Sequence[Touch], *, start: Mapping[str, float],
        leave: Collection[str] = ()) -> tuple[dict[str, float], np.ndarray]:
    """Four zeros, the arm's x, z and turn, how high and how crooked its foot stands (two angles), by what share the camera hangs higher
    than its map says, and the landing map. -> the numbers and what is left over at each carry, and then at each touch, mm.

    `start` has where the arm is believed to stand (x, z, y, turn, tip_x, tip_z) and where the lens hangs (lens_x, lens_z, lens_y). The
    zeros come out as what has to be added to what each joint reads, rad. The pan isn't among them: to a camera, a pan whose zero is off
    and an arm that stands turned are one and the same, so the turn has both. `unclear` says what else can't be told apart. Those named
    in `leave` stay as they are at the start."""
    usual = np.where(np.isin(NAMES, list(leave)), 1e-9, USUAL)

    def off(numbers: np.ndarray) -> np.ndarray:
        n = _named(numbers, start)
        return np.concatenate([_looks_off(looks, n, start), _touches_off(touches, n), numbers / usual])

    numbers = _named(least_squares(off, np.zeros(len(NAMES)), x_scale=usual, loss="soft_l1", f_scale=2.5).x, start)
    left = [float(np.nanmean(np.abs(_places_off(look, numbers, start)))) for look in looks]
    return numbers, np.array(left + [abs(float(v)) * FEELS for v in _touches_off(touches, numbers)])


def _spread(looks: Sequence[FiveLooks], touches: Sequence[Touch], numbers: Mapping[str, float], start: Mapping[str, float]) -> np.ndarray:
    """(n, n) how well each of the numbers is known after the fit, and what it has to do with the others: their covariance, each counted in
    what is usual for it. On the diagonal, 1 = no better known than before."""
    at = np.array([numbers[n] - start.get(n, 0.0) for n in NAMES])

    def off(x: np.ndarray) -> np.ndarray:
        return np.concatenate([_looks_off(looks, _named(x, start), start), _touches_off(touches, _named(x, start))])

    here = off(at)
    slopes = np.stack([(off(at + 1e-3 * step) - here) / 1e-3 for step in np.diag(USUAL)], 1)
    return np.linalg.inv(slopes.T @ slopes + np.eye(len(NAMES)))


def unclear(looks: Sequence[FiveLooks], touches: Sequence[Touch], numbers: Mapping[str, float], start: Mapping[str, float]) -> list[str]:
    """Which of the numbers this data can't tell, and which two it can't tell apart, in words."""
    spread = _spread(looks, touches, numbers, start)
    sure = np.sqrt(np.diag(spread))
    alike = np.abs(spread / np.outer(sure, sure)) - np.eye(len(NAMES))
    found = ["the zero of the pan and the turn of the arm are one and the same to a camera: the turn has both", ROLL]
    for i, name in enumerate(NAMES[:10]):
        other = int(alike[i, :10].argmax())
        if min(sure[i], sure[other]) > 0.5 and alike[i, other] > 0.8 and i < other:
            found.append(f"{name} and {NAMES[other]} can't be told apart")
        elif sure[i] > 0.9:
            found.append(f"nothing here says much about {name}")
    return found


def _named(numbers: np.ndarray, start: Mapping[str, float]) -> dict[str, float]:
    return {name: start.get(name, 0.0) + float(value) for name, value in zip(NAMES, numbers)}


def _claw(q: np.ndarray, n: Mapping[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """The claw's tool point (3,) and axes (3, 3) in the desk's frame, if the arm is like this."""
    base = Base(n["x"], n["z"], n["y"], n["turn"], n["tip_x"], n["tip_z"])
    claw = fk(q + np.array([0.0, *(n[joint] for joint in JOINTS)]))
    return base.to_desk(claw.P[0]), base.axes @ claw.R[0]


def _touches_off(touches: Sequence[Touch], n: Mapping[str, float]) -> np.ndarray:
    """(touches,) how high the lowest tip would be, where the truth is 0, by how exact that is."""
    tips, out = lowest_tips(0.0), []
    for touch in touches:
        P, R = _claw(touch.q, n)
        out.append((P[1] + (tips @ R.T)[:, 1].min()) / FEELS)
    return np.array(out)


def _looks_off(looks: Sequence[FiveLooks], n: Mapping[str, float], start: Mapping[str, float]) -> np.ndarray:
    """(numbers,) how far everything that was seen is from where it should have been, each by how exact it is."""
    out = [np.zeros(0)]
    for look in looks:
        places = _places_off(look, n, start) / np.array([SEES, SEES, SEES, FALLS])[:, None]
        headings = _headings_off(look, n) / TURNS
        out += [np.nan_to_num(places).ravel(), np.nan_to_num(headings)]
    return np.concatenate(out)


def _places_off(look: FiveLooks, n: Mapping[str, float], start: Mapping[str, float]) -> np.ndarray:
    """(4, 2) mm, x and z: closed, lifted, down, after. nan where nothing was seen.

    The block sits in the claw with its side against the finger; along the jaws and in depth just as it lay."""
    (P, R), high = _claw(look.q_closed, n), look.high / 2
    sits = R.T @ (np.array([look.before[0], high, look.before[1]]) - P)
    sits[0] = look.flush
    closed, (x, y, z), down = (P + R @ sits for P, R in (_claw(q, n) for q in (look.q_closed, look.q_lifted, look.q_down)))
    higher = n["camera"] * (y + high) / start.get("lens_y", 1e9)
    lifted = np.array([x - (x - start.get("lens_x", 0.0)) * higher, z - (z - start.get("lens_z", 0.0)) * higher])
    after = down[[0, 2]] + landing(n, *down[[0, 2]], _claw(look.q_down, n)[1])
    return np.array([closed[[0, 2]], lifted, down[[0, 2]], after]) - np.array([look.closed[:2], look.lifted[:2], look.down[:2], look.after[:2]])


def _headings_off(look: FiveLooks, n: Mapping[str, float]) -> np.ndarray:
    """(3,) rad: closed, lifted, down. A square block looks the same after every quarter turn."""
    out = []
    last = look.down if np.isfinite(look.down[2]) else look.after
    for q, seen in ((look.q_closed, look.closed), (look.q_lifted, look.lifted), (look.q_down, last)):
        finger = _claw(q, n)[1][:, 0]
        off = atan2(finger[2], finger[0]) - seen[2]
        out.append((off + pi / 4) % (pi / 2) - pi / 4)
    return np.array(out)


def landing(n: Mapping[str, float], x: float, z: float, R: np.ndarray) -> np.ndarray:
    """(2,) mm, x and z: by how much letting go moves a block here, with the claw turned like this."""
    finger, out = R[[0, 2], 0] / np.linalg.norm(R[[0, 2], 0]), float(heading(x - n["x"], z - n["z"]))
    return (n["finger"] * finger + n["jaws"] * np.array([-finger[1], finger[0]])
            + n["ahead"] * np.array([sin(out), -cos(out)]) + n["side"] * np.array([cos(out), sin(out)]))


# ------------------------------------------------------------------ the whole thing
def measure(duo: Duo, arm: str) -> Measured:
    """Touches all over, then twelve carries, then the fit, and three put-downs with the new numbers to see whether they are right."""
    with gently(duo, arm):
        met: list[DuoError] = []
        wrong: list[DuoError] = []
        touches, _ = sort_out(touches_all_over(duo, arm, TOUCHES, met), duo.config.arm(arm).base)
        looks = _carries(duo, arm, touches, wrong)
        if len(looks) < CARRIES // 2 or len(touches) < 6:
            why = f". What went wrong last: {(wrong or met)[-1]}" if wrong or met else ""
            return Measured("hand", {}, float("nan"), "mm", False, f"{len(looks)} carries and {len(touches)} touches are too few{why}{_folded(duo, arm)}")
        found, numbers = judge(duo.config, arm, looks, touches)
        keep(duo, arm, found)
        met += [why for why in wrong if isinstance(why, Bumped)]
        if met:
            found = replace(found, words=f"{found.words}. {len(met)} times something was in the way, the last time so: {met[-1]}")
        wrong.clear()
        landed: list[float] = []
        with corrected(duo, arm, numbers):        # the numbers are there: whatever goes wrong now doesn't cost them
            try:
                for mm in _put_downs(duo, arm, wrong):
                    landed.append(mm)
                why_not = _folded(duo, arm)
            except IN_THE_WAY as why:             # such as a hand over the desk that doesn't go away
                wrong, why_not = [why], ""
    if landed:
        said = f"; put down with these numbers, the block landed {', '.join(f'{mm:.1f}' for mm in landed)} mm from where it was meant to"
    else:
        said = ". But nobody has put anything down with these numbers yet" + (f": {wrong[-1]}" if wrong else "")
    return replace(found, words=found.words + said + why_not)


def _folded(duo: Duo, arm: str) -> str:
    """Both arms home, what one still holds put down first. -> "", or how it stands when that doesn't go, as half a sentence"""
    for n in range(2):
        try:
            duo.home()
            duo.ready(measured=False)
            return ""
        except IN_THE_WAY as why:
            if n or isinstance(why, NotSafe):
                held = duo.hand(arm).held
                return f". And the {arm} arm isn't folded up{f', and holds {held.name}' if held else ''}: {why}. `duo home` brings it there"
    return ""


def _carries(duo: Duo, arm: str, touches: Sequence[Touch], wrong: list[DuoError]) -> list[FiveLooks]:
    """The first few with the hand as it is, the others with what those have told; fewer than CARRIES when the way is barred for good. A new arm,
    whose zeros are only known from its stops, comes down two or three centimetres beside a block: so it goes by its touches first. They leave about
    one, and the jaws come down wider than that."""
    try:
        duo.hand(arm).home()
    except IN_THE_WAY as why:
        if not afresh(duo, why):
            return []
    duo.look()
    places = _places(duo, arm)
    start = starting_from(duo.config, arm)
    felt, _ = fit([], touches if not duo.config.knows(f"arms.{arm}.zero") else [], start=start)
    with corrected(duo, arm, felt) as off:
        looks = _carry_about(duo, arm, places, FIRST, off, wrong)
    if len(looks) < FIRST or len(touches) < 6:
        return looks
    early, _ = fit(looks, touches, start=start)
    with corrected(duo, arm, early) as off:
        return looks + _carry_about(duo, arm, places, CARRIES - FIRST, off, wrong)


def _carry_about(duo: Duo, arm: str, places: Iterator[tuple[float, float, float]], n: int, off: np.ndarray, wrong: list[DuoError]) -> list[FiveLooks]:
    """n carries to the next of these places. `off` = what is added to the joints' readings just now; in the looks they are as they read. One of
    which nothing was seen after the jaws had closed says nothing, and doesn't count. What goes wrong is added to `wrong`; after BUMPS bumps in that,
    it is fewer."""
    looks: list[FiveLooks] = []
    unseen = 0
    for side, (x, z, lean) in enumerate(places):
        try:
            look = five_looks(duo, arm, x, z, lean, side=side % 4)
            unseen = 0
            if np.isfinite([look.closed, look.lifted, look.down, look.after]).any():
                looks.append(replace(look, q_closed=look.q_closed - off, q_lifted=look.q_lifted - off, q_down=look.q_down - off))
        except DuoError as why:                   # this spot doesn't work out: the next one may
            wrong.append(why)
            unseen, bumps = unseen + 1 if isinstance(why, NotSeen) else 0, sum(isinstance(other, Bumped) for other in wrong)
            if unseen == 2 and not looks:
                raise
            if not afresh(duo, why) or unseen == 2 or isinstance(why, Bumped) and bumps >= BUMPS:
                break
        if len(looks) == n:
            break
    return looks


def _put_downs(duo: Duo, arm: str, wrong: list[DuoError]) -> Iterator[float]:
    """mm that the block lands from where it was meant to, each time it is put down like any other. What goes wrong is added to `wrong`."""
    hand, landed = duo.hand(arm), 0
    for x, z, _ in _places(duo, arm):
        try:
            nobody_reaches_in(duo)
            thing = marked(duo, arm)
            hand.pick(thing)
            hand.place(Place(x, z, 0.0, kind=thing.kind))
            hand.home()
        except DuoError as why:
            wrong.append(why)
            if not afresh(duo, why) or sum(isinstance(other, Bumped) for other in wrong) >= BUMPS:
                break
            continue
        if (seen := _see(duo, duo.desk.find(thing.name))) is not None:
            landed += 1
            yield hypot(seen[0] - x, seen[1] - z)
        duo.look()
        if landed == CHECKS:
            break


@contextmanager
def corrected(duo: Duo, arm: str, n: Mapping[str, float]) -> Iterator[np.ndarray]:
    """As long as this lasts, the hand flies as if these numbers were already in the config. -> what is added to the joints' readings."""
    hand, off = duo.hand(arm), np.array([0.0, *(n[joint] for joint in JOINTS)])
    was = hand.arm, hand.body, hand.config
    hand.arm = replace(hand.arm, base=Base(n["x"], n["z"], n["y"], n["turn"], n["tip_x"], n["tip_z"]), low=hand.arm.low + off,
                       high=hand.arm.high + off, home=hand.arm.home + off, landing=np.array([n[key] for key in LANDING]))
    hand.body = _ReadsRight(hand.body, arm, off)
    try:
        yield off
    finally:
        hand.arm, hand.body, hand.config = was


class _ReadsRight:
    """A body of which one arm's joints read as they should: `off` is added to all it reads and taken off all it is told."""

    def __init__(self, body: Body, arm: str, off: np.ndarray) -> None:
        self._body, self._arm, self._off, self._mine = body, arm, off, set()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._body, name)

    def ride(self, arm: str, ride: Ride) -> Ticket:
        ticket = self._body.ride(arm, replace(ride, q=ride.q - self._off) if arm == self._arm else ride)
        self._mine |= {ticket} if arm == self._arm else set()
        return ticket

    def jaws(self, arm: str, mm: float, **how: Any) -> Ticket:
        ticket = self._body.jaws(arm, mm, **how)
        self._mine |= {ticket} if arm == self._arm else set()
        return ticket

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        return [replace(o, q=o.q + self._off) if ticket in self._mine else o for ticket, o in zip(tickets, self._body.wait(*tickets))]

    def state(self) -> State:
        state = self._body.state()
        right = ({name: q + self._off if name == self._arm else q for name, q in some.items()} for some in (state.q, state.rest))
        return replace(state, **dict(zip(("q", "rest"), right)))


def judge(config: Config, arm: str, looks: Sequence[FiveLooks], touches: Sequence[Touch]) -> tuple[Measured, dict[str, float]]:
    """The fit, as it goes into duo.measured.toml, and its numbers as `fit` has them. A carry that none of the others agrees with (the block
    was batted about, or twisted in the jaws) is left out, a quarter of them at the most."""
    a, start, kept = config.arm(arm), starting_from(config, arm), list(looks)
    n, left = fit(kept, touches, start=start)
    while len(kept) > 0.75 * len(looks) and left[:len(kept)].max() > ACCIDENT:
        kept.pop(int(left[:len(kept)].argmax()))
        n, left = fit(kept, touches, start=start)
    sure = np.sqrt(np.diag(_spread(kept, touches, n, start))) * USUAL
    chance = [key for key in LANDING if abs(n[key]) < 2 * sure[NAMES.index(key)]]      # no more than chance: then it is better left at 0
    n, left = fit(kept, touches, start=start, leave=chance)
    zero = a.zero - COUNTS_PER_RAD * np.array([0.0, *(n[joint] for joint in JOINTS)])
    base = {key: round(float(n[key] if key in ("x", "z", "y") else np.degrees(n[key])), 3) for key in ("x", "z", "y", "turn", "tip_x", "tip_z")}
    zeros = ", ".join(f"{joint} {np.degrees(n[joint]):+.1f}" for joint in JOINTS)
    words = (f"{len(kept)} carries and {len(touches)} touches: zeros {zeros} degrees; the arm stands "
             f"{hypot(n['x'] - start['x'], n['z'] - start['z']):.1f} mm and {np.degrees(n['turn'] - start['turn']):+.1f} degrees from where it was")
    if len(kept) < len(looks):
        words += f"; {len(looks) - len(kept)} more carries went wrong and don't count"
    if abs(n["camera"]) > 0.03:
        higher = "higher" if n["camera"] > 0 else "lower"
        words += f"; the camera seems to hang {abs(n['camera']) * start.get('lens_y', 0):.0f} mm {higher} than its map says"
    words += "; " + "; ".join(unclear(kept, touches, n, start))
    good = bool(left.mean() < GOOD_MEAN and left.max() < GOOD_MOST)
    values = {"zero": zero.round(1).tolist(), "base": base, "landing": [round(n[key], 2) + 0.0 for key in LANDING]}
    return Measured("hand", values, float(left.mean()), "mm", good,
                    words if good else f"up to {left.max():.1f} mm are left over, so none of it is written down. {words}"), n


def starting_from(config: Config, arm: str) -> dict[str, float]:
    """Where the fit starts: what the config says about this arm and the camera."""
    base, where = config.arm(arm).base, config.camera.map
    start = {key: getattr(base, key) for key in ("x", "z", "y", "turn", "tip_x", "tip_z")}
    if "height" in where and "below" in where:
        x, z = CameraMap(where).to_desk(np.array(where["below"], float))
        start |= {"lens_x": float(x), "lens_z": float(z), "lens_y": float(where["height"])}
    return start


def _places(duo: Duo, arm: str) -> Iterator[tuple[float, float, float]]:
    """Where to set the block down, one after the other, and with how much lean: eight upright, all over, then four leaning; and some more in
    case not all of them work out."""
    base, rng = duo.config.arm(arm).base, np.random.default_rng(1)
    far: list[tuple[float, float]] = []
    for n in range(3 * CARRIES):
        leaning = (n % CARRIES) >= CARRIES * 2 // 3 - 1      # the one before the first leaning one has to end in its ring, too
        near, out = LEANT if leaning else UPRIGHT
        best: tuple[float, float, float] | None = None
        for _ in range(60):
            way, r = rng.uniform(-1.0, 1.0), rng.uniform(near, out)
            x, _, z = base.to_desk(np.array([r * sin(way), 0.0, AXLE - r * cos(way)]))
            away = min((hypot(x - a, z - b) for a, b in far[-5:]), default=100.0)
            if bare(duo, x, z, ROUND_IT) and (best is None or away > best[0]):
                best = away, float(x), float(z)
        if best is not None:
            far.append(best[1:])
            yield *best[1:], LEANING if (n % CARRIES) >= CARRIES * 2 // 3 else 0.0


def learn(duo: Duo, arm: str) -> Measured:
    """Nothing extra to do: fit the landing map to the put-downs of ordinary jobs, newest first, from the runs folder. Only those count that
    were made with the zeros and the base this arm has now: from the others it would learn a fault that is gone."""
    a, rows, moved = duo.config.arm(arm), [], []
    base = a.base
    here = {"x": base.x, "z": base.z}
    for q, used, miss in _put_downs_on_record(duo.config.runs, a):
        claw, unit = fk(q), np.eye(4)
        x, _, z = base.to_desk(claw.P[0])
        ways = np.stack([landing({**here, **dict(zip(LANDING, one))}, x, z, base.axes @ claw.R[0]) for one in unit], 1)
        rows.append(ways)
        moved.append(ways @ used + miss)          # what it was already sent the other way for counts as well
        if len(rows) == NEWEST:
            break
    if len(rows) < ENOUGH:
        return Measured("learn", {}, float("nan"), "mm", False, f"{len(rows)} put-downs of the {arm} hand are on record: it takes {ENOUGH}")
    A, b = np.concatenate(rows) / STRAYS, np.concatenate(moved) / STRAYS
    found = least_squares(lambda n: np.r_[A @ n - b, n / 1.5], np.zeros(4), loss="soft_l1", f_scale=2.0).x
    left = float(np.sqrt(np.mean((A @ found - b) ** 2)) * STRAYS)
    return Measured("learn", {"landing": [round(float(v), 2) + 0.0 for v in found]}, left, "mm", left < 2 * STRAYS,
                    f"{len(rows)} put-downs of ordinary jobs")


def _made_by(note: Mapping[str, Any], arm: ArmConfig) -> bool:
    """Was this put down by this arm, with the numbers it has now?"""
    if note["arm"] != arm.name or "zero" not in note or "base" not in note:
        return False
    base = np.array([note["base"][key] for key in BASE]) - [getattr(arm.base, key) for key in BASE]
    return bool(np.abs(np.array(note["zero"]) - arm.zero).max() < SAME_ZERO and (np.abs(base) < SAME_BASE).all())


def _put_downs_on_record(runs: Path, arm: ArmConfig) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Of every put-down of this arm, as it is now, that a look came after, the newest first: the joints it ended with, the landing map it was
    made with, and where the block was then, against where it was meant to be, mm."""
    for job in sorted(Path(runs).glob("*/job.json"), reverse=True):
        try:
            notes = json.loads(job.read_text(encoding="utf-8"))["notes"]
        except (OSError, ValueError, KeyError):
            continue
        for k in range(len(notes) - 1, -1, -1):
            note = notes[k]
            look = next((later for later in notes[k + 1:] if later["what"] in ("look", "put down")), None)
            seen = look is not None and look["what"] == "look"
            if note["what"] != "put down" or not seen or note["thing"] not in look["things"] or not _made_by(note, arm):
                continue
            x, z, *_ = look["things"][note["thing"]]
            miss = np.array([x - note["to"]["x"], z - note["to"]["z"]])
            if np.abs(miss).max() < 10.0:         # farther off than that, it wasn't the letting go
                yield np.array(note["q"]), np.array(note["landing"]), miss
