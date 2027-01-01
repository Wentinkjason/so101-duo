"""Soft touches on the bare desk: a fingertip comes down slowly until the desk holds it up.

Where the arm stops is not where the desk is. By the time the feeler is sure, the finger has pressed for a while, and a printed arm gives:
its joints turn on by up to a centimetre with the finger standing still. So the whole way down is looked at afterwards. In the air the
joints trail what they are told by always the same; from the desk on, by more and more. The desk is where that begins.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from math import degrees, radians
from typing import Any

import numpy as np

from duo.calibrate import Measured
from duo.config import COUNTS_PER_RAD, MEASURED, ArmConfig
from duo.duo import Duo
from duo.errors import Bumped, DriverGone, Dropped, DuoError, NotSafe, NoWay, OutOfReach, ServoError, Stopped
from duo.grip import Grip, Hold
from duo.kinematics import AXLE, Base, fk, ik
from duo.motion import Body, Ride, Until, columns
from duo.pacing import pace
from duo.plan.routes import climb, line, route, timed
from duo.shape import lowest_tips
from duo.world import Solid, overlap

ABOVE, BELOW = 30.0, 35.0
"""mm: from so far over the desk it comes down slowly, and so far under it the way goes on: an arm that isn't calibrated well may think that
the desk is there"""
NEW_ARM = 45.0, 55.0
"""the same for an arm of which nothing but the stops is known: one real one took the desk to be 21 mm higher than it is"""
STEP = 2.5
"""mm from one row of the way down to the next"""
SLOWLY, FEELER = 25.0, 0.7
"""mm/s; and how far a joint may trail, as a share of its measured room, until that counts as the desk"""
AFTERWARDS = 60.0
"""mm straight up when it has felt the desk"""
LEANS = np.radians([0.0, 10.0, 20.0])
"""of the claw: tried in turn, because what is wrong with the wrist only shows when it leans"""
NEAR, FAR = 125.0, 255.0
"""mm from the pan axle: where an arm works"""
BARE, DEEPER = 45.0, 10.0
"""mm round a spot that have to be free of everything; and so far under the desk, as the arm believes it to be, it still has to keep clear of what
stands beside it"""
BUMPS = 3
"""so often it may meet something that the eyes don't know, a cup or a hand, before it takes the desk as it is for not bare enough"""
SPREAD = 1.5
"""mm: heights that differ by more than this from place to place can't be put right by lifting the whole arm"""
IN_THE_AIR, PRESSED, GROWS = 8.0, 2.5, 0.15
"""mm: so much of the way down there has to be before the desk, to know how much the joints trail in the air, and so much after it; and mm
that they trail more for every mm further down, at the least: less than that is no desk"""
STRAY, LIKELY = 2.5, 4.0
"""mm that a touch has to be away from what all the others say to be left out; and how many times as far as they usually are"""
AGREE, EXACT, STANDS, CLEARLY = 1.0, 0.6, 1.5, 10.0
"""mm that touches may differ by, root mean square, and need no better explanation. Else: how exact one of them is, mm; how far from where it is
believed to be a base may stand that lies on the desk, mm; and by how much one explanation has to beat the others, in squares of those"""
GENTLY = 0.7
"""the share of its speed and push that an arm is calibrated at. How it follows may not have been measured yet, and a joint that runs ahead
of its plan when the arm brakes hard looks just like one that has met something"""


@dataclass(frozen=True)
class Touch:
    """One of them."""

    q: np.ndarray
    """(5,) what the joints read when the desk began to hold the finger"""
    y: float
    """how high those joints say the lowest fingertip is then, mm; the truth is 0"""


def touch(duo: Duo, arm: str, x: float, z: float, lean: float) -> Touch | None:
    """Down at 25 mm/s with a soft feeler, stop, 60 mm up. None = nothing felt where the desk had to be by then. Raises OutOfReach, NoWay when
    something stands in the way there, and Bumped when the arm has met what the eyes don't know."""
    nobody_reaches_in(duo)
    hand = duo.hand(arm)
    down, room = _way_down(hand.arm, x, z, lean, *((ABOVE, BELOW) if duo.config.knows(f"arms.{arm}.zero") else NEW_ARM)), hand.room()
    air = room.gaps(down[tip_height(down, hand.arm.base) > -DEEPER], 0.0)[:, :len(room.names)]
    if (air < 0).any():
        name = room.names[int(air.min(0).argmin())]
        raise NoWay(f"{name} stands too near to come down at x {x:.0f}, z {z:.0f}", frozenset([name]))
    claw = fk(down[0])
    over = Grip(claw.P[0], claw.R[0], lean, float(claw.yaw[0]), 0.0, Hold(lean=lean))
    way = route(hand.q, over, hand.arm, room, open_mm=0.0, fall=0)
    slow = pace(down, hand.arm.speed, hand.arm.push, hand=fk(down).P, hand_speed=np.full(len(down), SLOWLY))
    hand.jaws(0.0)
    with ticks_of(hand.body, arm) as ticks:
        over_it = Ride(timed(way, hand.arm, share=0.6), feel=2.0, tol=np.full(5, radians(0.3)), name="over the spot")
        onto_it = Ride(slow, feel=None, until=Until("touch", FEELER), name="down to the desk")
        came, felt = hand.body.wait(hand.body.ride(arm, over_it), hand.body.ride(arm, onto_it))
    up = pace(climb(hand.q, AFTERWARDS, hand.arm), hand.arm.speed / 2, hand.arm.push / 2)
    left, = hand.body.wait(hand.body.ride(arm, Ride(up, feel=2.0, name="up")))
    if met := next((outcome for outcome in (came, left) if outcome.why in ("bump", "stuck")), None):
        raise hand.bumped(met, f"where it was to touch the desk at x {x:.0f}, z {z:.0f}")
    if felt.why != "until":
        return None
    told, read = (np.array(ticks)[:, columns(arm)[what]] for what in ("plan", "at"))
    began = int(np.abs(told - slow[0]).max(1).argmin())
    return contact(told[began:], read[began:], hand.arm.base)


def contact(told: np.ndarray, read: np.ndarray, base: Base) -> Touch | None:
    """Where the desk began to hold the finger, from what the joints were told on the way down and what they read, (n, 5) each, tick by
    tick. None = that isn't to be seen: they don't trail more and more, or they did from the start."""
    deep = -tip_height(told, base)
    end = int(deep.argmax()) + 1
    told, read, deep = told[:end], read[:end], deep[:end]
    trail, best, desk = tip_height(read, base) + deep, np.inf, 0.0
    for bend in np.arange(deep[0] + IN_THE_AIR, deep[-1] - PRESSED, 0.1):           # a level line and a rising one, as near to it as can be
        lines = np.stack([np.ones(end), np.maximum(0.0, deep - bend)], 1)
        (level, grows), *_ = np.linalg.lstsq(lines, trail, rcond=None)
        off = float(((trail - lines @ (level, grows)) ** 2).sum())
        if grows > GROWS and off < best:
            best, desk = off, float(bend)
    if best == np.inf:
        return None
    in_the_air = (told - read)[deep < desk].mean(0)
    q = np.array([np.interp(desk, deep, told[:, j]) for j in range(5)]) - in_the_air
    return Touch(q, float(tip_height(q, base)[0]))


def tip_height(q: np.ndarray, base: Base) -> np.ndarray:
    """(n,) mm over the desk of the lowest point of a closed claw, by these joints, (n, 5) or (5,)."""
    claw, up = fk(q), base.axes[1]
    return claw.P @ up + base.y + (lowest_tips(0.0) @ claw.R.transpose(0, 2, 1) @ up).min(1)


def sort_out(touches: Sequence[Touch], base: Base) -> tuple[list[Touch], list[Touch]]:
    """Those that agree with each other, and those that don't: something lay there, or the finger caught on something. An arm that stands
    higher than it believes, and zeros that are a little off, make the heights differ from place to place, too; so that is taken off first."""
    kept, strays = list(touches), []
    while len(kept) >= 8 and len(strays) < len(touches) // 4:
        y = np.array([t.y for t in kept])
        A = np.column_stack([np.full(len(kept), 10.0), 0.05 * _slopes(kept, base)])      # 10 mm of height, or 0.05 rad of a joint, are usual
        H = A @ np.linalg.solve(A.T @ A + np.eye(4), A.T)
        off = np.abs(y - H @ y) / (1 - np.diag(H))                                 # from what the others say, this one not asked
        worst = int(off.argmax())
        if off[worst] < max(STRAY, LIKELY * float(np.median(off))):
            break
        strays.append(kept.pop(worst))
    return kept, strays


def measure(duo: Duo, arm: str, n: int = 18) -> Measured:
    """`n` spots spread over where this arm works, at different leans, chosen from what the eyes say is bare desk right now.
    Gives the height errors only: what is wrong sideways or outward can't be felt this way (see calibrate.hand)."""
    bumps: list[DuoError] = []
    with gently(duo, arm):
        touches = touches_all_over(duo, arm, n, bumps)
        found = _judged(touches, duo.config.arm(arm), n)
        if bumps:
            found = replace(found, words=f"{found.words}. {len(bumps)} times something was in the way, the last time so: {bumps[-1]}")
        return home_again(duo, arm, replace(found, values=_only_what_was_felt(duo, arm, found.values)))


def _only_what_was_felt(duo: Duo, arm: str, values: Mapping[str, Any]) -> dict[str, Any]:
    """These values without those that touches say nothing about. Where the arm stands goes along when it has been measured, because the table is
    written as a whole. But what a person has typed in stays his: he may move the arm and type it in anew."""
    kept = dict(values)
    if "base" in kept:
        kept["base"] = {key: value for key, value in kept["base"].items() if key == "y" or MEASURED in duo.config.origin.get(f"arms.{arm}.base.{key}", "")}
    return kept


def _slopes(touches: Sequence[Touch], base: Base) -> np.ndarray:
    """(touches, 3) mm of height that a rad more of lift, elbow and wrist makes at each of them."""
    q = np.array([t.q for t in touches])
    return np.stack([(tip_height(q + 1e-3 * np.eye(5)[j], base) - tip_height(q, base)) / 1e-3 for j in (1, 2, 3)], 1)


def _judged(touches: Sequence[Touch], arm: ArmConfig, n: int) -> Measured:
    """What these touches say, as a result; `n` = how many there should have been."""
    base = arm.base
    kept, strays = sort_out(touches, base)
    wrong = np.array([t.y for t in kept])
    if len(wrong) < 5:
        return Measured("touch", {}, float("nan"), "mm", False, f"only {len(wrong)} of {n} spots had any desk to feel: clear it a little")
    off, wrist, values = float(np.median(wrong)), _wrist_off(kept, base), {}
    spread = float(np.abs(wrong - off).max())
    words = f"{len(wrong)} touches, {off:+.1f} mm off"
    if wrist is not None:
        by, left = wrist
        off, spread = float(np.median(left)), float(np.abs(left - np.median(left)).max())
        values = {"zero": (arm.zero - COUNTS_PER_RAD * np.array([0.0, 0.0, 0.0, by, 0.0])).round(1).tolist()}
        words = (f"{len(wrong)} touches: the more the claw leans, the more they differ, by up to {np.ptp(wrong):.1f} mm. So the wrist's zero is "
                 f"{degrees(by):+.1f} degrees off; with that put right they are {off:+.1f} mm off and agree to {spread:.1f} mm")
    elif spread >= SPREAD:
        words += (f", and up to {spread:.1f} mm more from place to place: a joint's zero is off, or more than one. "
                  "`duo calibrate hand` finds out which")
    if strays:
        words += f". Left out, because all the others say otherwise: {'; '.join(_where(t, float(np.median(wrong)), base) for t in strays)}"
    place = {key: round(float(np.degrees(value)) if key in ("turn", "tip_x", "tip_z") else value, 4) for key, value in asdict(base).items()}
    return Measured("touch", {**values, "base": {**place, "y": round(base.y - off, 2)}}, spread, "mm", True, words)


def _wrist_off(touches: Sequence[Touch], base: Base) -> tuple[float, np.ndarray] | None:
    """Is it the wrist's zero, and only that, which makes these heights differ? -> by how much more it should read, rad, and the heights (n,)
    with that put right. None = they agree as it is, or it is something else, or the touches can't tell.

    Heights that grow with the lean point at the wrist. But to the desk a wrong elbow looks nearly the same, only with the whole arm a good deal
    higher or lower. What tells them apart is that the base lies on the desk: an explanation that lifts it by a centimetre isn't one."""
    y, slopes = np.array([t.y for t in touches]), _slopes(touches, base)
    if float(np.std(y)) < AGREE:
        return None
    found = []
    for slope in slopes.T:                        # lift, elbow, wrist
        lines = np.column_stack([np.ones(len(y)), slope]) / EXACT
        (higher, by), *_ = np.linalg.lstsq(np.vstack([lines, [1 / STANDS, 0.0]]), np.r_[-y / EXACT, 0.0], rcond=None)
        left = y + slope * by
        found.append((float((((left + higher) / EXACT) ** 2).sum() + (higher / STANDS) ** 2), float(by), left))
    (lift, *_), (elbow, *_), (wrist, by, left) = found
    fits = float(np.std(left)) < AGREE and abs(float(np.median(left))) < 2 * STANDS
    return (by, left) if fits and wrist + CLEARLY < min(lift, elbow) else None


def _where(touch: Touch, off: float, base: Base) -> str:
    x, _, z = base.to_desk(fk(touch.q).P[0])
    return f"{abs(touch.y - off):.1f} mm {'higher' if touch.y > off else 'lower'} at x {x:.0f}, z {z:.0f}"


def touches_all_over(duo: Duo, arm: str, n: int, bumps: list[DuoError] | None = None) -> list[Touch]:
    """`n` touches where the desk is bare, as far apart as that leaves. What the arm has met on the way goes into `bumps`; after BUMPS of those it
    is fewer."""
    duo.look()
    found: list[Touch] = []
    bumps = [] if bumps is None else bumps
    for x, z, lean in spots(duo, arm, n):
        try:
            felt = touch(duo, arm, x, z, lean)
        except (NoWay, OutOfReach):
            continue
        except IN_THE_WAY as why:
            bumps.append(why)
            if not afresh(duo, why) or len(bumps) == BUMPS:
                break
            continue
        if felt is not None:
            found.append(felt)
        if len(found) == n:
            break
    return found


def spots(duo: Duo, arm: str, n: int) -> Iterator[tuple[float, float, float]]:
    """Bare places (x, z), mm, desk frame, each with a lean: spread evenly, and the next one never far from the last."""
    base, rng = duo.config.arm(arm).base, np.random.default_rng(0)
    way, out = rng.uniform(-1.1, 1.1, 3000), np.sqrt(rng.uniform(NEAR ** 2, FAR ** 2, 3000))
    there = base.to_desk(np.stack([out * np.sin(way), np.zeros(3000), AXLE - out * np.cos(way)], 1))[:, [0, 2]]
    free = np.array([p for p in there if bare(duo, *p, BARE)])
    chosen: list[int] = []
    away = np.full(len(free), np.inf)
    while len(chosen) < min(2 * n, len(free)):    # each time the one that is farthest from all before it
        chosen.append(int(away.argmax()))
        away = np.minimum(away, np.linalg.norm(free - free[chosen[-1]], axis=1))
    first = sorted(chosen[:n], key=lambda k: tuple(free[k]))      # from one side to the other; then the rest, should some not work out
    for k, m in enumerate([*first, *chosen[n:]]):
        yield float(free[m, 0]), float(free[m, 1]), float(LEANS[k % len(LEANS)])


def bare(duo: Duo, x: float, z: float, room: float) -> bool:
    """Is there nothing but desk within so many mm of this place, as far as the last look says?"""
    kinds = tuple({**duo.config.kinds, **{k.name: k for k in duo.desk.kinds}}.values())
    spot, edge = Solid("here", x, z, 0.0, 1.0, 1.0, 0.0, 1.0, round=True), np.array(duo.config.desk.outline)
    along = np.roll(edge, -1, 0) - edge
    inside = (along[:, 0] * (z - edge[:, 1]) - along[:, 1] * (x - edge[:, 0])) / np.linalg.norm(along, axis=1)
    return bool(np.abs(np.sign(inside).sum()) == len(edge) and np.abs(inside).min() > room / 2
                and not any(overlap(spot, s, room) for s in duo.desk.solids(kinds)))


def _way_down(arm: ArmConfig, x: float, z: float, lean: float, above: float = ABOVE, below: float = BELOW) -> np.ndarray:
    """(n, 5) the closed claw straight down onto this spot, from so many mm over it to so many under it, as it is turned when the arm is folded up: its jaws close
    along the arm. Raises OutOfReach."""
    tips, up = lowest_tips(0.0), arm.base.axes[1]
    spot = arm.base.to_arm(np.array([x, 0.0, z]))
    P = spot + 20.0 * up
    for _ in range(4):                            # where its lowest tip is depends a little on which way the arm is turned
        R = fk(ik(P, lean, roll=arm.home[4])[0]).R[0]
        P = spot - R @ tips[(tips @ R.T @ up).argmin()]
    high = np.linspace(above, -below, round((above + below) / STEP) + 1)
    return line(P + high[:, None] * up, np.full(len(high), lean), np.full(len(high), arm.home[4]), arm)


# ------------------------------------------------------------------ what every calibration needs
def nobody_reaches_in(duo: Duo) -> None:
    """Before every touch, carry, closing of the jaws and round of a tour, however short the pause was: a calibration takes minutes, and who reaches
    over the desk in the middle of it doesn't know where the arm goes next. Waits for a hand to go away. Raises NotClear when it stays, or when
    nobody could see one; the arms then hold still where they are. (In the simulator there are no hands.)"""
    duo.body.look_first()
    duo.body.clear()


@contextmanager
def gently(duo: Duo, arm: str) -> Iterator[None]:
    """As long as this lasts, this arm flies at a share of its speed: see GENTLY."""
    hand = duo.hand(arm)
    was = hand.arm
    hand.arm = replace(was, speed=GENTLY * was.speed, push=GENTLY * was.push)
    try:
        yield
    finally:
        hand.arm = was


def home_again(duo: Duo, arm: str, found: Measured) -> Measured:
    """The way home, once the numbers are there. They go into the job's record first. And if something is in the way, that is said with
    them, and doesn't cost them. Only a stop, or an arm that doesn't answer any more, ends everything."""
    keep(duo, arm, found)
    try:
        duo.hand(arm).home()
    except IN_THE_WAY as why:
        return replace(found, words=f"{found.words}. But the {arm} arm isn't folded up again: {why}")
    return found


IN_THE_WAY = Bumped, NoWay, OutOfReach, NotSafe
"""what can go wrong on a way home without anything being broken"""


def afresh(duo: Duo, why: DuoError) -> bool:
    """After `why` has gone wrong in the middle of a calibration: both arms home, and a new look. False = not even that works, so make do
    with what has been measured until now. Raises it again when it was a stop, when an arm doesn't answer any more, or when a hand is over the desk."""
    if isinstance(why, ENDS_IT):
        raise why
    for _ in range(2):
        try:
            duo.home()
            duo.ready(measured=False)
            duo.look()
            return True
        except (Bumped, Dropped):                 # with what it has met right beside it that may happen. By now it has backed off
            continue
        except IN_THE_WAY:
            break
    return False


ENDS_IT = Stopped, DriverGone, ServoError, NotSafe


def keep(duo: Duo, arm: str, found: Measured) -> None:
    """Write a result into the record of the job that is being done, if there is one: whatever happens afterwards, it can be read there."""
    if duo.body.record is not None:
        duo.body.record.note("measured", arm=arm, calibration=found.what, values=found.values, left_over=found.left_over, words=found.words)


@contextmanager
def ticks_of(body: Body, arm: str) -> Iterator[list[np.ndarray]]:
    """As long as this lasts, every tick is kept in this list as well, as a row of numbers: motion.columns(arm) says which is which. The
    job's own record goes on."""
    was = body.record
    both = _Both(was)
    body.record = both
    try:
        yield both.ticks
    finally:
        body.record = was


class _Both:
    """A record that keeps the ticks for somebody, and hands everything on to the real one."""

    def __init__(self, record: Any) -> None:
        self._record, self.ticks = record, []

    def tick(self, row: np.ndarray) -> None:
        self.ticks.append(row)
        if self._record is not None:
            self._record.tick(row)

    def note(self, what: str, **facts: Any) -> None:
        if self._record is not None:
            self._record.note(what, **facts)
