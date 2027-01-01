"""From one pose to another without touching anything.

A route is found in this order: straight up off what is under the hand, over in an arc as high as needed, straight down the last
centimetres. Then everything that isn't needed is taken out of it: detours are straightened and corners rounded for as long as
every part of it keeps its distance (that is where the time was: a hand that swings out to a point and then drops all but stands
still there).

What is blended along the way is the tool point, the lean and the ROLL JOINT, never the heading of the closing line: that says
nothing where the claw is level, and a wrist asked to follow it spins by half a turn in three rows.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import product
from math import ceil, degrees, sqrt

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from duo.config import ArmConfig
from duo.errors import NoWay, OutOfReach
from duo.grip import Grip, Held
from duo.kinematics import AXLE, JOINTS, fk, ik, inside, reach
from duo.pacing import DT, pace
from duo.plan.room import ITS_OWN, Room
from duo.shape import lowest_tips

# ---- how near a way may come to anything, mm. All of it on top of the room that is left round every solid anyway.
LEAST = 2.0
"""air that the careful way keeps while it isn't taking or leaving anything"""
ROOMY, PASSING = 0.3, 12.0
"""a passing hand is fast: it wants so much more air for every mm it is away from where it takes or leaves something, up to PASSING"""
PLENTY = 25.0
"""more air than this is as good as any"""
STANDS = -1.6
"""a block that is set down may come this near to what it stands on or beside: 1 mm of that is the room round every solid"""
# ---- what the careful way looks like
OVER = (60.0, 80.0, 100.0, 120.0, 150.0)
"""how high the tool point goes over the desk, mm: tried in turn"""
HIGH, ASIDE = 110.0, (5.0, 0.15)
"""mm over the desk that the tool point is before a hand that goes home may swing outward; and how far it may be off the vertical until
then: mm, and mm more for every mm that it has risen"""
ALOFT = 1.2
"""rad: a claw that leans more than this isn't beside anything on the desk, so nothing has to be left straight up"""
AT_EASE = 200.0
"""mm from the pan axle: a hand that can't go straight up is drawn toward this"""
JUMPS = 0.5
"""rad from one row to the next, 2.5 mm higher up: that is no way, but two ways for the arm to stand there"""
CLOSE = 8.0
"""the last mm at either end are flown exactly as they were found"""
BACK = np.array([[0.0, -0.46, -0.31, 0.0, 0.0], [0.0, -0.8, -0.2, 0.0, 0.0]])
"""rad: what "up and back with the shoulder" adds to the joints: a little, or more"""
FOLDING = ((0.25, -0.843, 0.693, 0.428), (0.75, -1.149, 1.307, -0.799))
"""into the fold, where the straight line there would dip too low: how far along, and lift, elbow and wrist (rad) there. The elbow draws
the hand in before the wrist turns it up"""
MOST_LEAN = 0.45
"""rad that a claw leans at the most to take something or to leave it"""
SPARE = 0.006
"""rad that every joint stays inside its range"""
STEP = 0.03
"""rad that the busiest joint turns from one row to the next"""
GRID, ASKED = 0.3, 60
"""rad from one pose to the next when every way home is looked at; and how many ways are, until one is clear from end to end"""
# ---- how it is made quick
TOP = 0.93
"""the share of a joint's top speed that is asked of it. With all of it a joint that falls a little behind can't catch up, trails more and
more, and the reflex takes that for a touch"""
GENTLE = 35.0, 7.0
"""mm/s where something is taken or left, and mm/s more for every mm away from there"""
PLACES, CORNER = 14, 0.05
"""so many places on a way are looked at to find its detours, and a corner costs about so many seconds"""
ROWS, WIDE, TURNS = 90, 0.6, 2
"""corners are rounded with so many rows, over so many seconds of way at the most, so many times over"""


Also = Callable[[np.ndarray], np.ndarray]
"""joints (n, 5) -> (n,) yes or no"""


@dataclass(frozen=True)
class Way:
    """A path that has been looked at."""

    q: np.ndarray
    """(m, 5) rad, evenly spread over the way, no clock in it yet"""
    hand: np.ndarray
    """(m, 3) mm, the tool point on every row, arm's frame"""
    keep: tuple[int, int]
    """rows at each end that have to stay exactly as they are (the last centimetres round a thing)"""
    air: float
    """mm, the least room anywhere in the middle part"""
    seconds: float
    """how long it will take at the arm's own speed"""


def route(q0: np.ndarray, to: Grip, arm: ArmConfig, room: Room, *, held: Held | None = None, open_mm: float | None = None,
          rise: float = 20.0, fall: float = 25.0, into: np.ndarray | None = None, also: Also | None = None) -> Way:
    """From joints q0 to a grip, or with `held` to where its block is set down. The first `rise` mm go straight up, the last
    `fall` mm straight down; 0 for an end in the air, where nothing is taken or left. Or else the way ends with the rows of `into`
    (n, 5), just as they are. `also` = what else every pose has to fulfil: keeping clear of the other arm, for one. Raises OutOfReach, or
    NoWay with the names of what is in the way."""
    q1, short = to.joints(arm)
    if short > 0 or not inside(q1, arm.low, arm.high, SPARE)[0]:
        raise OutOfReach(f"the {arm.name} hand doesn't get there" + (f", {short:.0f} mm are missing" if short else ""), short)
    wide = to.width if open_mm is None else open_mm
    there = room.gaps(q1, wide, held)[0] < (0.0 if held is None else STANDS)
    if there.any():
        raise _no_way(f"the {arm.name} hand has no room there", room, there)
    last = np.asarray(into, float) if into is not None else q1[None] if fall == 0 else None
    near = CLOSE if rise else 0.0, CLOSE if fall else 0.0
    if into is not None:
        near = near[0], float(np.linalg.norm(np.ptp(fk(last).P, axis=0)))
    return _first_clear(_over(np.asarray(q0, float), q1, arm, rise, fall, last), arm, room, wide, held, near, also)


def home(q0: np.ndarray, arm: ArmConfig, room: Room, *, open_mm: float = 20.0, out: np.ndarray | None = None,
         also: Also | None = None) -> Way:
    """The way back to the folded pose from ANY pose: up and back with the shoulder first, then fold. The only way home there
    is, for shows, for the calibration and for clearing up after a stop. Looked at like every other route. It may begin with the rows of
    `out` (n, 5), from q0 off something in the air. `also`: see `route`.

    A hand that is low goes as good as straight up first, until it is higher than what usually stands on a desk. Folding swings it outward by
    5 to 9 cm, and what stands there may be taller than it looks from above. Only with something over it does it look for another way.
    And when none of the usual ways is clear, every pose on the way is looked at (`_searched`): that takes about a second, but where there is
    a way home at all, it is found. Only when that finds none either may the hand scrape along its own foot and shoulder: to stay out would be
    no better."""
    q0 = np.asarray(q0, float)
    start, near, why = fk(q0), CLOSE if out is None else float(np.linalg.norm(np.ptp(fk(out).P, axis=0))), None

    def straight_up(q: np.ndarray) -> np.ndarray:
        far = fk(q).P - start.P[0]
        rises = (far[:, 1] > HIGH - start.P[0, 1]) | (np.hypot(far[:, 0], far[:, 2]) < ASIDE[0] + ASIDE[1] * np.maximum(0.0, far[:, 1]))
        return rises if also is None else rises & also(q)

    low = out is None and start.P[0, 1] < HIGH and start.lean[0] < ALOFT
    for scraping in (False, True):
        for fulfils in (straight_up, also) if low else (also,):
            try:
                return _first_clear(_homeward(q0, arm, out), arm, room, open_mm, None, (near, 0.0), fulfils, scraping=scraping)
            except NoWay as no:
                why = no
        if out is None and (q := _searched(q0, arm, room, open_mm, also, scraping)) is not None:
            return _made_quick(q, room.gaps(q, open_mm, far=PLENTY), (CLOSE, 0.0), arm, room, open_mm, None, also)
    raise why


def reached(g: Grip, arm: ArmConfig) -> np.ndarray | None:
    """(5,) the joints for this grip, or None when this arm doesn't get there."""
    q, short = g.joints(arm)
    return q if short == 0 and inside(q, arm.low, arm.high, SPARE)[0] else None


def out_of_reach(g: Grip, arm: ArmConfig, what: str) -> OutOfReach:
    """Why this arm can't do `what` with its claw there: which joint is at its end, and how far out the hand gets at that height, leaning as it does and
    leaning the most. High up that is mostly the wrist, and a claw that leans outward gets farther."""
    (q, short), away = g.joints(arm), float(reach(g.P[0], g.P[2]))
    high = float((arm.base.to_desk(g.P + lowest_tips(g.width) @ g.R.T))[:, 1].min())
    joint = JOINTS[int(np.maximum(arm.low - q, q - arm.high).argmax())]
    out = np.arange(60.0, 360.0, 2.0)
    P = np.array([0.0, 0.0, AXLE]) + (g.P - (0.0, 0.0, AXLE)) * np.column_stack([out / away, np.ones(len(out)), out / away])

    def gets(lean: float) -> np.ndarray:
        q, short = ik(P, lean, yaw=g.yaw, near=arm.home[4])
        return out[(short == 0) & ((q >= arm.low + SPARE) & (q <= arm.high - SPARE))[:, 1:4].all(1)]

    ways = [(lean, gets(lean)) for lean in (g.lean, *([MOST_LEAN] if g.lean < MOST_LEAN - 0.01 else []))]
    words = [f"leaning {degrees(lean):.0f} degrees, {f'from {mm.min():.0f} to {mm.max():.0f} mm out' if len(mm) else 'nowhere'}" for lean, mm in ways]
    return OutOfReach(f"the {arm.name} hand can't {what} {away:.0f} mm out from its axle, {high:.0f} mm up: "
                      f"{'the arm is too short, held like that' if short else f'its {joint} is at the end of its range'}. At that height it gets, {'; '.join(words)}",
                      max(0.0, away - ways[0][1].max(initial=0.0)))


def line(P: np.ndarray, lean: np.ndarray, roll: np.ndarray, arm: ArmConfig) -> np.ndarray:
    """Tool points (n, 3) mm with lean and roll (n,) -> joints (n, 5). Raises OutOfReach."""
    q, short = ik(P, lean, roll=roll)
    missing = float(short.max())
    if missing > 0 or not inside(q, arm.low, arm.high, 0.0).all():
        raise OutOfReach(f"the {arm.name} hand can't fly that line" + (f", {missing:.0f} mm are missing" if missing else ""), missing)
    return q


def timed(way: Way, arm: ArmConfig, *, share: float = 1.0) -> np.ndarray:
    """(n, 5) the way on the clock, one row every pacing.DT: as fast as this arm goes, or with that `share` of its speed and push, but
    gently out of and into the last centimetres round a thing."""
    along = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(way.hand, axis=0), axis=1))]
    away = np.minimum(along if way.keep[0] > 1 else 1e3, along[-1] - along if way.keep[1] > 1 else 1e3)
    gently = GENTLE[0] + GENTLE[1] * np.broadcast_to(away, along.shape)
    return pace(way.q, TOP * share * arm.speed, share * arm.push, hand=way.hand, hand_speed=gently)


def smooth(q: np.ndarray, ok: Callable[[np.ndarray], np.ndarray], speed: np.ndarray, *,
           keep: tuple[int, int] = (0, 0)) -> np.ndarray:
    """Take out detours and round off corners wherever `ok` (rows -> yes or no) allows; of a handful of candidates the quickest.
    Never slower than what came in, never nearer to anything than `ok` lets it.

    First the detours: a dozen places on the way, and between them the shortest chain of straight lines (all joints at once) that
    are ok. Then the corners: every row becomes the middle of its neighbourhood, a wide one where there is room and a narrow one
    where there isn't."""
    push = 4.4 * speed                            # about what an SO-101 has; only to tell which of two ways is the quicker one
    best, least = q, _how_long(_even(q, speed, ROWS), speed, push)
    found = _shortest_chain(np.asarray(q, float), ok, speed, keep)
    for _ in range(TURNS):
        found = _rounded(found, ok, speed, keep)
        seconds = _how_long(found, speed, push)
        if seconds < least:
            best, least = found, seconds
    return _even(best, speed, len(q))


# ------------------------------------------------------------------ the careful way
def _first_clear(ways: Iterator[tuple[np.ndarray, int, int]], arm: ArmConfig, room: Room, wide: float, held: Held | None,
                 near: tuple[float, float], also: Also | None, *, scraping: bool | None = None) -> Way:
    """The first of these that touches nothing, made quick. Each is given as its rows, and how many of them at its beginning and its
    end are the straight pieces off and onto something. near = how many mm of those have to stay as they are.

    scraping = when no way is clear, may the hand scrape along its own foot and shoulder? None = only if it begins close to them, because it has
    to get away from there."""
    def quick(q: np.ndarray, air: np.ndarray, up: int, down: int) -> Way:
        return _made_quick(q, air, (near[0] if up > 1 else 0.0, near[1] if down > 1 else 0.0), arm, room, wide, held, also)

    fewest: np.ndarray | None = None
    scrapes: tuple[np.ndarray, np.ndarray, int, int] | None = None
    bent = False
    for q, up, down in ways:
        if not _stays_inside(q, arm):
            bent = True
            continue
        air = room.gaps(q, wide, held, far=PLENTY)
        allowed = np.full(air.shape, LEAST)
        allowed[:, ITS_OWN] = 0.0                                                 # where its own shoulder is, no eye can be wrong about
        allowed[:up] = np.minimum(allowed[:up], air[0] - 0.3)                     # beside what it leaves: no nearer than it stood
        allowed[len(q) - down:] = np.minimum(allowed[len(q) - down:], air[-1] - 0.3)
        bad = (air < allowed).any(0)
        if not bad.any():
            if also is None or also(q).all():
                return quick(q, air, up, down)
            continue
        if fewest is None or bad.sum() < fewest.sum():
            fewest = bad
        may = air[0, ITS_OWN].min() < PASSING if scraping is None else scraping
        if may and scrapes is None and not np.delete(bad, ITS_OWN).any() and (also is None or also(q).all()):
            scrapes = q, air, up, down
    if scrapes is not None:
        return quick(*scrapes)
    if fewest is None and bent:
        raise NoWay(f"the {arm.name} hand has no way there on which every joint stays inside its range")
    if fewest is None:
        raise NoWay(f"the {arm.name} hand has no clear way past the other arm")
    raise _no_way(f"the {arm.name} hand has no clear way", room, fewest)


def _stays_inside(q: np.ndarray, arm: ArmConfig) -> bool:
    """Is every joint inside its range all along this way? One that hangs outside at the beginning may come in from there, as the loop has it."""
    out = np.maximum(np.maximum(arm.low - q, q - arm.high), 0.0)
    return bool((out - np.minimum.accumulate(out, axis=0)).max() < 1e-6)


def _no_way(what: str, room: Room, bad: np.ndarray) -> NoWay:
    who = dict.fromkeys(name for name, b in zip([*room.names, "the desk"], bad) if b)
    return NoWay(f"{what}: {', '.join(who)} in the way", frozenset(who))


def _over(q0: np.ndarray, q1: np.ndarray, arm: ArmConfig, rise: float, fall: float,
          last: np.ndarray | None) -> Iterator[tuple[np.ndarray, int, int]]:
    """Straight up, over, straight down (or the rows `last` instead), higher each time. In between straight through the joints; or, out of
    the fold, by the poses that lead into it, the last time turned to where it is going before it unfolds at all: past something tall. Or,
    from anywhere else, with the hand drawn in."""
    from_, to = fk(q0), fk(q1)
    folded = from_.lean[0] > ALOFT
    for high in OVER:
        up = q0[None] if folded or rise == 0 else climb(q0, max(rise, high - from_.P[0, 1]), arm)
        down = last if last is not None else q1[None] if to.lean[0] > ALOFT else climb(q1, max(fall, high - to.P[0, 1]), arm)[::-1]
        between = [[]]
        if folded:
            turned = np.r_[down[0][0], q0[1:]]
            between += [_bends(down[0], q0)[::-1], [turned], [turned, *_bends(down[0], turned)[::-1]]]
        elif high > OVER[0]:
            between += [[np.clip(q + back, arm.low, arm.high) for q in (up[-1], down[0])] for back in BACK]
        for poses in between:
            yield np.vstack([up, _through([up[-1], *poses, down[0]])[1:-1], down]), len(up), len(down)


def _homeward(q0: np.ndarray, arm: ArmConfig, out: np.ndarray | None) -> Iterator[tuple[np.ndarray, int, int]]:
    """Straight up off what is under the hand (or out of it, by the rows `out`), back with the shoulder, into the fold; higher each
    time."""
    aloft = fk(q0).lean[0] > ALOFT
    for rise in (25.0, 45.0, 70.0, 100.0, 130.0):
        up = out if out is not None else q0[None] if aloft else climb(q0, rise, arm)
        for back in BACK:
            away = np.clip(up[-1] + back, arm.low, arm.high)
            for bends in ([], _bends(away, arm.home)):
                yield np.vstack([up, _through([up[-1], away, *bends, arm.home])[1:]]), len(up), 1


def _searched(q0: np.ndarray, arm: ArmConfig, room: Room, wide: float, also: Also | None, scraping: bool) -> np.ndarray | None:
    """(n, 5) a way home through poses GRID apart in pan, lift, elbow and wrist, the shortest that comes no nearer to anything than LEAST, or
    than the hand stands to it now: a thing that it is inside of, by what the eyes say, isn't there. None = there is none. The roll turns last,
    when the arm is folded. scraping = its own foot and shoulder don't count."""
    near = np.minimum(LEAST, room.gaps(q0, wide, far=PLENTY)[0] - 0.3)
    near[ITS_OWN] = -np.inf if scraping else np.minimum(near[ITS_OWN], 0.0)

    def clear(q: np.ndarray) -> np.ndarray:
        good = (room.gaps(q, wide, far=PLENTY) >= near).all(1)
        if also is not None:
            good[good] = also(q[good])
        return good

    sides = [np.linspace(low + SPARE, high - SPARE, ceil((high - low) / GRID)) for low, high in zip(arm.low[:4], arm.high[:4])]
    shape = tuple(map(len, sides))
    poses = np.column_stack([*(x.ravel() for x in np.meshgrid(*sides, indexing="ij")), np.full(np.prod(shape), q0[4])])
    poses = np.vstack([poses, q0, [*arm.home[:4], q0[4]]])
    good = clear(poses)
    first, last, number = len(poses) - 2, len(poses) - 1, np.arange(len(poses) - 2).reshape(shape)
    pairs = np.array([(k, end) for end in (first, last) for k in np.flatnonzero(np.abs(poses[:first] - poses[end]).max(1) < 1.5 * GRID)])
    for way in [w for w in product((-1, 0, 1), repeat=4) if w > (0, 0, 0, 0)]:
        here, there = (tuple(slice(max(0, -s * d), n - max(0, s * d)) for d, n in zip(way, shape)) for s in (1, -1))
        pairs = np.vstack([pairs, np.column_stack([number[here].ravel(), number[there].ravel()])])
    pairs = pairs[good[pairs].all(1)]
    long = (np.abs(poses[pairs[:, 0]] - poses[pairs[:, 1]]) / arm.speed).max(1)
    for _ in range(ASKED):
        _, before = dijkstra(csr_matrix((long, (pairs[:, 0], pairs[:, 1])), shape=(len(poses),) * 2), directed=False, indices=first, return_predecessors=True)
        chain = [last]
        while chain[-1] != first:
            if before[chain[-1]] < 0:
                return None
            chain.append(int(before[chain[-1]]))
        chain = chain[::-1]
        blocked = [{a, b} for a, b in zip(chain, chain[1:]) if not clear(_straight(poses[a], poses[b])).all()]
        if not blocked:
            way = _through([*poses[chain], arm.home])
            return way if clear(way[1:]).all() else None
        keep = ~np.any([np.isin(pairs, list(edge)).all(1) for edge in blocked], axis=0)     # between the two something is in the way after all
        pairs, long = pairs[keep], long[keep]
    return None


def _bends(q: np.ndarray, fold: np.ndarray) -> list[np.ndarray]:
    """The poses that lead from q into the fold without a dip: pan and roll a share of the way along."""
    return [np.array([q[0] + share * (fold[0] - q[0]), *bent, q[4] + share * (fold[4] - q[4])]) for share, *bent in FOLDING]


def _through(poses: list[np.ndarray]) -> np.ndarray:
    return np.vstack([poses[0][None], *(_straight(a, b)[1:] for a, b in zip(poses, poses[1:]))])


def _straight(a: np.ndarray, b: np.ndarray, step: float = STEP) -> np.ndarray:
    """All joints at once from one pose to the other, the busiest one turning by at most `step` rad from row to row."""
    n = max(2, ceil(np.abs(b - a).max() / step) + 1)
    return a + (b - a) * np.linspace(0, 1, n)[:, None]


def climb(q: np.ndarray, mm: float, arm: ArmConfig) -> np.ndarray:
    """(n, 5) the tool point straight up from this pose (or down, when mm is below 0), a row every 2.5 mm. The roll stays; the claw leans
    out only as far as it must to get there. Where no lean does, the hand moves to where the arm gets it: in when it is far out, and out when it
    is near, where the wrist would have to bend back farther than it can. And where that is no help either, as with a claw that hangs behind
    its own foot, it ends there: two rows at the least, both of them this pose."""
    claw = fk(q)
    n = max(2, ceil(abs(mm) / 2.5) + 1)
    P = claw.P[0] + np.linspace(0, mm, n)[:, None] * np.array([0.0, 1.0, 0.0])
    axle = np.array([0.0, 0.0, AXLE])
    lean = _leans(P, claw.lean[0], q[4], arm)
    share = 0.01 if reach(P[0, 0], P[0, 2]) > AT_EASE else -0.01
    for _ in range(80):
        lost = np.isnan(lean)
        if not lost.any():
            break
        P[lost] += share * (axle - P[lost]) * (1.0, 0.0, 1.0)
        lean[lost] = _leans(P[lost], claw.lean[0], q[4], arm)
    out = ik(P, np.where(np.isnan(lean), claw.lean[0], lean), roll=q[4])[0]
    out[0] = q
    good = inside(out[1:], arm.low, arm.high, 0.0) & ~np.isnan(lean[1:]) & (np.abs(np.diff(out, axis=0)).max(1) < JUMPS)
    if good.all():
        return out
    return out[:1 + int(good.argmin())] if good[0] else np.stack([q, q])


def _leans(P: np.ndarray, wish: float, roll: float, arm: ArmConfig) -> np.ndarray:
    """(n,) the lean nearest to the one wished for with which the arm really gets each tool point there; nan where there is none."""
    def gets_there(P: np.ndarray, lean: np.ndarray) -> np.ndarray:
        q, short = ik(P, lean, roll=roll)
        return (short == 0) & inside(q, arm.low, arm.high, SPARE)

    lean = np.full(len(P), wish)
    lost = np.flatnonzero(~gets_there(P, lean))
    if len(lost):
        steps = 0.04 * np.repeat(np.arange(1, 31), 2) * np.tile([1.0, -1.0], 30)   # one out, one back, two out, two back, ...
        good = gets_there(np.repeat(P[lost], len(steps), 0), np.tile(wish + steps, len(lost))).reshape(len(lost), -1)
        lean[lost] = np.where(good.any(1), wish + steps[good.argmax(1)], np.nan)
    return lean


# ------------------------------------------------------------------ made quick
def _made_quick(q: np.ndarray, air: np.ndarray, near: tuple[float, float], arm: ArmConfig, room: Room, wide: float,
                held: Held | None, also: Also | None) -> Way:
    """A careful way, smoothed without coming nearer to anything than `_manners` allows. near = mm at either end that stay as they are,
    because something is taken or left there; 0 = there is nothing."""
    def kept(hand: np.ndarray) -> tuple[int, int]:
        return _rows_within(hand, near[0]) if near[0] else 1, _rows_within(hand[::-1], near[1]) if near[1] else 1

    hand = fk(q).P
    least = _manners(air, hand, kept(hand), near)

    def fine(rows: np.ndarray) -> np.ndarray:
        clear = room.clear(rows, wide, held, least=least(fk(rows).P))
        if also is not None:
            clear[clear] = also(rows[clear])
        return clear

    q = smooth(q, fine, arm.speed, keep=kept(hand))
    hand = fk(q).P
    keep = kept(hand)
    middle = room.gaps(q[keep[0]:len(q) - keep[1]], wide, held, far=PLENTY)
    way = Way(q, hand, keep, float(middle.min()) if len(middle) else 0.0, 0.0)
    return replace(way, seconds=len(timed(way, arm)) * DT)


def _manners(air: np.ndarray, hand: np.ndarray, keep: tuple[int, int],
             near: tuple[float, float]) -> Callable[[np.ndarray], np.ndarray]:
    """How much air a quicker way has to leave round each thing, learned from a careful one (its `air`, (rows, things), and its tool
    points `hand`): tool points (n, 3) -> (n, things), mm.

    Never less than the careful way had anywhere between its kept ends. And the farther from the ends, the more: see ROOMY, unless the
    careful way itself came nearer at that distance. The last centimetres between two blocks are no excuse for coming that near to them
    on the way."""
    air = np.minimum(air, PLENTY) - 0.05
    ends = [hand[k] for k, something in zip((0, -1), near) if something]

    def away(P: np.ndarray) -> np.ndarray:
        return np.min([np.linalg.norm(P - end, axis=1) for end in ends], 0) if ends else np.full(len(P), np.inf)

    middle = air[keep[0]:len(air) - keep[1]]
    overall = middle.min(0) if len(middle) else air.min(0)
    at = away(hand)
    order = np.argsort(-at, kind="stable")        # the farthest row first: so the least until here is the least "this far or farther"
    so_far, at = np.minimum.accumulate(air[order], axis=0), -at[order]

    def least(P: np.ndarray) -> np.ndarray:
        far = away(P)
        came = so_far[np.clip(np.searchsorted(at, -far, side="right") - 1, 0, len(at) - 1)]
        return np.maximum(overall, np.minimum(came, np.minimum(LEAST + ROOMY * far, PASSING)[:, None]))
    return least


def _rows_within(hand: np.ndarray, mm: float) -> int:
    """How many rows at the beginning lie within `mm` of the first one."""
    far = np.flatnonzero(np.linalg.norm(hand - hand[0], axis=1) > mm)
    return max(1, int(far[0])) if len(far) else len(hand) // 2


def _length(q: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """(n,) seconds from the first row to each, with the busiest joint at full speed all the time."""
    return np.r_[0.0, np.cumsum((np.abs(np.diff(q, axis=0)) / speed).max(1))]


def _even(q: np.ndarray, speed: np.ndarray, n: int) -> np.ndarray:
    """The same way with n rows, evenly far apart in that measure."""
    u = _length(q, speed)
    k = np.r_[True, np.diff(u) > 1e-9]
    return np.stack([np.interp(np.linspace(0, u[-1], n), u[k], q[k, j]) for j in range(5)], 1)


def _shortest_chain(q: np.ndarray, ok: Callable[[np.ndarray], np.ndarray], speed: np.ndarray, keep: tuple[int, int]) -> np.ndarray:
    """Straight lines instead of detours: of all the lines between PLACES on the way, the quickest chain of those that are ok. They are
    taken to be ok until they are in the quickest chain; only then they are looked at."""
    first, last = keep[0], len(q) - 1 - keep[1]
    u = _length(q, speed)
    at = np.unique(np.searchsorted(u, np.linspace(u[first], u[last], PLACES)).clip(first, last))
    n = len(at)
    if n < 3:
        return q
    cost = np.full((n, n), np.inf)
    for i in range(n):
        cost[i, i + 1:] = (np.abs(q[at[i + 1:]] - q[at[i]]) / speed).max(1) + CORNER
    cost[range(n - 1), range(1, n)] = np.diff(u[at]) + CORNER                      # from one place to the next: along the way itself
    sure = np.eye(n, k=1, dtype=bool)
    while True:
        chain = _quickest(cost)
        asked = [(i, j) for i, j in zip(chain, chain[1:]) if not sure[i, j]]
        if not asked:
            break
        lines = [_straight(q[at[i]], q[at[j]], 2 * STEP)[1:-1] for i, j in asked]
        answers = np.split(ok(np.concatenate(lines)), np.cumsum([len(x) for x in lines])[:-1])
        for (i, j), answer in zip(asked, answers):
            sure[i, j] = answer.all()
            cost[i, j] = cost[i, j] if sure[i, j] else np.inf
    parts = [q[at[i]:at[j] + 1] if j == i + 1 else _straight(q[at[i]], q[at[j]]) for i, j in zip(chain, chain[1:])]
    return np.concatenate([q[:first + 1], *(part[1:] for part in parts), q[last + 1:]])


def _quickest(cost: np.ndarray) -> list[int]:
    """The cheapest way from the first place to the last, only ever forward."""
    n = len(cost)
    total, come_from = np.r_[0.0, np.full(n - 1, np.inf)], np.zeros(n, int)
    for j in range(1, n):
        come_from[j] = (total[:j] + cost[:j, j]).argmin()
        total[j] = total[come_from[j]] + cost[come_from[j], j]
    chain = [n - 1]
    while chain[-1] > 0:
        chain.append(int(come_from[chain[-1]]))
    return chain[::-1]


def _rounded(q: np.ndarray, ok: Callable[[np.ndarray], np.ndarray], speed: np.ndarray, keep: tuple[int, int]) -> np.ndarray:
    """Every row the middle of its neighbourhood, up to WIDE seconds of way across, less where that isn't ok. What is kept stays."""
    u = _length(q, speed)
    first, last = u[keep[0]], u[len(q) - 1 - keep[1]]
    q = _even(q, speed, ROWS)
    u = np.linspace(0, u[-1], ROWS)
    reach = np.clip(np.minimum(u - first, last - u), 0.0, WIDE / 2)
    r, ask = q, reach > 0
    for _ in range(12):
        was, r = r, _middled(_middled(q, u, reach), u, reach / 2)
        ask = ask | (np.abs(r - was).max(1) > 1e-9) & (reach > 0)                # only what has changed is looked at again
        bad = np.zeros(ROWS, bool)
        bad[ask] = ~ok(r[ask])
        if not bad.any():
            return r
        near, ask = np.abs(u[:, None] - u[bad]).min(1), bad
        reach = reach * np.where(near < 0.08, 0.6, np.where(near < 0.2, 0.85, 1.0))
        reach[reach < 0.004] = 0.0
    return q


@njit(cache=True, nogil=True)
def _middled(q: np.ndarray, u: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Each row the mean of the way from `reach` before it to `reach` after it. The rows of `q` lie evenly along `u`."""
    n, step = len(q), u[1] - u[0]
    total, out = np.zeros((n, 5)), q.copy()
    for i in range(1, n):
        for j in range(5):
            total[i, j] = total[i - 1, j] + (q[i, j] + q[i - 1, j]) / 2
    for i in range(n):
        if reach[i] <= 1e-6:
            continue
        out[i] = 0.0
        for sign in (-1.0, 1.0):
            x = min(max((u[i] + sign * reach[i]) / step, 0.0), n - 1.0)
            k = min(int(x), n - 2)
            h = x - k
            for j in range(5):
                out[i, j] += sign * (total[k, j] + h * (q[k, j] + 0.5 * h * (q[k + 1, j] - q[k, j]))) * step / (2 * reach[i])
    return out


@njit(cache=True, nogil=True)
def _how_long(q: np.ndarray, speed: np.ndarray, push: np.ndarray) -> float:
    """About how many seconds this way takes from rest to rest: every joint inside its speed and its push. Quicker to ask than
    motion.pace, and good enough to say which of two ways is the quicker one."""
    n = len(q)
    most = np.full(n, 1e9)                        # the speed along the path, rows a second, squared
    for i in range(1, n - 1):
        for j in range(5):
            slope, bend = abs(q[i + 1, j] - q[i - 1, j]) / 2, abs(q[i + 1, j] - 2 * q[i, j] + q[i - 1, j])
            most[i] = min(most[i], (speed[j] / max(slope, 1e-9)) ** 2, push[j] / max(bend, 1e-9))
    most[0] = most[n - 1] = 0.0
    for back in (False, True):
        for k in range(n - 1):
            a, b = (n - 1 - k, n - 2 - k) if back else (k, k + 1)
            for j in range(5):
                most[b] = min(most[b], most[a] + 2 * push[j] / max(abs(q[b, j] - q[a, j]), 1e-9))
    total = 0.0
    for i in range(n - 1):
        total += 2.0 / max(sqrt(most[i]) + sqrt(most[i + 1]), 1e-6)
    return total
