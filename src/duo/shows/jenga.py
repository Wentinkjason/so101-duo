"""One hand pushes a log out of a small tower, the other one catches it, and the tower stays up.

The tower is a drawing like any other; taking a turn is an act. `perform` builds or mends the tower, takes the turn, and puts it back.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from duo.build import GONE_WRONG, build, drawn
from duo.config import Config
from duo.errors import DuoError, NotSeen, NoWay
from duo.grip import Hold, grip
from duo.kinematics import AXLE, inside
from duo.plan.claws import TAKEN, WAYS, Memory, clear_of, members
from duo.plan.moves import Moves
from duo.plan.order import IN_PLACE, standing
from duo.shows import tidy
from duo.shows.tower import laid_over, site
from duo.trust import Trust, first_look
from duo.world import Desk, Place, Thing, height, outline

if TYPE_CHECKING:
    from duo.duo import Caught, Duo
    from duo.hand import Hand

PAST = 4.0
"""mm the middle of the pushed log ends up past the middle of the far wall: there it balances by itself, and its tail is out from under the
roof"""
NOSE = 9.0
"""mm of the far wall there have to be under its end before it is pushed. With 5 the push takes the tower along and not the log, and the eyes
may be a mm or two off"""
DRAWN = 14.0
"""mm more that it is drawn out before it can go up"""
END = 11.0
"""mm from its end that a hand holds the cue, and the one that is caught"""
OVER = 5.0
"""mm the cue is carried higher than what it pushes"""
UP = 40.0
"""mm a hand has to be able to lift what it holds there: the cue off the desk beside the tower, the other one clear of its neighbours"""
FARTHEST = 345.0
"""mm from its pan axle: no arm gets hold of anything beyond this"""
SPOTS, LOOKED_AT, ROUND_IT = 12, 60, 3.0
"""how many places to lay the caught one down are tried, out of so many, and mm of room round it"""
IN_THE_WAY = 3
"""how many times something is laid aside because a hand can't get by"""
TURNS = np.radians(np.arange(-90.0, 90.0, 15.0))
"""how it may be turned there"""


# ------------------------------------------------------------------ the tower
def drawing(desk: Desk, config: Config) -> list[Place]:
    """Two walls on edge, three across on edge, one flat as a roof, set off to one side: pushed until its middle stands over the far
    wall, the middle log balances there by itself and its tail is out from under the roof. A seventh, the cue, lies flat beside the
    near wall, in line with the one to be pushed. Pushed to the right; to the left where the left hand can't push."""
    why: NoWay | None = None
    memory = Memory(config, desk.fixed)
    for way in (1.0, -1.0):
        try:
            return site(desk, config, _parts(config, way), fits=partial(_both_hands_get_there, memory, way))
        except NoWay as no:
            why = no
    raise NoWay("there is no spot on this desk where one hand can push and the other one catch") from why


def _parts(config: Config, way: float) -> list[Place]:
    """Round (0, 0). way = 1: pushed to the right; -1: to the left."""
    log, away = config.kinds["log"], math.pi / 2
    long, _ = outline(log, "edge")
    wall = long / 2 - 4.5                         # a log laid across has 12 mm of wall under each end
    row = long / 2 - 5.0                          # the two outer ones stand 5 mm in from the ends of the walls
    middle = 0.0                                  # 17.5 mm on either side: 2 more than the finger needs, and 3 more than a thumb that opens by 5
    up, both = height(log, "edge"), ("near wall", "far wall")
    return [Place(-way * wall, 0.0, away, 0.0, "edge", "log", "near wall"),
            Place(way * wall, 0.0, away, 0.0, "edge", "log", "far wall"),
            Place(0.0, -row, 0.0, up, "edge", "log", "back", both),
            Place(way * 2.0, middle, 0.0, up, "edge", "log", "middle", both),      # a little more wall under the end that is pushed out
            Place(0.0, row, 0.0, up, "edge", "log", "front", both),
            Place(-way * 15.0, 0.0, away, 2 * up, "flat", "log", "roof", ("back", "middle", "front")),
            Place(-way * (long + 15.0), middle, 0.0, 0.0, "flat", "log", "cue")]   # 12 mm from the wall: that one may stand a little off


def _both_hands_get_there(memory: Memory, way: float, places: Sequence[Place]) -> bool:
    """Can one hand take the cue by its outer end, lift it and push with it, and can the other one take hold of what comes out? And does
    that come out without running into something that never moves?"""
    at, config = {p.name: p for p in places}, memory.config
    cue, star = at["cue"], at["middle"]
    push = way * (at["far wall"].x - star.x) + PAST
    pusher, catcher = _hands(way)
    outer = -way * (outline(config.kinds["log"], "flat")[0] / 2 - END)
    if _away(config, pusher, cue.x + outer, cue.z) > FARTHEST or _away(config, catcher, star.x + way * push - outer, star.z) > FARTHEST:
        return False                              # most spots fail here, and it costs next to nothing
    if any(memory.stands_there(memory.spot(_as_thing(_moved(star, way * mm)))) for mm in (0.0, push / 2, push, push + DRAWN)):
        return False
    lifted = star.foot + OVER
    pushes = [cue, _moved(cue, 0.0, UP), _moved(cue, 0.0, lifted), _moved(cue, way * (push + 6.0), lifted)]
    catches = [_moved(star, way * push), _moved(star, way * push, star.foot + UP)]
    return (any(all(_reached(config, pusher, p, Hold(outer, side, lean)) for p in pushes) for side in (1, -1) for lean in (0.0, 0.1, 0.17))
            and any(all(_reached(config, catcher, p, Hold(-outer, side, lean)) for p in catches) for side in (1, -1) for lean in (0.0, 0.1, 0.2, 0.3, 0.45)))


def _away(config: Config, hand: str, x: float, z: float) -> float:
    """mm from where this arm turns."""
    axle = config.arm(hand).base.to_desk((0.0, 0.0, AXLE))
    return math.hypot(x - axle[0], z - axle[2])


def _hands(way: float) -> tuple[str, str]:
    """(who pushes, who catches)"""
    return ("left", "right") if way > 0 else ("right", "left")


def _moved(p: Place, x: float, foot: float | None = None) -> Place:
    return replace(p, x=p.x + x, foot=p.foot if foot is None else foot)


def _as_thing(p: Place) -> Thing:
    return Thing(p.kind, p.name, p.x, p.z, p.yaw, p.foot, p.up)


def _reached(config: Config, hand: str, place: Place, hold: Hold) -> bool:
    arm = config.arm(hand)
    q, short = grip(place, config.kinds[place.kind], hold, arm.base).joints()
    return short == 0.0 and bool(inside(q, arm.low, arm.high)[0])


# ------------------------------------------------------------------ the turn
def turn(duo: Duo, *, goal: Sequence[Place] = ()) -> Caught:
    """Push, catch, lay it aside, and the cue back where it was. How far to push is worked out from where the logs lie. Raises NotSeen,
    with everything that is wrong, when the tower isn't as it has to be: better no turn than all of it on the desk. goal = the drawing it
    was built by; else it is laid over what stands there."""
    desk = duo.look()
    goal = {p.name: p for p in goal or drawing(desk, duo.config)}
    who, wrong = _who_is_where(desk, goal, duo.config)
    if wrong:
        raise NotSeen(f"the tower isn't as it has to be for this: {'; '.join(wrong)}")
    cue, star, wall = who["cue"], who["middle"], who["far wall"]
    way = _way(goal)
    duo.ready()
    caught = duo.push_and_catch(cue, star, by=way * (wall.x - star.x) + PAST)
    pusher, catcher = (duo.hand(name) for name in _hands(way))
    if catcher.held is not None:
        rest = replace(duo.desk, things=(*duo.desk.without(star.name).things, replace(star, x=wall.x + way * PAST)))
        _lay_down(catcher, _where_it_can_be_fetched(catcher, rest, star.name, who, goal, duo.config))
    if pusher.held is not None:
        _lay_down(pusher, [goal["cue"], _moved(goal["cue"], -way * 10.0), _moved(goal["cue"], -way * 20.0)])
    for hand in (catcher, pusher):
        hand.home()
    return caught


def _way(goal: dict[str, Place]) -> float:
    return 1.0 if goal["far wall"].x > goal["near wall"].x else -1.0


def _who_is_where(desk: Desk, goal: dict[str, Place], config: Config) -> tuple[dict[str, Thing], list[str]]:
    """Which log stands in which place of the tower, and what is wrong with it, as sentences."""
    who = {name: desk.find(block) for name, block in standing(desk, list(goal.values()), config).items()}
    wrong, log = [], config.kinds["log"]
    others = [t for t in desk.things if t.name not in {w.name for w in who.values()}]
    for name, p in goal.items():
        if name not in who:
            off = min((math.hypot(t.x - p.x, t.z - p.z, t.foot - p.foot) for t in others), default=math.inf)
            wrong.append(f"{name!r} is {off:.0f} mm off or crooked" if off < 25.0 else f"{name!r} is missing")
    if wrong:
        return who, wrong
    on_top = Moves(desk, config).on_it(who["roof"].name)
    if on_top:
        wrong.append(f"{', '.join(sorted(on_top))} lies on the roof")
    way = _way(goal)
    under = way * (who["middle"].x - who["far wall"].x) + log.size[0] / 2 + log.size[2] / 2
    if under < NOSE:
        wrong.append(f"'middle' has only {under:.0f} mm of the far wall under its end")
    return who, wrong


def _where_it_can_be_fetched(hand: Hand, desk: Desk, star: str, who: dict[str, Thing], goal: dict[str, Place], config: Config) -> list[Place]:
    """Where this hand, which holds it by its end and may lean a good deal, could lay it down: on its edge still, or somebody would have to
    turn it. Best where the hand that builds can bring it straight back to the middle of the tower, once the roof is off, with the claw
    leaning as it likes: between the other two there are only 4 mm to spare, and every mm wants its own lean."""
    moves, roofless, t, kind = Moves(desk, config), desk.without(who["roof"].name), desk.find(star), config.kinds["log"]
    memory, middle = moves.memory, _as_thing(goal["middle"])
    there, builder = memory.spot(middle), min(memory.reachable(memory.spot(middle), leaving=True))
    spots = np.unique(memory.parking(t.kind, t.up, hand.name, ROUND_IT)[:, :2], axis=0)
    spots = np.column_stack([np.repeat(spots, len(TURNS), 0), np.tile(TURNS, len(spots))])
    spots = spots[np.argsort(np.hypot(spots[:, 0] - t.x, spots[:, 1] - t.z), kind="stable")]
    rows = np.array([row for o in desk.things if o.name != star for row in memory.spot(o).rows] + [s.rows[0] for _, s in memory.still])
    long, wide = outline(kind, t.up)
    found: list[tuple[int, int, Place]] = []
    for x, z, yaw in spots[clear_of(spots, long / 2 + ROUND_IT, wide / 2 + ROUND_IT, rows).all(1)].tolist():
        spot = Place(x, z, yaw, 0.0, t.up, t.kind)
        if hand.held.claw_for(spot):
            then = Moves(roofless.moved(star, spot), config, memory)
            if builder in then.free_hands(star):
                leans = {WAYS[TAKEN[k]].lean for k in members(memory.same_hold(memory.spot(then.desk.find(star)), there, builder))}
                straight = then.carry(star, goal["middle"]) is not None
                found.append((-len(leans) if straight else 0, len(found), spot))
        if len(found) == LOOKED_AT:
            break
    return [spot for _, _, spot in sorted(found, key=lambda f: f[:2])[:SPOTS]]


def _lay_down(hand: Hand, places: Sequence[Place]) -> None:
    """In the first of these places that this hand gets to with the block as it holds it. Raises NoWay when it is none of them."""
    why: DuoError | None = None
    for p in places:
        try:
            hand.place(p)
            return
        except GONE_WRONG as no:
            why = no
            if hand.held is None:                 # it is down, if not where it was meant to go: the next look says where
                return
    raise NoWay(f"the {hand.name} hand finds no place to lay down what it holds") from why


# ------------------------------------------------------------------ all of it
def perform(duo: Duo, *, turns: int = 1, stacks: bool = False, say: Callable[[str], None] = print) -> list[Caught]:
    """Build it if it doesn't stand, take a turn, put it back together, `turns` times. Ends ready for the next one. A turn that goes wrong is
    one that wasn't caught, and the next one is taken all the same. Raises DuoError when the tower can't be built. turns = 0: only stand it
    up. stacks = True: what stands in a stack may be used as well."""
    goal, caught = _stand_it_up(duo, first_look(duo, say=say), stacks, say), []
    for n in range(turns):
        say(f"turn {n + 1} of {turns}: one hand pushes, the other one catches")
        got = _turn_whatever_comes(duo, goal, stacks, say)
        say("Out of the middle, and caught." if got.ok else "Not caught this time.")
        if got.moved:
            say(f"   {', '.join(got.moved)} moved, and shouldn't have")
        caught.append(got)
        goal = _stand_it_up(duo, duo.look(), stacks, say, was=goal)
    return caught


def _stand_it_up(duo: Duo, seen: Desk, stacks: bool, say: Callable[[str], None], *, was: Sequence[Place] = ()) -> list[Place]:
    """Build what is missing and put right what is not as it has to be. -> the drawing of what stands there then. was = the one it was built by: as
    long as both walls stand, it is mended by that one, and not taken for somebody else's stack beside a new one"""
    config, wrong = duo.config, []
    desk = Trust(config, was, stacks=True).of(seen)
    if was and standing(desk, was, config).keys() >= {"near wall", "far wall"}:
        goal = laid_over(desk, config, was)
    else:
        goal = drawn(partial(drawing, config=config), seen, config, stacks=stacks)
    for _ in range(2):
        report = build(duo, goal, stacks=stacks, say=say)
        if not report.finished:
            raise DuoError(f"the tower doesn't stand: {report.why}")
        at = {p.name: p for p in goal}
        _, wrong = _who_is_where(duo.desk, at, duo.config)
        if not wrong:
            return goal
        say(f"   {'; '.join(wrong)}: once more")
        goal = [_moved(p, _way(at) * IN_PLACE) if p.name == "middle" else p for p in goal]      # so far off it counts as empty
    raise DuoError(f"the tower doesn't stand as it has to: {'; '.join(wrong)}")


def _turn_whatever_comes(duo: Duo, goal: Sequence[Place], stacks: bool, say: Callable[[str], None]) -> Caught:
    """A turn. When a hand misses or is touched, both go home, what they hold is put down, and it wasn't caught."""
    try:
        return _turn_with_room(duo, goal, stacks, say)
    except GONE_WRONG as wrong:
        from duo.duo import Caught

        say(f"   {wrong}")
        duo.home()
        return Caught(False, "", (), 0.0)


def _turn_with_room(duo: Duo, goal: Sequence[Place], stacks: bool, say: Callable[[str], None]) -> Caught:
    """A turn. Where a hand says that something lies in its way, that is laid aside first, and nothing else."""
    for _ in range(IN_THE_WAY):
        try:
            return turn(duo, goal=goal)
        except NoWay as no:
            who = _who_is_where(duo.look(), {p.name: p for p in goal}, duo.config)[0]
            others = duo.desk.without(*(t.name for t in who.values()))
            if not no.blockers & {t.name for t in others.things}:
                raise
            say(f"   {no}: first that has to go")
            if not build(duo, [*goal, *tidy.aside(others, duo.config, keep_free=goal, who=no.blockers)], stacks=stacks, say=say).finished:
                raise
    return turn(duo, goal=goal)
