"""What of a look a plan may build on, and what is better left alone.

The eyes know well where a thing lies. How high it lies they often have to guess: a log that lies 15 mm higher looks 1 % longer. And
not everything they see is building material. So between the look and the plan:

    a stack         whatever belongs to something 40 mm high or more was put up by somebody. It is gone round like a thing that
                    never moves, with room to spare; unless the drawing stands there, a hand of ours has laid something in it during this job,
                    or the job says that stacks may be used
    in the holder   a block in a pocket of the turning holder stays there: shows.wheel knows how to get it out
    a guess         a raised log that no hand of ours has set down may be planned with. But before a hand goes there, two looks have
                    to say the same height, the second one without being told what the first one said
    anybody's guess two looks by the same eyes make the same mistake twice. So nobody goes to a log of which they aren't sure themselves that
                    it lies on the desk, nor to one that lies higher than one log can lift it with nothing to be seen under it: that is how
                    the top of a tower looks. On 76 pictures of real stacks a tidy planned five grabs into one, and with this one grab
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from math import hypot, radians
from typing import TYPE_CHECKING

from duo.config import Config
from duo.world import GUESS, Desk, Kind, Place, Solid, Thing, overlap, same_way_up, solid, stands_on, turned

if TYPE_CHECKING:
    from duo.duo import Duo

STACK = 40.0
"""mm: what has its underside this high belongs to a stack"""
ROUND_A_STACK = 20.0
"""mm of room round a stack. Its lower blocks may stick out, and it falls over when it is touched"""
RAISED, SAME = 3.0, 4.0
"""mm: what lies higher than the first isn't on the desk; two looks that differ by less than the second say the same"""
TWO_UP = 20.0
"""mm: something this high lies on two others or more"""
STILL_THERE, TURNED = 10.0, radians(15.0)
"""mm and rad: seen this near to where it was known to be, it is still there, and as high as it was"""
INTO = 10.0
"""mm: two blocks can't be this deep inside each other. Where it looks like that, one of them lies higher than it is said to"""
DOUBTED = 0.4
"""how sure a thing is that is to be gone round and not touched"""


def first_look(duo: Duo, *, looks: int = 3, say: Callable[[str], None] = lambda line: None) -> Desk:
    """How a job begins: several looks that don't know of each other, and for everything the middle one of the heights they give. One look
    alone is wrong about heights too often: it takes a log for the top of a stack, or, which is worse, the top of a stack for a log. What such a look is
    less good for than others, as in coloured light, is said once."""
    first, heights = duo.look(), {}
    state = duo.body.state() if hasattr(duo, "body") else None
    more = [duo.eyes.look(None, arms=state, frames=1) for _ in range(looks - 1)]
    for doubt in dict.fromkeys(doubt for look in more for doubt in look.doubts if doubt not in getattr(duo, "doubts", ())):
        say(doubt)                                # (those of its own look the Duo has told already)
    for seen in (first, *(look.desk for look in more)):
        for t in first.things:
            there = Place(t.x, t.z, t.yaw, t.foot, t.up, t.kind)
            same = [(o.foot, o.foot_sure) for o in seen.things if _is_at(o, there, duo.config.kinds[t.kind])]
            # In a tower there is one like it two stories below: then it is the one that is nearest in height.
            heights.setdefault(t.name, []).extend(sorted(same, key=lambda one: abs(one[0] - t.foot))[:1])
    middle = {name: sorted(said)[len(said) // 2] for name, said in heights.items()}
    duo.desk = replace(first, things=tuple(replace(t, foot=middle[t.name][0], foot_sure=middle[t.name][1]) for t in first.things))
    return duo.desk


class Trust:
    """One of these goes with a job from its first look to its last."""

    def __init__(self, config: Config, goal: Sequence[Place] = (), *, stacks: bool = False) -> None:
        """goal = the drawing: what stands in it is no stack. stacks = True: take logs from stacks as well."""
        self.config, self.goal, self.use_stacks = config, tuple(goal), stacks
        self._stacks: dict[str, Solid] = {}
        """once a stack, always a stack: the next look may have its height wrong"""
        self._known: dict[str, Place] = {}
        """where things lie whose height is certain: a hand of ours has set them down, or two looks said the same"""
        self._ours: set[str] = set()
        """those of them that our hands have set down"""
        self._said: dict[tuple[str, ...], list[dict[str, float]]] = {}
        """for one or several of the others, how high the looks said they lie that were not told"""
        self._missed: dict[str, list[float]] = {}
        """heights at which a hand has closed on nothing"""
        self._wrong: dict[str, list[float]] = {}
        """heights that nobody believes any more"""
        self._stubborn: set[str] = set()
        """what wouldn't come, however it was tried"""
        self._guessed: set[str] = set()
        """those of the last look whose height is anybody's guess"""
        self._seen, self._clashes = Desk(), {}

    def of(self, desk: Desk) -> Desk:
        """This look as a plan may use it: stacks are fixed things in it, and what isn't to be touched has `sure` below 0.5."""
        desk = replace(desk, things=tuple(self._as_known(t) for t in desk.things), kinds=tuple(self.config.kinds.values()))
        shapes = {t.name: solid(self.config.kinds[t.kind], t) for t in desk.things}
        for pile in _piles(desk.things, shapes) if not self.use_stacks else ():
            if any(t.foot >= STACK or self._was_a_stack(t) for t in pile) and not any(self._in_the_drawing(t) or t.name in self._ours for t in pile):
                for t in pile:
                    s = shapes[t.name]
                    self._stacks[t.name] = Solid(f"the stack with {t.name}", s.x, s.z, s.yaw, s.long + 2 * ROUND_A_STACK, s.wide + 2 * ROUND_A_STACK, 0.0,
                                                 s.foot + s.high, s.round)
        self._seen, self._clashes = desk, _clashes(desk.things, shapes)
        self._guessed = {t.name for t in desk.things if t.foot_sure < GUESS and t.name not in self._stacks and (t.foot < RAISED or t.foot >= TWO_UP and not any(
            stands_on(t, shapes[t.name], o, shapes[o.name]) for o in desk.things if o.name != t.name))}
        loose = tuple(replace(t, sure=min(t.sure, DOUBTED)) if self._untouched(t, desk.fixed) else t for t in desk.things if t.name not in self._stacks)
        return replace(desk, things=loose, fixed=(*desk.fixed, *self._stacks.values()))

    def laid(self, name: str, to: Place) -> None:
        """One of our hands has set it down there: nobody knows better how high it lies."""
        self._forget(name)
        self._missed.pop(name, None)
        self._wrong.pop(name, None)
        self._known[name] = to
        self._ours.add(name)

    def gone_along(self, names: Iterable[str], x: float, z: float) -> None:
        """Somebody has pushed all of these along together, by so many mm, and they lie as high as they lay."""
        self._known |= {name: replace(at, x=at.x + x, z=at.z + z) for name in names if (at := self._known.get(name)) is not None}

    def unclear(self, thing: Thing) -> tuple[str, ...]:
        """Whose height has to be looked at again before a hand goes there: its own if it lies on something, and when it can't be side by side
        with a neighbour, as it is said to be, that one's as well. () = all is clear."""
        names = {thing.name, *self._clashes.get(thing.name, ())}
        guesses = thing.foot >= RAISED and not self._still_there(thing) or len(names) > 1
        return tuple(sorted(names)) if guesses else ()

    def told(self, names: tuple[str, ...], seen: Desk) -> dict[str, float] | None:
        """`seen` comes from eyes that didn't know about these. -> how high they lie, mm, once two looks have said the same, and something that can
        be. None = it is still a guess."""
        there = {n: Place(t.x, t.z, t.yaw, t.foot, t.up, t.kind) for n in names for t in (self._seen.find(n),)}
        others = {t.name for t in self._seen.things} - there.keys()                # one of those may lie right over or under it, turned the same way
        now = {n: next((t for t in seen.things if self._is_at(t, at) and t.name not in others), None) for n, at in there.items()}
        if None in now.values():
            return None
        impossible = _clashes(seen.things, {t.name: solid(self.config.kinds[t.kind], t) for t in seen.things})
        if any(t.name in impossible for t in now.values()):
            return None
        high = {n: t.foot for n, t in now.items()}
        said = self._said.setdefault(names, [{n: at.foot for n, at in there.items()}] if len(names) == 1 else [])
        if any(all(abs(high[n] - before[n]) < SAME for n in names) for before in said):
            for n in names:
                self._known[n] = replace(there[n], foot=high[n])
                self._ours.discard(n)
            return high
        said.append(high)
        return None

    def missed(self, thing: Thing) -> None:
        """A hand was there and has closed on nothing. Once that may be bad luck, so its height is a guess again and no more. The second time
        it is the height."""
        if thing.foot < RAISED or thing.name in self._ours and self._still_there(thing):
            return
        before = self._missed.setdefault(thing.name, [])
        if any(abs(h - thing.foot) < SAME for h in before):
            self.doubt(thing)
        else:
            before.append(thing.foot)
            self._forget(thing.name)

    def doubt(self, thing: Thing) -> None:
        """It isn't as high as that, or nobody can say how high it is: nobody touches it until a look says something else."""
        self._wrong.setdefault(thing.name, []).append(thing.foot)
        self._forget(thing.name)

    def leave(self, name: str) -> None:
        """It won't come, whatever is tried: nobody touches it any more in this job."""
        self._stubborn.add(name)

    def words(self) -> str:
        """What is left alone, as a sentence; "" = nothing."""
        stacks, doubted = sorted(self._stacks), sorted({*self._wrong, *self._guessed})
        said = [f"{', '.join(stacks)} belong{'s' if len(stacks) == 1 else ''} to a stack"] if stacks else []
        said += [f"nobody knows for certain how high {', '.join(doubted)} lie{'s' if len(doubted) == 1 else ''}"] if doubted else []
        said += [f"{', '.join(sorted(self._stubborn))} wouldn't come"] if self._stubborn else []
        return "; ".join(said)

    def _forget(self, name: str) -> None:
        self._known.pop(name, None)
        self._ours.discard(name)
        self._said = {names: said for names, said in self._said.items() if name not in names}

    def _still_there(self, t: Thing) -> bool:
        """Is it where its height was certain? What no hand of ours has laid may have come down since: then it is a guess once more."""
        at = self._known.get(t.name)
        return at is not None and self._is_at(t, at) and (t.name in self._ours or abs(t.foot - at.foot) < SAME)

    def _is_at(self, t: Thing, at: Place) -> bool:
        return _is_at(t, at, self.config.kinds[t.kind])

    def _as_known(self, t: Thing) -> Thing:
        return replace(t, foot=self._known[t.name].foot, foot_sure=1.0) if self._still_there(t) else t

    def _was_a_stack(self, t: Thing) -> bool:
        return t.name in self._stacks or any(hypot(t.x - s.x, t.z - s.z) < STILL_THERE for s in self._stacks.values())

    def _in_the_drawing(self, t: Thing) -> bool:
        return any(self._is_at(t, p) and abs(t.foot - p.foot) < STILL_THERE for p in self.goal)

    def _untouched(self, t: Thing, fixed: Sequence[Solid]) -> bool:
        in_the_holder = (t.foot >= RAISED and self.config.kinds[t.kind].tag is not None
                         and any(s.round and hypot(t.x - s.x, t.z - s.z) < s.long / 2 for s in fixed))
        return in_the_holder or t.name in self._guessed | self._stubborn or any(abs(t.foot - h) < SAME for h in self._wrong.get(t.name, ()))


def _is_at(t: Thing, at: Place, kind: Kind) -> bool:
    """Whatever is said about its height, and also when it leans."""
    return t.kind == at.kind and hypot(t.x - at.x, t.z - at.z) < STILL_THERE and same_way_up(t, at, kind) and turned(t, at, kind) < TURNED


def _piles(things: Sequence[Thing], shapes: dict[str, Solid]) -> list[list[Thing]]:
    """What stands on each other belongs together."""
    piles: list[list[Thing]] = []
    for t in sorted(things, key=lambda t: t.foot):
        below = [pile for pile in piles if any(stands_on(t, shapes[t.name], o, shapes[o.name]) for o in pile)]
        piles = [pile for pile in piles if pile not in below] + [[t, *(o for pile in below for o in pile)]]
    return piles


def _clashes(things: Sequence[Thing], shapes: dict[str, Solid]) -> dict[str, set[str]]:
    """Those that would be inside of each other if they were as high as they are said to be: name -> with whom. One that leans may be."""
    found: dict[str, set[str]] = {}
    for i, t in enumerate(things):
        for o in things[i + 1:]:
            a, b = shapes[t.name], shapes[o.name]
            if not t.tilt and not o.tilt and min(a.foot + a.high, b.foot + b.high) - max(a.foot, b.foot) > INTO and overlap(a, b, -INTO):
                found.setdefault(t.name, set()).add(o.name)
                found.setdefault(o.name, set()).add(t.name)
    return found
