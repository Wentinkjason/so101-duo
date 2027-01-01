"""Two programs, one for each hand, while both arms fly.

Only one of them thinks at a time: it goes on until it waits for its arm, and then it is the other one's turn. So neither has to know that
there is another one, and in the simulator, where time passes only while both of them wait, it comes out the same every time.

Every ride is held against what the other arm still has to fly, and gets the gates that keep the two apart (plan.together). While a hand
thinks out a way, the other arm counts as standing where it will come to rest; and when that is in the way, it waits until the other one
has moved on.
"""
from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from duo.errors import NoWay
from duo.grip import Held
from duo.motion import Body, Outcome, Ride, State, Ticket
from duo.plan import together
from duo.plan.room import Arms

if TYPE_CHECKING:
    from duo.hand import Hand

STEP, AIR = 6, 10.0
"""rows from one pose to the next when two arms are held against each other, and mm there have to be between them"""


@dataclass(frozen=True)
class _Flying:
    """A ride that isn't over yet, as far as anybody has heard."""

    ticket: Ticket
    name: str
    q: np.ndarray
    jaws: float
    held: Held | None


class Turns:
    """Runs two programs side by side."""

    def __init__(self, left: Hand, right: Hand, body: Body, arms: Arms) -> None:
        self._hands, self._body, self._arms = {"left": left, "right": right}, body, arms
        self._loop = getattr(body, "loop", None)
        """the loop, when it only ticks while somebody waits: in the simulator"""
        self._flying: dict[str, list[_Flying]] = {"left": [], "right": []}
        self._turn = threading.Condition()
        self._thinks = ""
        """whose turn it is, "" = nobody's"""
        self._waits: dict[str, Callable[[], bool]] = {}
        """for each program that waits: is it over, what it waits for?"""
        self._given = {"left": 0, "right": 0}
        """how many rides each arm has been given so far"""
        self._busy = set(self._hands)
        """whose program isn't over yet"""

    def run(self, left: Callable[[Hand], None], right: Callable[[Hand], None]) -> None:
        """Until both are over. Raises what went wrong in the left one, or else in the right one."""
        wrong: dict[str, BaseException] = {}

        def program(name: str, work: Callable[[Hand], None]) -> None:
            self._take(name)
            try:
                work(self._hands[name])
            except BaseException as error:        # noqa: BLE001 (it is raised again below, in the caller's own thread)
                wrong[name] = error
            finally:
                with self._turn:
                    self._busy.discard(name)
                    self._thinks = ""
                    self._turn.notify_all()

        for name, hand in self._hands.items():
            hand.body = _Beside(self, name)
        try:
            threads = [threading.Thread(target=program, args=(name, work), name=f"the {name} hand")
                       for name, work in (("left", left), ("right", right))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        finally:
            for hand in self._hands.values():
                hand.body = self._body
        for name in wrong:
            raise wrong[name]

    # ---- whose turn it is
    def _take(self, name: str) -> None:
        with self._turn:
            while self._thinks:
                self._turn.wait()
            self._thinks = name

    def wait(self, name: str, tickets: tuple[Ticket, ...]) -> list[Outcome]:
        """What `Body.wait` does; meanwhile it is the other one's turn."""
        if self._loop is not None:
            self._wait_until(name, lambda: all(self._loop.outcome(ticket) is not None for ticket in tickets))
            outcomes = self._body.wait(*tickets)
        else:
            self._give_up_turn()
            try:
                outcomes = self._body.wait(*tickets)
            finally:
                self._take(name)
        self._flying[name] = [f for f in self._flying[name] if f.ticket not in tickets]
        return outcomes

    def moves_on(self, name: str) -> bool:
        """Wait until the other arm is given something new to fly. False = it won't be: its program is over, or waits for this one."""
        other = "right" if name == "left" else "left"
        if other not in self._busy or getattr(self._waits.get(other), "for_the_other", False):
            return False
        before = self._given[other]

        def moved() -> bool:
            return self._given[other] != before or other not in self._busy

        moved.for_the_other = True
        self._wait_until(name, moved)
        return self._given[other] != before

    def _give_up_turn(self) -> None:
        with self._turn:
            self._thinks = ""
            self._turn.notify_all()

    def _wait_until(self, name: str, over: Callable[[], bool]) -> None:
        """Time passes only while nobody thinks. Whoever has waited long enough first goes on first; when both have, the left one."""
        self._give_up_turn()
        with self._turn:
            self._waits[name] = over
            while True:
                if not self._thinks and len(self._waits) == len(self._busy):
                    first = next((n for n in sorted(self._waits) if self._waits[n]()), None)
                    if first == name:
                        self._thinks = name
                        del self._waits[name]
                        return
                    if first is not None:
                        self._turn.notify_all()
                    elif self._loop is not None:
                        self._loop.tick()
                        continue
                self._turn.wait(0.02)

    # ---- keeping them apart
    def ride(self, arm: str, ride: Ride) -> Ticket:
        """Fly it, with the gates that it needs. Raises NoWay when the other arm comes to rest in the way."""
        name, other = ride.name, "right" if arm == "left" else "left"
        hand, jaws = self._hands[arm], float(np.max(ride.jaws)) if ride.jaws is not None else 20.0
        before = self._flying[other]
        gates = ride.gates
        if before and np.ptp(ride.q, axis=0).max() > 1e-6:
            bad = np.vstack([self._near(other, f.q[::STEP], ride.q[::STEP], (f.jaws, jaws), (f.held, hand.held)) for f in before])
            found = self._in_rows(bad, before)
            if found is None:
                raise NoWay(f"the {other} arm comes to rest in the {arm} one's way")
            gates = (*gates, *found)
        ticket = self._body.ride(arm, replace(ride, gates=gates))
        self._given[arm] += 1
        self._flying[arm].append(_Flying(ticket, name, ride.q, jaws, hand.held if ride.squeeze > 0 else None))
        return ticket

    def _in_rows(self, bad: np.ndarray, before: list[_Flying]) -> tuple[together.Gate, ...] | None:
        """`together.gates`, for rides of which each was looked at from its own first row on."""
        return together.gates(bad, STEP, [(f.name, STEP * len(f.q[::STEP])) for f in before])

    def _near(self, first: str, q: np.ndarray, its: np.ndarray, wide: tuple[float, float], held: tuple[Held | None, Held | None]) -> np.ndarray:
        if first == "left":
            return self._arms.too_near(q, its, least=AIR, open_left=wide[0], open_right=wide[1], held_left=held[0], held_right=held[1])
        return self._arms.too_near(its, q, least=AIR, open_left=wide[1], open_right=wide[0], held_left=held[1], held_right=held[0]).T

    def state(self, name: str) -> State:
        """As it is; but this arm, as long as it flies, where it will come to rest. That is what the other one has to go round."""
        state = self._body.state()
        if not self._flying[name]:
            return state
        ends = self._flying[name][-1].q[-1]
        return replace(state, q={**state.q, name: ends}, rest={**state.rest, name: ends})


class _Beside:
    """The body as one of the two programs sees it."""

    def __init__(self, turns: Turns, name: str) -> None:
        self._turns, self._name = turns, name

    def __getattr__(self, what: str) -> Any:
        return getattr(self._turns._body, what)   # noqa: SLF001 (the two belong together)

    def ride(self, arm: str, ride: Ride) -> Ticket:
        return self._turns.ride(arm, ride)

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        return self._turns.wait(self._name, tickets)

    def moves_on(self) -> bool:
        return self._turns.moves_on(self._name)

    def state(self) -> State:
        return self._turns.state(self._name)
