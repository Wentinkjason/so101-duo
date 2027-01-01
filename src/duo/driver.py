"""The process that owns the servo port and flies the arms. Nothing else opens the port.

`duo serve` starts one and keeps it. It runs motion.Loop at high priority and does nothing besides: no pictures, no planning, no
imports after the start. Rides come in and outcomes go out through a pipe; where the arms are now lies in shared memory, so that
asking costs nothing.

When things go wrong:

    the planner dies    the pipe closes; this process brakes, holds, notes how it left the arms, and ends. Motors stay on
    this process dies   the servos finish the last goal they were sent (at full speed 2 to 5 cm of hand; jaws that were told to
                        shut go on shutting) and hold it. The planner sees the pipe close and raises DriverGone
    this process hangs  the same for the servos. The planner gets no new reading and no answer, and raises DriverGone as well
    the servos are silent, or the board's plug is out: this process notes it and ends
    somebody stops it   the stop flag is looked at every fifth tick: both arms hold, rides end as "stopped"
"""
from __future__ import annotations

import atexit
import gc
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import traceback
from collections import OrderedDict
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import TYPE_CHECKING, Any

import numpy as np

from duo.bus import Bus, Health, ServoBus, fault_bits, fault_words, settings_for
from duo.config import Config, save_measured
from duo.errors import DriverGone, ServoError
from duo.guard import PortLock, StopFlag, note_state
from duo.kinematics import JOINTS
from duo.motion import Gate, Loop, Outcome, Ride, State, Ticket, Until, raise_if_stopped

if TYPE_CHECKING:
    from duo.record import Record

READY_IN, ANSWERS_IN = 30.0, 2.0
"""seconds that the process may take to start, and to answer"""
SILENT = 0.25
"""seconds without a new reading after which the planner takes the process for dead"""
STATE_EVERY = 0.1
"""seconds between two writes of state.json"""
TICKS_AT_ONCE = 50
"""rows of the record that are sent together"""
REMEMBERED = 1000
"""outcomes that are kept until somebody asks"""


def open_servos(config: Config, *, calibrated: bool = True) -> Bus:
    """The real servos of this desk, every one with the settings it should have. Raises ServoError when one of them counts from
    another zero than when its arm was calibrated. `calibrated` False = they are about to be, so that doesn't matter."""
    board, arms = config.board, config.arms.values()
    bus = Bus([id for arm in arms for id in arm.ids], serial=board.get("serial"), port=board.get("port"), baud=board["baud"])
    try:
        bus.setup({id: wanted for arm in arms for id, wanted in settings_for(arm.ids).items()})
        if calibrated:
            check_zeros(bus, config)
    except Exception:
        bus.close()
        raise
    return bus


def check_zeros(bus: Bus, config: Config) -> None:
    """A servo adds an offset of its own to what it reads, and keeps it. Another program that calibrates in its own way changes
    it, and from then on every count of that joint means another angle: the hand would go past where it is meant to go, into the
    desk or the other arm. So the offsets are noted once, beside the counts they belong to, and compared at every start."""
    now = {id: found["Homing_Offset"] for id, found in bus.settings(["Homing_Offset"]).items()}
    for name, arm in config.arms.items():
        offsets = tuple(now[id] for id in arm.ids)
        if arm.offsets is None:
            note = "read from the servos at the first start"
            save_measured(config, f"arms.{name}", {"offsets": offsets}, left_over=0, note=note)
            continue
        for id, joint, is_now, was in zip(arm.ids, (*JOINTS, "jaws"), offsets, arm.offsets):
            if is_now != was:
                raise ServoError(f"servo {id} (the {name} arm's {joint}) counts from another zero than when the arm was "
                                 f"calibrated: its offset is {is_now} and was {was}. Another program must have changed it. Put it "
                                 f"back, or measure this arm again, beginning with `duo calibrate limits --arm {name}`")


# ------------------------------------------------------------------ what the planner holds in its hands
class Driver:
    """A motion.Body whose loop runs in a process of its own. Same calls, same meaning."""

    def __init__(self, config: Config, *, open_bus: Callable[[Config], ServoBus] = open_servos) -> None:
        """Take the port lock, start the process, bring all twelve servos' settings to what they should be, wait for the
        first reading (about a second). Moves nothing. Raises PortTaken, ServoError. `open_bus` = how to get at the servos."""
        self.config = config
        context = multiprocessing.get_context("spawn")
        self._pipe, theirs = context.Pipe()
        self._board = _Board(config, context.RawArray("d", _Board.size(config)))
        self._process = context.Process(target=main, args=(theirs, config), name="duo driver",
                                        kwargs={"memory": self._board.memory, "open_bus": open_bus})
        self._process.start()
        theirs.close()
        self._record: Record | None = None
        self._outcomes: OrderedDict[Ticket, Outcome] = OrderedDict()
        self._called_off: dict[Ticket, str] = {}
        self._names: OrderedDict[Ticket, str] = OrderedDict()
        self._gone, self._may_take = "", 3.0
        """why nobody flies the arms any more, "" = somebody does; and how long the process may take to end, seconds"""
        self._one_at_a_time, self._news = threading.Lock(), threading.Condition()
        self._answers: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        threading.Thread(target=self._listen, name="news from the driver", daemon=True).start()
        try:
            self._answer(READY_IN, "did not start")
        except BaseException:
            self._end()
            raise
        atexit.register(self.close)

    @property
    def pid(self) -> int:
        """Number of the process that has the port."""
        return self._process.pid

    # ---- the calls of motion.Body
    def ride(self, arm: str, ride: Ride) -> Ticket:
        """Start it and come back at once. A ride that is given while the arm still flies another follows it."""
        return self._given(self._ask("ride", arm, ride), ride.name)

    def jaws(self, arm: str, mm: float, *, squeeze: float = 0.0, until: Until | None = None, seconds: float = 0.7,
             name: str = "", gates: tuple[Gate, ...] = (), group: str = "") -> Ticket:
        """Move only the jaws, wherever the arm is then. Over as soon as they have arrived or stopped."""
        return self._given(self._ask("jaws", arm, mm, squeeze, until, seconds, name, gates, group), name or "jaws")

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        """Until all of these are over. Raises Stopped or DriverGone; a bump is in the outcome, not an exception."""
        while True:
            with self._news:
                if all(ticket in self._outcomes for ticket in tickets):
                    raise_if_stopped(tickets, self._called_off)
                    return [self._outcomes[ticket] for ticket in tickets]
                unknown = [t for t in tickets if t not in self._outcomes and t not in self._names]
                if unknown:
                    raise ValueError(f"nobody was given ticket {unknown[0]}, or it was too long ago")
                if not self._gone:
                    self._news.wait(0.2)          # not for ever: Ctrl-C has to get through
            self._is_it_alive()                   # (not with the lock in hand, which whoever brings news needs)

    def state(self) -> State:
        """The newest reading, at most one tick old. Costs nothing. Raises DriverGone when no new ones come any more."""
        self._is_it_alive()
        return self._board.read(self._names)

    def wake(self, arm: str) -> None:
        """Motors on, holding right here."""
        self._ask("wake", arm)

    def limp(self, arm: str) -> None:
        """Motors off. Refused (NotSafe) unless the arm is folded up at home."""
        self._ask("limp", arm)

    def hold(self) -> None:
        """Both arms stop where they are, now."""
        self._ask("hold")

    def close(self) -> None:
        """Brake, hold, let go of the port. Motors stay on."""
        atexit.unregister(self.close)
        try:
            self._ask("close")
        except DriverGone:
            pass
        self._end()

    @property
    def record(self) -> Record | None:
        """Where the ticks go: set it when a job begins, None when it is over."""
        return self._record

    @record.setter
    def record(self, record: Record | None) -> None:
        if record is not None:
            self._record = record
        self._ask("record", record is not None)   # by the answer, every tick up to now has come
        self._record = record

    def _is_it_alive(self) -> None:
        """Raises DriverGone if the process has ended, or has given no new reading for SILENT seconds while we looked. (When the
        whole computer has stood still, we may be the first to go on. And before its first reading it is only starting.)"""
        end = None
        while not self._gone and 0 < self._board.written() < time.perf_counter() - SILENT:
            end = end or time.perf_counter() + SILENT
            if time.perf_counter() > end:
                self._gone = "the process that flies the arms hangs; the servos hold the last goal they were sent"
                self._may_take = 0.3
            time.sleep(0.005)
        if self._gone:
            raise DriverGone(self._gone)

    # ---- talking to the process
    def _ask(self, what: str, *how: object) -> Any:
        """Ask for one thing and wait for the answer, which takes about a millisecond."""
        self._is_it_alive()                       # a long ride would get stuck half way in the pipe of one that hangs
        with self._one_at_a_time:
            if self._gone:
                raise DriverGone(self._gone)
            try:
                self._pipe.send((what, how))
            except OSError:
                pass                              # the listener finds out why
            return self._answer()

    def _answer(self, limit: float = ANSWERS_IN, otherwise: str = "doesn't answer; the servos hold the last goal") -> Any:
        """What the process says. None within `limit` seconds: then it is taken for dead, since an answer that came later would
        be taken for the answer to the next question."""
        end = time.perf_counter() + limit
        while True:
            try:
                kind, value = self._answers.get(timeout=0.1)      # not for longer: Ctrl-C has to get through
                break
            except queue.Empty:
                self._is_it_alive()
                if time.perf_counter() > end:
                    self._gone = f"the process that flies the arms {otherwise}"
                    raise DriverGone(self._gone) from None
        if kind == "refused":
            raise value
        return value

    def _given(self, ticket: Ticket, name: str) -> Ticket:
        with self._news:
            self._names[ticket] = name or f"ride {ticket}"
            while len(self._names) > REMEMBERED:
                self._names.popitem(last=False)
        return ticket

    def _listen(self) -> None:
        """Runs beside everything else, so that the process never has to wait for us to read what it says."""
        while True:
            try:
                kind, value = self._pipe.recv()
            except (EOFError, OSError):
                break
            if kind == "over":
                ticket, outcome, called_off = value
                with self._news:
                    self._outcomes[ticket] = outcome
                    if called_off:
                        self._called_off[ticket] = called_off
                    while len(self._outcomes) > REMEMBERED:
                        self._called_off.pop(self._outcomes.popitem(last=False)[0], None)
                    self._news.notify_all()
            elif kind == "ticks":
                if (record := self._record) is not None:
                    for row in value:
                        record.tick(row)
            elif kind == "gone":                  # it still has to note how the arms stand, but nobody needs to wait for that
                with self._news:
                    self._gone = value
                    self._news.notify_all()
            else:
                self._answers.put((kind, value))
        with self._news:
            self._gone = self._gone or "the process that flies the arms has ended; the servos hold the last goal they were sent"
            self._news.notify_all()
        self._answers.put(("refused", DriverGone(self._gone)))

    def _end(self) -> None:
        """Close the pipe, which ends the process if nothing else has, and wait until it is gone."""
        self._pipe.close()
        self._process.join(self._may_take)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(3.0)


# ------------------------------------------------------------------ the process itself
def main(pipe: Connection, config: Config, *, memory: Any = None, open_bus: Callable[[Config], ServoBus] = open_servos) -> None:
    """What the process runs: open the bus, build the loop, tick until the pipe closes. Writes `state.json` into the runs folder
    ten times a second: folded or out over the desk, what the jaws read and what they were told."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl-C is for the program that asked. It knows how to stop us
    _hurry()
    clerk, lock = _Clerk(pipe, config), PortLock(config.runs)
    bus = None
    try:
        lock.take()
        bus = open_bus(config)
        loop = Loop(bus, config, stop=StopFlag(config.runs))
    except Exception as why:                      # whatever it is, the one who asked has to hear of it
        if bus is not None:
            bus.close()
        lock.release()
        clerk.say("refused", why)
        clerk.finish()
        return
    board = _Board(config, memory) if memory is not None else None
    if board is not None:
        board.write(loop)
    clerk.say("answer", None)
    gc.collect()
    gc.freeze()
    ended = "the program that flew the arms has ended"
    try:
        _run(pipe, loop, clerk, board)
    except Exception as why:                      # silent servos, a pulled plug, a mistake in here: the arms hold all the same
        ended = f"{why}. The servos hold the last goal they were sent"
        clerk.say("gone", ended)
        if not isinstance(why, ServoError):
            traceback.print_exc()
    try:
        loop.hold(ended)
        for _ in range(20):                       # the hold takes a moment; then what is noted is how they really stand
            loop.tick()
    except ServoError:
        pass
    finally:
        clerk.finish(loop, ended)
        try:
            bus.close()
        finally:
            lock.release()


def _run(pipe: Connection, loop: Loop, clerk: _Clerk, board: _Board | None) -> None:
    """Tick until somebody says close, or the pipe does."""
    asked = {"ride": loop.submit, "jaws": loop.submit_jaws, "wake": loop.wake, "limp": loop.limp, "hold": loop.hold,
             "record": lambda on: clerk.take_ticks(loop, on)}
    noted, stopped = -1.0, ""
    while True:
        due = loop.round() + loop.bus.clock()
        if board is not None:
            board.write(loop)
        while loop.ended:
            ticket = loop.ended.popleft()
            clerk.say("over", (ticket, loop.outcomes[ticket], loop.called_off.get(ticket, "")))
        if loop.t - noted > STATE_EVERY or loop.stopped != stopped:
            noted, stopped = loop.t, loop.stopped
            clerk.note(loop.state(), stopped)
        while True:                               # until the next tick is due: listen
            left = due - loop.bus.clock()
            try:
                if not pipe.poll(max(0.0, left - 0.002)):
                    break
                what, how = pipe.recv()
            except (EOFError, OSError):
                return
            if what == "close":
                clerk.say("answer", None)
                return
            try:
                answer = "answer", asked[what](*how)
            except Exception as why:              # a refusal goes back to whoever asked; the loop flies on
                answer = "refused", why
            if board is not None:
                board.write(loop)                 # so that whoever asks next sees what has come of it
            clerk.say(*answer)
            if left < 0.002:
                break
        left = due - loop.bus.clock()
        if left > 0:
            loop.bus.nap(left)


class _Clerk:
    """Everything that could keep the loop waiting, done beside it: what goes into the pipe, and the state file. A slow disk
    or a planner that doesn't listen never holds up an arm."""

    def __init__(self, pipe: Connection, config: Config) -> None:
        self._pipe, self._config = pipe, config
        self._work: queue.SimpleQueue[Callable[[], None] | None] = queue.SimpleQueue()
        self._ticks: list[np.ndarray] = []
        self._thread = threading.Thread(target=self._run, name="clerk", daemon=True)
        self._thread.start()

    def say(self, kind: str, value: object) -> None:
        self._work.put(lambda: self._pipe.send((kind, value)))

    def note(self, state: State, stopped: str) -> None:
        self._work.put(lambda: note_state(self._config.runs, self._config, state, stopped))

    def take_ticks(self, loop: Loop, on: bool) -> None:
        """From now on send every tick of the loop, or no more."""
        self._send_ticks()
        loop.record = self if on else None

    def tick(self, row: np.ndarray) -> None:
        """Called by the loop, as if this were the Record."""
        self._ticks.append(row)
        if len(self._ticks) >= TICKS_AT_ONCE:
            self._send_ticks()

    def _send_ticks(self) -> None:
        if self._ticks:
            self.say("ticks", np.array(self._ticks))
            self._ticks = []

    def finish(self, loop: Loop | None = None, why: str = "") -> None:
        """Do what is still to be done, last of all the note of how the arms stand and why nobody flies them any more."""
        if loop is not None:
            self._send_ticks()
            self.note(loop.state(), loop.stopped or why)
        self._work.put(None)
        self._thread.join(2.0)

    def _run(self) -> None:
        while (work := self._work.get()) is not None:
            try:
                work()
            except OSError:
                pass                              # the planner is gone, or the disk is full: neither concerns the arms
            except Exception:                     # a mistake in here mustn't leave the planner waiting for its next answer
                traceback.print_exc()


EACH_ARM = 14
"""numbers on the board for each arm: five joints, the jaws and their goal, the ride it is on, is it awake, and the five joints where it will rest"""


class _Board:
    """Where both arms are, in memory that both processes see. The loop writes it every tick; a reader that comes in the
    middle of that sees it from the count, which is odd then, and looks again."""

    def __init__(self, config: Config, memory: Any) -> None:
        self.memory = memory
        self._numbers = np.frombuffer(memory, float)
        self._arms, self._ids = list(config.arms.values()), [id for arm in config.arms.values() for id in arm.ids]

    @staticmethod
    def size(config: Config) -> int:
        """Three numbers (the count, when it was written, when it was read), EACH_ARM for each arm, four for each servo."""
        return 3 + EACH_ARM * len(config.arms) + 4 * 6 * len(config.arms)

    def written(self) -> float:
        """When the newest reading was put in here, on the clock that all processes share (time.perf_counter)."""
        return float(self._numbers[1])

    def write(self, loop: Loop) -> None:
        new = [time.perf_counter(), loop.t]
        for p in loop.pilots.values():
            new += [*p.at, p.arm.jaws.to_mm(p.grip), p.arm.jaws.to_mm(p.grip_goal), p.flight.ticket if p.flight else 0, p.awake, *p.ends()]
        for id in self._ids:
            h = loop.health.get(id)
            new += [h.load, h.volts, h.celsius, fault_bits(h.fault)] if h else [np.nan] * 4
        self._numbers[0] += 1
        self._numbers[1:] = new
        self._numbers[0] += 1

    def read(self, names: dict[Ticket, str]) -> State:
        end = time.perf_counter() + SILENT
        while True:
            count = self._numbers[0]
            found = self._numbers.copy()
            if count % 2 == 0 and self._numbers[0] == count:
                break
            if time.perf_counter() > end:
                raise DriverGone("the process that flies the arms died while it noted where they are; the servos hold their last "
                                 "goal")
        arms = {arm.name: some for arm, some in zip(self._arms, found[3:3 + EACH_ARM * len(self._arms)].reshape(-1, EACH_ARM))}.items()
        servos = zip(self._ids, found[3 + EACH_ARM * len(arms):].reshape(-1, 4))
        return State(
            t=float(found[2]), q={name: a[:5] for name, a in arms}, jaws={name: float(a[5]) for name, a in arms},
            jaws_goal={name: float(a[6]) for name, a in arms}, flying={name: names.get(int(a[7]), "") for name, a in arms},
            awake={name: bool(a[8]) for name, a in arms}, rest={name: a[9:] for name, a in arms},
            health={id: Health(id, *map(float, s[:3]), fault_words(int(s[3]))) for id, s in servos if not np.isnan(s[1])})


def _hurry() -> None:
    """A hundred times a second means just that: this process goes before others, and a nap ends when it should."""
    sys.setswitchinterval(0.0005)                 # the clerk may not keep the loop waiting for longer than this
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.winmm.timeBeginPeriod(1)
        high, kernel = 0x80, ctypes.windll.kernel32
        kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), high)
    else:
        try:
            os.nice(-10)
        except PermissionError:
            pass                                  # not allowed here: then at the priority everybody has
