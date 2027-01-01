"""The twelve servos, on one wire.

Both arms hang on one driver board: one serial port, 1 Mbaud, one conversation at a time. So nobody but the driver process
(driver.py) opens it, and one tick is one message that reads all twelve positions and one that writes all twelve goals.

Everything in this file is in raw counts (4096 to a turn), in the order of the ids given at the start. sim.bus.SimBus has the
same calls and brings its own clock, which is why `clock` and `nap` belong to the bus.

A message on the wire, as Feetech's STS servos speak it:

    FF FF  id  length  instruction  ...  checksum       what we send; id FE = all of them
    FF FF  id  length  status       ...  checksum       what a servo answers; status = its complaints, one bit each

The register addresses, sign bits and settings were taken from LeRobot 0.4.4 (Copyright 2024 The Hugging Face team, Apache-2.0).
"""
from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import numpy as np

from duo.config import COUNTS_PER_RAD
from duo.errors import PortTaken, ServoError

__all__ = ["COUNTS_PER_RAD", "Bus", "Health", "ServoBus", "fault_words", "find_boards", "serious", "settings_for"]

REGISTERS = {
    # name: (address, bytes, sign bit or None)
    "Return_Delay_Time": (7, 1, None), "Min_Position_Limit": (9, 2, None), "Max_Position_Limit": (11, 2, None),
    "Max_Torque_Limit": (16, 2, None), "P_Coefficient": (21, 1, None), "D_Coefficient": (22, 1, None),
    "I_Coefficient": (23, 1, None), "P_D_and_I": (21, 3, None), "Protection_Current": (28, 2, None),
    "Homing_Offset": (31, 2, 11),
    "Operating_Mode": (33, 1, None), "Overload_Torque": (36, 1, None), "Torque_Enable": (40, 1, None),
    "Acceleration": (41, 1, None), "Goal_Position": (42, 2, 15), "Torque_Limit": (48, 2, None), "Lock": (55, 1, None),
    "Present_Position": (56, 2, 15), "Maximum_Acceleration": (85, 1, None)}
PASSING = range(40, 80)
"""registers at these addresses are gone with the power. All others are kept, and their memory wears: written only while Lock is
0, and rarely"""
LOAD_AT, LOAD_BYTES = 60, 6
"""load (2 bytes), voltage, temperature, one unused, complaints"""
EVERYBODY = 0xFE
READ, WRITE, READ_MANY, WRITE_MANY = 0x02, 0x03, 0x82, 0x83
TRIES = 3
ANSWER_IN = 0.012
"""seconds to wait for the answers to one message. Twelve of them take 1.5 ms on the wire and 1 to 2 ms on the USB"""
SAVE_IN = 0.1
"""the same while a servo writes its memory"""
QUIET, RESTLESS = 0.003, 20
"""seconds without a byte after which the line is quiet, which is longer than a servo takes to answer; and how often that is
waited for"""
FAULTS = {0: "voltage", 2: "overheated", 3: "too much current", 5: "overload"}
"""complaints by bit. Bit 1 is left out: it only says that a goal lies past the servo's own limit, which is how the jaws
squeeze"""
PUSHING = ("too much current", "overload")
"""those that only say how hard a motor pushes. From jaws that is no reason to stop (see `serious`)"""
BOARD_MAKER = 0x1A86
"""USB vendor number of the serial chip on the servo boards"""

T = TypeVar("T")


@dataclass(frozen=True)
class Health:
    """What one servo says about itself."""

    id: int
    load: float
    """share of its strongest push, -1..1"""
    volts: float
    celsius: float
    fault: str
    """"" when all is well"""


class ServoBus(Protocol):
    """What motion.py needs from a bus, real or simulated."""

    ids: tuple[int, ...]
    faults: Mapping[int, str]
    """what each servo complained of in its last answer, by its number. Those that didn't aren't in it"""

    def read(self) -> np.ndarray:
        """(12,) where every servo is now, one message for all."""
        ...

    def write(self, goal: np.ndarray) -> None:
        """(12,) where every servo should be, one message for all. nan = leave that one alone."""
        ...

    def goals(self) -> np.ndarray:
        """(12,) what the servos were last told. Read at a start, to find out what a run that ended badly left behind."""
        ...

    def torque(self, on: bool, ids: Sequence[int] | None = None) -> None:
        """Motors on or off. Never stops half way: every servo is written, and then those that didn't do it are named
        together."""
        ...

    def powered(self) -> np.ndarray:
        """(12,) yes or no: is the motor on?"""
        ...

    def gains(self, ids: Sequence[int], p: Sequence[int], d: Sequence[int]) -> None:
        """Stiffness and damping, in force at once."""
        ...

    def health(self, id: int) -> Health:
        """One servo's load, voltage and temperature. Costs about 0.5 ms: one servo every sixth tick is plenty. Raises
        ServoError when it doesn't answer; it is asked only once, because nothing hangs on it."""
        ...

    def clock(self) -> float:
        """Seconds."""
        ...

    def nap(self, seconds: float) -> None:
        """Wait. In the simulator this is what makes time pass."""
        ...

    def close(self) -> None:
        """Let go of the port. Motors stay as they are: on, they keep holding."""
        ...


class Line(Protocol):
    """The part of a serial port that is used. In the tests a pretend one takes its place."""

    timeout: float | None
    in_waiting: int
    """bytes that have come in and that nobody has read yet"""

    def read(self, size: int) -> bytes: ...
    def write(self, data: bytes) -> object: ...
    def reset_input_buffer(self) -> None: ...
    def close(self) -> None: ...


class Bus:
    """The real one. Has every method of ServoBus."""

    def __init__(self, ids: Sequence[int], *, serial: str | None = None, port: str | None = None,
                 baud: int = 1_000_000, line: Line | None = None) -> None:
        """Opens the port by the board's USB serial number (port names move about) or by name. Raises PortTaken, and ServoError
        when a servo doesn't answer. Writes nothing. `line` = talk on this instead of opening anything."""
        self.ids, self.faults = tuple(ids), {}
        self._doubts = 0
        """how many more questions have to wait until the line is quiet"""
        self._line = line if line is not None else _open(serial, port, baud)
        self._line.timeout = ANSWER_IN
        try:
            self.read()
        except ServoError:
            self.close()
            raise

    # ---- every tick
    def read(self) -> np.ndarray:
        """(12,) where every servo is now, one message for all. What they complain of comes along, into `faults`."""
        return self._read_many("Present_Position")

    def write(self, goal: np.ndarray) -> None:
        """(12,) where every servo should be, one message for all. nan = leave that one alone."""
        told = ~np.isnan(goal)
        if told.any():
            self._write_many("Goal_Position", {id: round(float(g)) for id, g, t in zip(self.ids, goal, told) if t})

    def health(self, id: int) -> Health:
        """One servo's load, voltage and temperature. Asked only once: nothing hangs on it."""
        question = bytes([LOAD_AT, LOAD_BYTES])
        status, data = self._insist(lambda: self._ask(id, READ, question, LOAD_BYTES), f"health of servo {id}", tries=1)
        return Health(id=id, load=_signed(data[:2], 10) / 1000, volts=data[2] / 10, celsius=float(data[3]),
                      fault=fault_words(status | data[5]))

    # ---- now and then
    def goals(self) -> np.ndarray:
        """(12,) what the servos were last told."""
        return self._read_many("Goal_Position")

    def powered(self) -> np.ndarray:
        """(12,) yes or no: is the motor on?"""
        return self._read_many("Torque_Enable") != 0

    def torque(self, on: bool, ids: Sequence[int] | None = None) -> None:
        """Motors on or off. Every servo is told, and then asked whether it did it: one that doesn't, or that complains, keeps
        none of the others from hearing it. Those that didn't are raised at the end; what they complain of is in `faults`."""
        lazy = self._make_sure("Torque_Enable", dict.fromkeys(ids or self.ids, bytes([on])))
        if lazy:
            raise ServoError(f"servo {', '.join(str(id) for id in lazy)} did not switch its motor {'on' if on else 'off'}. All "
                             "the others did as they were told")

    def gains(self, ids: Sequence[int], p: Sequence[int], d: Sequence[int]) -> None:
        """Stiffness and damping, in force at once. They stand in the part of the memory that is kept, but with Lock on (see
        `setup`) nothing is kept, so this may be done at every start."""
        lazy = self._make_sure("P_D_and_I", {id: bytes([int(a), int(b), 0]) for id, a, b in zip(ids, p, d)})
        if lazy:                                  # a joint with the wrong stiffness trails more than anybody knows
            raise ServoError(f"servo {', '.join(str(id) for id in lazy)} did not take its stiffness")

    def settings(self, names: Sequence[str]) -> dict[int, dict[str, int]]:
        """What these registers have in them, for every servo. -> {id: {name: value}}. Only reads."""
        found: dict[int, dict[str, int]] = {id: {} for id in self.ids}
        for name in names:
            for id, value in zip(self.ids, self._read_many(name)):
                found[id][name] = int(value)
        return found

    def setup(self, settings: Mapping[int, Mapping[str, int]]) -> dict[int, dict[str, tuple[int, int]]]:
        """Bring the settings kept in each servo's own memory to what they should be. Writes only what differs, since that
        memory wears. -> {id: {setting: (was, is now)}}. ALL TWELVE servos go through this, at every start.

        The memory of a servo that is holding an arm up is never written: if something in there is wrong, that is raised
        instead."""
        names = sorted({name for wanted in settings.values() for name in wanted})
        now, on = self.settings(names), dict(zip(self.ids, self.powered()))
        differs = {id: {n: (now[id][n], v) for n, v in wanted.items() if now[id][n] != v} for id, wanted in settings.items()}
        differs = {id: changes for id, changes in differs.items() if changes}
        for id, changes in differs.items():
            if on[id] and any(_kept(name) for name in changes):
                raise ServoError(f"servo {id} is set wrong ({', '.join(changes)}), but it is holding an arm up. Fold the arms "
                                 "up, motors off, and start again")
        self._line.timeout = SAVE_IN
        try:
            for id, changes in differs.items():
                to_keep = any(_kept(name) for name in changes)
                if to_keep:
                    self._write_one(id, "Lock", 0)
                try:
                    for name, (_, value) in changes.items():
                        self._write_one(id, name, value)
                finally:
                    if to_keep:
                        self._write_one(id, "Lock", 1)
        finally:
            self._line.timeout = ANSWER_IN
        if open_ := self._make_sure("Lock", dict.fromkeys(self.ids, b"\x01")):      # from now on nothing that is written is kept
            raise ServoError(f"servo {', '.join(str(id) for id in open_)} did not lock its memory")
        after = self.settings(names) if differs else now
        for id, changes in differs.items():
            stayed = [name for name, (_, value) in changes.items() if after[id][name] != value]
            if stayed:
                raise ServoError(f"servo {id} did not take its settings: {', '.join(stayed)}")
        return differs

    def clock(self) -> float:
        """Seconds."""
        return time.perf_counter()

    def nap(self, seconds: float) -> None:
        """Wait."""
        time.sleep(max(0.0, seconds))

    def close(self) -> None:
        """Let go of the port. Motors stay as they are: on, they keep holding."""
        _on(self._line.close)

    # ---- messages
    def _read_many(self, name: str) -> np.ndarray:
        """One register of every servo, in the order of the ids."""
        sign = REGISTERS[name][2]
        heard = self._insist(lambda: self._ask_many(self.ids, name), name)
        self._note_faults(heard)
        return np.array([_signed(heard[id][1], sign) for id in self.ids], float)

    def _ask_many(self, ids: Sequence[int], name: str) -> dict[int, tuple[int, bytes]]:
        """One message to all of these, and one answer from each. -> id -> (complaints, what the register has in it)"""
        address, size, _ = REGISTERS[name]
        self._wait_for_quiet()
        self._send(EVERYBODY, READ_MANY, bytes([address, size, *ids]))
        return self._hear(ids, size)

    def _make_sure(self, name: str, values: Mapping[int, bytes]) -> list[int]:
        """Write one register of these servos and read it back, up to three times. -> those that still have something else in
        it"""
        address, size, _ = REGISTERS[name]
        for _ in range(TRIES):
            self._send(EVERYBODY, WRITE_MANY, bytes([address, size]) + b"".join(bytes([id]) + v for id, v in values.items()))
            heard = self._insist(lambda: self._ask_many(tuple(values), name), name)
            lazy = [id for id, value in values.items() if heard[id][1] != value]
            if not lazy:
                break
        self._note_faults(heard)
        return lazy

    def _note_faults(self, heard: Mapping[int, tuple[int, bytes]]) -> None:
        """Every answer carries the servo's complaints."""
        self.faults = {**self.faults, **{id: fault_words(status) for id, (status, _) in heard.items()}}
        self.faults = {id: words for id, words in self.faults.items() if words}

    def _write_many(self, name: str, values: Mapping[int, int]) -> None:
        """One message to all of these. Nobody answers it."""
        address, size, sign = REGISTERS[name]
        each = b"".join(bytes([id]) + _unsigned(value, size, sign) for id, value in values.items())
        self._send(EVERYBODY, WRITE_MANY, bytes([address, size]) + each)

    def _write_one(self, id: int, name: str, value: int) -> None:
        """One register of one servo, which says that it got it."""
        address, size, sign = REGISTERS[name]
        self._insist(lambda: self._ask(id, WRITE, bytes([address]) + _unsigned(value, size, sign), 0), f"{name} of servo {id}")

    def _ask(self, id: int, instruction: int, parameters: bytes, size: int) -> tuple[int, bytes]:
        self._wait_for_quiet()
        self._send(id, instruction, parameters)
        return self._hear((id,), size)[id]

    def _send(self, id: int, instruction: int, parameters: bytes) -> None:
        body = bytes([id, len(parameters) + 2, instruction]) + parameters
        _on(self._line.reset_input_buffer)
        _on(self._line.write, b"\xff\xff" + body + _checksum(body))

    def _hear(self, ids: Sequence[int], size: int) -> dict[int, tuple[int, bytes]]:
        """One answer from each of these servos, in the order in which they were asked. Raises TimeoutError when one is missing,
        damaged, or comes out of turn: then it belongs to an earlier question."""
        heard: dict[int, tuple[int, bytes]] = {}
        waiting, turn, late = b"", 0, time.perf_counter() + (self._line.timeout or 0.0)
        while len(heard) < len(ids):
            more = _on(self._line.read, (len(ids) - len(heard)) * (size + 6) - len(waiting))
            waiting += more
            while (start := waiting.find(b"\xff\xff")) >= 0 and len(waiting) >= start + size + 6:
                answer, waiting = waiting[start + 2:start + size + 6], waiting[start + size + 6:]
                if answer[0] not in ids[turn:] or answer[1] != size + 2 or _checksum(answer[:-1]) != answer[-1:]:
                    raise TimeoutError(f"a damaged answer, or a late one ({answer.hex()})")
                turn = ids.index(answer[0]) + 1
                heard[answer[0]] = (answer[2], answer[3:-1])
            if len(heard) < len(ids) and (not more or time.perf_counter() > late):
                raise TimeoutError(f"no answer from servo {', '.join(str(id) for id in ids if id not in heard)}")
        return heard

    def _wait_for_quiet(self) -> None:
        """An answer that is missing may only be late, and then it would be taken for the answer to the next question: a goal
        for a position, say. So after a miss the next two questions wait until nothing comes in any more."""
        if not self._doubts:
            return
        self._doubts -= 1
        for _ in range(RESTLESS):
            _on(self._line.reset_input_buffer)
            time.sleep(QUIET)
            if not _on(lambda: self._line.in_waiting):
                return
        raise ServoError("the servos' line never gets quiet: something else talks on it")

    def _insist(self, ask: Callable[[], T], what: str, tries: int = TRIES) -> T:
        """Ask up to three times: on a wire with twelve servos an answer gets lost now and then."""
        for left in reversed(range(tries)):
            try:
                return ask()
            except TimeoutError as why:
                self._doubts = 2
                if not left:
                    raise ServoError(f"{what}: {why}" + (f", asked {tries} times" if tries > 1 else "")) from None
        raise AssertionError("never comes here")


def find_boards() -> list[tuple[str, str]]:
    """(port, USB serial number) of every servo board that is plugged in. What `duo ports` prints. Opens none of them."""
    from serial.tools import list_ports

    return sorted((p.device, p.serial_number or "") for p in list_ports.comports() if p.vid == BOARD_MAKER)


def settings_for(ids: Sequence[int]) -> dict[int, dict[str, int]]:
    """What each servo of one arm has to be set to: no answer delay, no speed ramp of its own, and for the jaws a limit on
    torque and current, so that a long squeeze can't burn the motor."""
    each = {"Return_Delay_Time": 0, "Operating_Mode": 0, "I_Coefficient": 0, "Maximum_Acceleration": 254, "Acceleration": 0}
    jaws = {"Max_Torque_Limit": 500, "Torque_Limit": 500, "Protection_Current": 250, "Overload_Torque": 25}
    return {id: {**each, **(jaws if id == ids[-1] else {})} for id in ids}


def fault_words(status: int) -> str:
    """A servo's complaints in words, "" when it has none."""
    return ", ".join(word for bit, word in FAULTS.items() if status >> bit & 1)


def serious(words: str, *, jaws: bool) -> str:
    """What of these complaints is a reason to stop. Jaws that say they push too hard are only holding on to something, and by
    then they protect themselves: `settings_for` has given them little enough to push with."""
    return ", ".join(word for word in words.split(", ") if not (jaws and word in PUSHING))


def fault_bits(words: str) -> int:
    """And back: the complaints as the servo would send them."""
    return sum(1 << bit for bit, word in FAULTS.items() if word in words)


def _open(serial: str | None, port: str | None, baud: int) -> Line:
    """The serial port of the board with this USB serial number, or the one with this name."""
    import serial as pyserial

    if serial is not None:
        boards = find_boards()
        port = next((name for name, number in boards if number == serial), None)
        if port is None:
            there = ", ".join(f"{number} on {name}" for name, number in boards) or "none at all"
            raise ServoError(f"the servo board {serial} isn't plugged in (there is {there})")
    if port is None:
        raise ServoError("which servo board? duo.toml needs board.serial or board.port")
    try:
        line = pyserial.Serial(port, baud, timeout=ANSWER_IN, write_timeout=0.5, exclusive=True)
        time.sleep(0.05)                          # what the port says while it opens isn't for us
        return line
    except pyserial.SerialException as why:
        if "denied" in str(why).lower() or "busy" in str(why).lower() or "lock" in str(why).lower():
            raise PortTaken(f"another program has the servo board on {port}") from why
        raise ServoError(f"{port} can't be opened: {why}") from why


def _on(line: Callable[..., T], *what: object) -> T:
    """Do something on the port. When its plug is out, every call raises whatever the system calls that; here it is a ServoError
    like any other."""
    try:
        return line(*what)
    except OSError as why:
        raise ServoError(f"the servo board is gone, is its USB plug out? ({why})") from why


def _kept(name: str) -> bool:
    """Does a servo keep what is in this register when the power goes?"""
    return REGISTERS[name][0] not in PASSING


def _checksum(body: bytes) -> bytes:
    return bytes([~sum(body) & 0xFF])


def _signed(data: bytes, bit: int | None) -> int:
    """A register's value. Where it has a sign, that is a bit of its own: 5 and -5 differ in nothing else."""
    value = int.from_bytes(data, "little")
    return value if bit is None or not value >> bit & 1 else -(value & (1 << bit) - 1)


def _unsigned(value: int, size: int, bit: int | None) -> bytes:
    value = int(value)
    return (value if bit is None or value >= 0 else 1 << bit | -value).to_bytes(size, "little")
