"""bus.Bus, byte by byte, against a pretend line with twelve pretend servos on it. Nothing in here opens a port."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from duo import bus as B
from duo import driver
from duo.bus import Bus, settings_for
from duo.config import Config, load
from duo.errors import PortTaken, ServoError
from duo.motion import Loop

IDS = tuple(range(1, 13))


class PretendLine:
    """Twelve servos at the other end of a wire: they answer as the real ones do, and can be told to be silent, late or damaged."""

    def __init__(self, ids: tuple[int, ...] = IDS) -> None:
        self.memory = {id: bytearray(100) for id in ids}
        self.status = dict.fromkeys(ids, 0)
        self.silent: dict[int, int] = {}          # id -> how many more questions it doesn't hear
        self.takes = 0.0                          # seconds until an answer is there; about 0.002 on a real one
        self.slow: dict[int, float] = {}          # id -> how long its next answer takes instead
        self.damaged = 0
        self.deaf: dict[tuple[int, int], int] = {}      # (id, address) -> how many more times nothing that is written there arrives
        self.unplugged = False
        self.waits = 0                            # how often somebody has sat out the time limit
        self.sent: list[bytes] = []
        self.saved: list[tuple[int, int]] = []    # every write into the memory that wears: (id, address)
        self.timeout: float | None = None
        self.closed = False
        self._answers = b""
        self._late: list[tuple[float, bytes]] = []
        for m in self.memory.values():
            m[56:58] = (2000).to_bytes(2, "little")
            m[62], m[63] = 54, 31

    def _arrive(self) -> None:
        """What was late and has come in by now."""
        if self.unplugged:
            raise OSError("the device does not recognize the command")
        now = time.perf_counter()
        self._answers += b"".join(answer for at, answer in self._late if at <= now)
        self._late = [(at, answer) for at, answer in self._late if at > now]

    @property
    def in_waiting(self) -> int:
        self._arrive()
        return len(self._answers)

    def reset_input_buffer(self) -> None:
        self._arrive()
        self._answers = b""

    def close(self) -> None:
        self.closed = True

    def read(self, size: int) -> bytes:
        """As a serial port does it: what isn't there yet is waited for until the time is up."""
        until = time.perf_counter() + self.timeout
        while self.in_waiting < size and (left := until - time.perf_counter()) > 0:
            time.sleep(min([left, *(max(0.0, at - time.perf_counter()) for at, _ in self._late)]))
        self.waits += len(self._answers) < size
        taken, self._answers = self._answers[:size], self._answers[size:]
        return taken

    def write(self, data: bytes) -> None:
        self._arrive()
        self.sent.append(data)
        assert data[:2] == b"\xff\xff" and data[3] == len(data) - 4 and (sum(data[2:]) & 0xFF) == 0xFF
        id, instruction, parameters = data[2], data[4], data[5:-1]
        if instruction == B.READ_MANY:
            address, size = parameters[:2]
            for one in parameters[2:]:
                self._answer(one, bytes(self.memory[one][address:address + size]))
        elif instruction == B.WRITE_MANY:
            address, size = parameters[:2]
            for k in range(2, len(parameters), size + 1):
                self._store(parameters[k], address, parameters[k + 1:k + 1 + size])
        elif instruction == B.READ:
            self._answer(id, bytes(self.memory[id][parameters[0]:parameters[0] + parameters[1]]))
        elif instruction == B.WRITE:
            self._store(id, parameters[0], parameters[1:])
            self._answer(id, b"")

    def _store(self, id: int, address: int, data: bytes) -> None:
        if self.deaf.get((id, address), 0) > 0:
            self.deaf[id, address] -= 1
            return
        if address not in B.PASSING and not self.memory[id][55]:
            self.saved.append((id, address))
        self.memory[id][address:address + len(data)] = data

    def _answer(self, id: int, data: bytes) -> None:
        if self.silent.get(id, 0) > 0:
            self.silent[id] -= 1
            return
        body = bytes([id, len(data) + 2, self.status[id]]) + data
        check = ~sum(body) & 0xFF
        if self.damaged:
            self.damaged, check = self.damaged - 1, check ^ 0x10
        answer = b"\xff\xff" + body + bytes([check])
        takes = self.slow.pop(id, self.takes)
        if takes:
            self._late.append((time.perf_counter() + takes, answer))
        else:
            self._answers += answer


@pytest.fixture
def line() -> PretendLine:
    return PretendLine()


@pytest.fixture
def bus(line: PretendLine) -> Bus:
    return Bus(IDS, line=line)


def test_one_message_reads_all_twelve(bus: Bus, line: PretendLine) -> None:
    for k, id in enumerate(IDS):
        line.memory[id][56:58] = (1000 + k).to_bytes(2, "little")
    line.sent.clear()
    assert bus.read().tolist() == [1000 + k for k in range(12)]
    assert len(line.sent) == 1 and line.sent[0] == bytes.fromhex("fffffe10823802") + bytes(IDS) + bytes([~(0xFE + 0x10 + 0x82 + 0x38 + 2 + sum(IDS)) & 0xFF])
    assert len(line.sent[0]) == 20                # as in docs/DESIGN.md, 4.2


def test_one_message_writes_all_twelve(bus: Bus, line: PretendLine) -> None:
    line.sent.clear()
    bus.write(np.linspace(1000, 2100, 12) + 0.4)
    assert len(line.sent) == 1 and len(line.sent[0]) == 44
    assert bus.goals().tolist() == [1000 + 100 * k for k in range(12)]
    bus.write(np.r_[[np.nan] * 6, [1500.0] * 6])  # a limp arm is left alone
    assert bus.goals().tolist() == [1000 + 100 * k for k in range(6)] + [1500] * 6
    line.sent.clear()
    bus.write(np.full(12, np.nan))
    assert not line.sent


def test_signs_have_a_bit_of_their_own(bus: Bus, line: PretendLine) -> None:
    line.memory[3][56:58] = (1 << 15 | 7).to_bytes(2, "little")
    assert bus.read()[2] == -7
    for value in (0, 5, -5, 2047, -2047):
        bus.setup({id: {"Homing_Offset": value} for id in IDS})
        assert bus.settings(["Homing_Offset"])[9] == {"Homing_Offset": value}


def test_a_lost_answer_is_asked_for_again(bus: Bus, line: PretendLine) -> None:
    line.silent[4] = 2
    assert bus.read()[3] == 2000                  # the third time it answers
    line.damaged = 2
    assert bus.read()[0] == 2000
    line.silent[4] = 3
    with pytest.raises(ServoError, match="no answer from servo 4, asked 3 times"):
        bus.read()
    line.silent[4] = 0
    assert bus.read()[3] == 2000


def test_a_late_answer_is_never_taken_for_another(bus: Bus, line: PretendLine) -> None:
    """Servo 12 says where it is, but too late, and is asked again. Its first answer comes in while it says so again, or while it is
    asked something else: here what it was told to do. Jaws that hold a block would lose their squeeze by that mistake."""
    line.memory[12][56:58], line.memory[12][42:44] = (1700).to_bytes(2, "little"), (1450).to_bytes(2, "little")
    line.takes = 0.002
    for late in np.arange(0.0115, 0.0305, 0.001):
        line.slow[12] = float(late)
        assert (bus.read()[11], bus.goals()[11], bus.read()[11]) == (1700, 1450, 1700), f"{1000 * late:.1f} ms late"
        time.sleep(0.02)


def test_answers_out_of_turn_belong_to_another_question(bus: Bus, line: PretendLine) -> None:
    """They come in the order of the ids. One that comes before its turn, or twice, was late for the question before."""
    line.memory[12][56:58] = (1700).to_bytes(2, "little")
    send, strays = line.write, [12, 1]

    def with_a_stray(data: bytes) -> None:
        send(data)
        if strays and data[4] == B.READ_MANY:
            body = bytes([strays.pop(), 4, 0]) + (1450).to_bytes(2, "little")
            line._answers = b"\xff\xff" + body + bytes([~sum(body) & 0xFF]) + line._answers

    line.write = with_a_stray
    line.sent.clear()
    assert bus.read().tolist() == [2000] * 11 + [1700] and len(line.sent) == 3


def test_what_a_lost_answer_costs(bus: Bus, line: PretendLine) -> None:
    """One wait, a moment of quiet, and it is asked again. Of its health a servo is asked once, and nobody waits for more."""
    line.silent[4] = 1
    bus.read()
    assert line.waits == 1                        # (the eleven that did answer are no reason to wait twice)
    line.sent.clear()
    line.silent[6] = 1
    with pytest.raises(ServoError, match="health of servo 6: no answer from servo 6$"):
        bus.health(6)
    assert len(line.sent) == 1 and bus.health(6).fault == ""


def test_a_line_that_never_gets_quiet(bus: Bus, line: PretendLine, monkeypatch: pytest.MonkeyPatch) -> None:
    line.silent[4] = 1
    monkeypatch.setattr(PretendLine, "in_waiting", property(lambda self: 7))
    with pytest.raises(ServoError, match="never gets quiet"):
        bus.read()


def test_a_plug_that_is_pulled_is_a_servo_error(bus: Bus, line: PretendLine) -> None:
    line.unplugged = True
    for ask in (bus.read, bus.goals, lambda: bus.write(np.full(12, 2000.0)), lambda: bus.health(3), lambda: bus.torque(False)):
        with pytest.raises(ServoError, match="board is gone"):
            ask()


def test_servos_that_count_from_another_zero_are_refused(line: PretendLine, desk_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first start notes what each servo adds to its own reading. Later another program calibrates servo 9 in its own way: from
    then on each of its counts means another angle, and nobody flies by that."""
    for name in ("duo.toml", "duo.measured.toml"):
        shutil.copy(desk_folder / name, tmp_path)
    for id in IDS:
        line.memory[id][31:33] = (100 + id).to_bytes(2, "little")
    monkeypatch.setattr(driver, "Bus", lambda ids, **how: Bus(ids, line=line))
    driver.open_servos(load(tmp_path / "duo.toml"))
    config = load(tmp_path / "duo.toml")
    assert config.arm("right").offsets == (107, 108, 109, 110, 111, 112) and "first start" in config.origin["arms.right.offsets"]
    text = (tmp_path / "duo.measured.toml").read_text(encoding="utf-8")
    driver.open_servos(config)
    assert (tmp_path / "duo.measured.toml").read_text(encoding="utf-8") == text and not line.closed
    line.memory[9][31:33] = (1 << 11 | 40).to_bytes(2, "little")
    with pytest.raises(ServoError, match=r"servo 9 \(the right arm's elbow\) counts from another zero .* offset is -40 and was 109"):
        driver.open_servos(config)
    assert line.closed
    driver.open_servos(config, calibrated=False)      # as `duo calibrate limits` has to


# ------------------------------------------------------------------ the loop over it
@pytest.fixture
def loop(bus: Bus, config: Config) -> Loop:
    """The real loop over the real bus, on the pretend line, with the left arm awake."""
    found = Loop(bus, config)
    found.wake("left")
    for _ in range(3):
        found.tick()
    return found


def test_a_few_silent_ticks_are_waited_for(loop: Loop, line: PretendLine) -> None:
    """Servo 9 says nothing for three ticks running, three times over in each: nobody is told anything new, and then it goes on. After
    four it is a cable and not a hiccup."""
    line.silent[9] = 9
    line.sent.clear()
    for _ in range(3):
        loop.round()
    assert not any(data[4] == B.WRITE_MANY for data in line.sent)
    loop.tick()
    assert any(data[4] == B.WRITE_MANY for data in line.sent) and loop.state().awake["left"]
    line.silent[9] = 99
    for _ in range(3):
        loop.round()
    with pytest.raises(ServoError, match="no answer from servo 9"):
        loop.round()


def test_a_servo_that_wont_say_how_it_is_stops_nobody(loop: Loop, line: PretendLine) -> None:
    """It answers all the same when it is asked where it is."""
    answer = line._answer
    line._answer = lambda id, data: None if id == 6 and len(data) == B.LOAD_BYTES else answer(id, data)
    loop.bus.nap = lambda seconds: None
    for _ in range(80):
        loop.round()
    assert set(loop.health) == set(IDS) - {6}


def test_it_says_which_servo_is_missing_at_the_start(line: PretendLine) -> None:
    line.silent.update({2: 99, 7: 99})
    with pytest.raises(ServoError, match="servo 2, 7"):
        Bus(IDS, line=line)
    assert line.closed


def test_motors_go_off_for_all_even_when_one_complains(bus: Bus, line: PretendLine) -> None:
    bus.torque(True)
    assert bus.powered().all()
    line.status[3], line.status[5] = 1 << 5, 1 << 1      # an overload, and a goal past the servo's own limit: that is no fault
    bus.torque(False)
    assert not bus.powered().any() and bus.faults == {3: "overload"}
    line.status[3] = 0
    line.deaf[4, 40] = 1                          # it misses the message once, and is told again
    bus.torque(True, IDS[:6])
    assert bus.powered().tolist() == [True] * 6 + [False] * 6 and not bus.faults
    line.deaf[2, 40] = 99
    with pytest.raises(ServoError, match="servo 2 did not switch its motor off. All the others"):
        bus.torque(False)
    assert bus.powered().tolist() == [False, True] + [False] * 10


def test_gains_are_in_force_and_not_kept(bus: Bus, line: PretendLine) -> None:
    bus.setup({id: {"Return_Delay_Time": 0} for id in IDS})
    line.saved.clear()
    line.deaf[3, 21] = 1                          # the elbow misses them once: it would trail four times as far as anybody knows
    bus.gains(IDS[:5], (64, 96, 96, 64, 48), (32, 96, 96, 32, 32))
    assert not line.saved
    assert [tuple(line.memory[id][21:24]) for id in IDS[:6]] == [(64, 32, 0), (96, 96, 0), (96, 96, 0), (64, 32, 0), (48, 32, 0), (0, 0, 0)]


def test_setup_writes_only_what_differs(bus: Bus, line: PretendLine) -> None:
    for m in line.memory.values():
        m[7] = 250                                # as they come: each answer half a millisecond late
    wanted = {**settings_for(IDS[:6]), **settings_for(IDS[6:])}
    changed = bus.setup(wanted)
    assert set(changed) == set(IDS) and changed[1]["Return_Delay_Time"] == (250, 0) and changed[12]["Max_Torque_Limit"] == (0, 500)
    assert "Max_Torque_Limit" not in changed[11]
    assert all(m[55] == 1 for m in line.memory.values())      # and shut again behind it
    line.saved.clear()
    assert bus.setup(wanted) == {} and not line.saved         # a second start wears nothing
    assert line.timeout == B.ANSWER_IN


def test_setup_never_writes_the_memory_of_a_servo_that_holds_an_arm_up(bus: Bus, line: PretendLine) -> None:
    wanted = settings_for(IDS[6:])
    bus.setup(wanted)
    bus.torque(True)
    line.saved.clear()
    line.memory[8][41] = 50                       # a ramp of its own: that is gone with the power anyway, and may be put right
    assert bus.setup(wanted) == {8: {"Acceleration": (50, 0)}} and not line.saved
    for address, was in ((33, 3), (85, 20)):
        line.memory[8][address] = was
        with pytest.raises(ServoError, match="servo 8 is set wrong .*holding an arm up"):
            bus.setup(wanted)
        line.memory[8][address] = {33: 0, 85: 254}[address]
    assert not line.saved and bus.powered().all()


def test_health(bus: Bus, line: PretendLine) -> None:
    line.memory[2][60:62] = (1 << 10 | 250).to_bytes(2, "little")
    line.memory[2][65] = 1 << 2
    health = bus.health(2)
    assert (health.load, health.volts, health.celsius, health.fault) == (-0.25, 5.4, 31.0, "overheated")
    line.status[3] = 1 << 5 | 1 << 1
    assert bus.health(3).fault == "overload" and bus.health(4).fault == ""


def test_finding_the_board(monkeypatch: pytest.MonkeyPatch) -> None:
    """By its serial number, whatever its port is called today. The ports here are made up, and so is the one that opens them."""
    import serial
    from serial.tools import list_ports

    class Port:
        def __init__(self, device: str, number: str | None, vid: int | None) -> None:
            self.device, self.serial_number, self.vid = device, number, vid

    opened = []
    monkeypatch.setattr(list_ports, "comports", lambda: [Port("COM98", "A1", B.BOARD_MAKER), Port("COM97", "B2", B.BOARD_MAKER), Port("COM96", "C3", 1)])
    monkeypatch.setattr(serial, "Serial", lambda port, baud, **how: (opened.append((port, baud)), PretendLine())[1])
    assert B.find_boards() == [("COM97", "B2"), ("COM98", "A1")]
    Bus(IDS, serial="A1")
    Bus(IDS, port="COM96", baud=500_000)
    assert opened == [("COM98", 1_000_000), ("COM96", 500_000)]
    with pytest.raises(ServoError, match="Z9 isn't plugged in .there is B2 on COM97, A1 on COM98."):
        Bus(IDS, serial="Z9")
    with pytest.raises(ServoError, match="board.serial or board.port"):
        Bus(IDS)

    def refuse(*a: object, **k: object) -> None:
        raise serial.SerialException("could not open port 'COM98': PermissionError(13, 'Access is denied.', None, 5)")

    monkeypatch.setattr(serial, "Serial", refuse)
    with pytest.raises(PortTaken, match="another program has the servo board on COM98"):
        Bus(IDS, serial="A1")


def test_a_restless_line_is_still_understood(bus: Bus, line: PretendLine) -> None:
    """A stray byte before the answers, and answers that come in pieces."""
    whole = line.read
    answers = iter([1, 7, 30, 200])

    def in_pieces(size: int) -> bytes:
        return whole(min(size, next(answers, 200)))

    line.read = in_pieces
    send = line.write

    def with_noise(data: bytes) -> None:
        send(data)
        line._answers = b"\x00" + line._answers

    line.write = with_noise
    assert bus.read().tolist() == [2000] * 12
