"""What keeps people, blocks and motors whole: who may move the arms, how they are stopped, and when they don't start at all.

Two rules for everything that moves the arms:

    nothing starts to move while a hand is over the desk, or while nobody could see one: in the dark, or without a picture. The
    loop itself has no eyes, so everything above it moves the arms through a `Lookout`, which looks before every start from
    standing still, whoever asked for it. Only a person can say "go" without that: `duo home --blind`;
    a stop leaves both arms holding still with the motors on. They never go limp out over the desk. The loop sees to that.

One thing no program can do: when a person's hand is caught in the claw, pull the arm's power plug.
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np

from duo.bus import serious
from duo.config import own_folder
from duo.errors import NotClear, NotSafe, NotSeen, PortTaken
from duo.kinematics import JOINTS

if TYPE_CHECKING:
    from duo.config import Config
    from duo.eyes.camera import Camera
    from duo.motion import Body, Outcome, Ride, State, Ticket
    from duo.record import Record

STATE = "state.json"
"""how the arms stand, in the runs folder; the driver writes it ten times a second"""
RUNNING = "running"
"""folder with one note for every program that has arms: which runs folder is theirs"""
FOLDED = 8.0
"""degrees: how near its folded pose an arm has to be to count as folded"""
ROUGHLY = 16.0
"""the same for an arm whose zeros are only known from its stops: on two real arms those were up to 9 degrees off"""
PAUSE = 0.5
"""seconds: arms that have stood still for longer are looked after before they start again, because somebody may have reached in"""
STILL = 0.6
"""seconds: nothing has moved over the desk for so long, so there is no hand"""
WAITS, SAYS = 60.0, 3.0
"""seconds that a start waits for a hand to go away; and after so many it is said what it waits for"""
MOVES = "Something moves over the desk."
OPEN_ELSEWHERE = 10
"""times 20 ms: for so long the stop flag may be open in another program before it can't be taken down"""
LEAST_VOLTS, MOST_CELSIUS = 4.6, 60.0
CELL, SHADES, CELLS = 4, 10.0, 6
"""something moves over the desk when this many squares of CELL x CELL pixels change by more than SHADES (of 255)"""


# ------------------------------------------------------------------ one program at a time
class PortLock:
    """One program at a time. A small file in the runs folder with the owner's process number and start time.

    The file alone proves nothing, since a process that is killed leaves it behind. So its owner also keeps it locked, and that
    lock the computer takes away by itself when the process is gone, however it went."""

    def __init__(self, runs: Path) -> None:
        self.file = Path(runs) / "arms.lock"
        self._mine: IO[str] | None = None

    def take(self) -> None:
        """Raises PortTaken while another living process has it. A lock whose process is gone is taken over."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.file, "a+", encoding="utf-8")      # noqa: SIM115 (it stays open for as long as we have the arms)
        # Somebody who only asks who the owner is has it locked for a moment, too: so not at the first refusal.
        if not any(_lock(handle) or time.sleep(0.02) for _ in range(5)):
            handle.close()
            pid = self._noted()
            raise PortTaken(f"another program has the arms (process {pid or 'unknown'})", pid)
        handle.truncate(0)
        handle.write(f"{os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        handle.flush()
        self._mine = handle
        _announce(self.file.parent)

    def release(self) -> None:
        if self._mine is not None:
            self._mine.truncate(0)
            self._mine.close()                    # and with it goes the lock
            self._mine = None
            (own_folder() / RUNNING / str(os.getpid())).unlink(missing_ok=True)

    def owner(self) -> int | None:
        """Process number of whoever has the arms, or None."""
        if self._mine is not None:
            return os.getpid()
        if not self.file.exists():
            return None
        with open(self.file, "a+", encoding="utf-8") as handle:
            if _lock(handle):
                return None
        return self._noted()

    def _noted(self) -> int | None:
        try:
            return int(self.file.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            return None


def _announce(runs: Path) -> None:
    """Note in one place that is the same for every folder where the arms of this process are flown from: see `running`."""
    try:
        notes = own_folder() / RUNNING
        notes.mkdir(parents=True, exist_ok=True)
        (notes / str(os.getpid())).write_text(str(runs.resolve()), encoding="utf-8")
    except OSError:
        pass                                      # then a stop has to come from the folder of its duo.toml


def running() -> list[Path]:
    """The runs folder of every program on this computer that has arms in its hands right now."""
    notes, found = own_folder() / RUNNING, []
    for note in sorted(notes.iterdir()) if notes.is_dir() else []:
        try:
            runs = Path(note.read_text(encoding="utf-8"))
            if str(PortLock(runs).owner()) == note.name:
                found.append(runs)
            else:
                note.unlink(missing_ok=True)      # it was killed
        except OSError:
            continue
    return found


def _lock(handle: IO[str]) -> bool:
    """Lock this open file for as long as it stays open. False = somebody else has."""
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(1 << 20)                  # a byte far behind the text, so that everybody can still read that
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            handle.seek(0)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


# ------------------------------------------------------------------ stopping
class StopFlag:
    """A file whose being there means: stop. Any program can put it there; the loop looks every fifth tick."""

    def __init__(self, runs: Path) -> None:
        self.file = str(Path(runs) / "stop")

    def up(self, why: str) -> None:
        """Stop."""
        Path(self.file).parent.mkdir(parents=True, exist_ok=True)
        Path(self.file).write_text(f"{why}\n", encoding="utf-8")

    def is_up(self) -> bool:
        return os.path.exists(self.file)

    def why(self) -> str:
        """What whoever put it there has to say."""
        try:
            return Path(self.file).read_text(encoding="utf-8").strip() or "somebody put the stop flag up"
        except OSError:
            return "somebody put the stop flag up"

    def which(self) -> int:
        """Which stop is in force: a number that every stop has for itself (when it was put up, ns). 0 = none. A stop belongs to whoever said
        it, and only somebody who knew of it may lift it: see server.Keeper."""
        try:
            return os.stat(self.file).st_mtime_ns
        except OSError:
            return 0

    def down(self, only: int | None = None) -> bool:
        """May move again. Only `duo home` does this, when a person has typed it after the stop. only = lift the stop with this number (see
        `which`) and no other one: False = there is another one by now, and it stays in force."""
        aside = f"{self.file} {os.getpid()}"
        for n in range(OPEN_ELSEWHERE, -1, -1):
            try:
                os.replace(self.file, aside)      # so that nobody can say stop between the question which one it is and its end
                break
            except FileNotFoundError:
                return True
            except PermissionError:               # somebody has it open: he reads it, or says stop right now
                if not n:
                    raise
                time.sleep(0.02)
        mine = only is None or os.stat(aside).st_mtime_ns == only
        if mine or self.is_up():
            os.unlink(aside)
        else:
            os.replace(aside, self.file)
        return mine


@dataclass(frozen=True)
class Left:
    """How the arms were left."""

    folded: bool
    holding: dict[str, float]
    """arm -> width of what is in its jaws, mm"""
    age: float
    """seconds since this was written"""
    words: str
    """the same as one sentence"""


def stop(config: Config | None = None, *, why: str = "duo stop", patience: float = 0.3) -> Left:
    """What `duo stop` does, from any process: raise the flag; if the loop hasn't said "holding" within `patience` seconds, end
    the process that has the port (the servos then hold their last goal). Never turns a motor off. -> how things stand

    When nobody flies the arms of this desk, it stops whatever arms are flown on this computer: a stop has to work from every
    folder, also from one with another duo.toml, a broken one or, `config` None, none at all. Raises NotSafe when there is
    nobody to stop and no desk was named either."""
    here = [] if config is None else [config.runs]
    folders = here if here and PortLock(config.runs).owner() else [*running(), *here]
    if not folders:
        raise NotSafe("nobody on this computer has any arms in its hands")
    began = time.time()
    for runs in folders:
        StopFlag(runs).up(why)
    for runs in folders:
        _wait_for_hold(runs, began, patience)
    return _left(folders[0])


def _wait_for_hold(runs: Path, began: float, patience: float) -> None:
    """Until the loop that reads this folder's flag says that it holds. If it doesn't, its process is ended."""
    lock, known, since = PortLock(runs), None, began
    while (pid := lock.owner()) is not None:
        said = _read_state(runs)
        if said.get("stopped") and said["pid"] == pid and said["t"] >= began:      # its own word, and not one from before
            break
        if pid != known:                          # it has only just started, and gets its time as well
            known, since = pid, time.time()
        if time.time() - since > patience:
            os.kill(pid, signal.SIGTERM)
            break
        time.sleep(0.01)


def left(config: Config) -> Left:
    """Read state.json: how the arms stand, without touching them."""
    return _left(config.runs)


def _left(runs: Path) -> Left:
    state = _read_state(runs)
    arms = state.get("arms", {})
    if not arms:
        return Left(False, {}, float("inf"), "Nobody has written down how the arms stand: look at them.")
    out = {name: arm["off"] for name, arm in arms.items() if not arm["folded"]}
    holding = {name: arm["held"] for name, arm in arms.items() if arm["held"]}
    age = max(0.0, time.time() - state["t"])
    words = [] if out else ["Both arms are folded up."]
    for name, off in out.items():
        how = "holding still" if arms[name]["awake"] else "LIMP"
        words.append(f"The {name} arm stands out over the desk, {off:.0f} degrees from folded, {how}.")
    words += [f"Something {mm:.0f} mm wide is in the {name} jaws." for name, mm in holding.items()]
    if state.get("stopped"):
        words.append(f"Nobody flies them: {state['stopped']}.")
    return Left(not out, holding, age, f"{' '.join(words)} ({age:.0f} s ago)")


def still_out(config: Config, state: State) -> str:
    """Has somebody left an arm out over the desk, or something in its jaws, with the motors on? "" = no, else a sentence. Whoever opens
    the arms asks this once: he can't know what they were doing, and what they hold would fall if he just began. An arm whose zeros nobody
    has measured can't be judged, and a limp one holds nothing."""
    arms = {name: arm for name, arm in _standing(config, state).items() if config.knows(f"arms.{name}.zero")}
    left = [name for name, arm in arms.items() if arm["awake"] and (not arm["folded"] or arm["held"])]
    return f"the {' and the '.join(left)} arm had been left out over the desk, or with something in its jaws" if left else ""


def stands_anywhere(config: Config) -> str:
    """Has an arm here whose stops nobody has measured? "" = no, else a sentence. It stands anywhere, and a way home would be a guess. Every other
    job asks that in `preflight`."""
    for name in config.arms:
        if not config.knows(f"arms.{name}.stops"):
            return (f"Nobody knows yet how the {name} arm stands, so it isn't flown, not even home: fold both arms up by hand. "
                    "`duo calibrate limits` comes first.")
    return ""


def note_state(runs: Path, config: Config, state: State, stopped: str) -> None:
    """Write state.json: folded or out over the desk, what is in the jaws, and who asked for the stop that is in force."""
    new = Path(runs) / f"{STATE}.new"
    new.write_text(json.dumps({"t": time.time(), "pid": os.getpid(), "stopped": stopped, "arms": _standing(config, state)}), encoding="utf-8")
    for _ in range(5):                            # Windows refuses while somebody is reading the old one
        try:
            os.replace(new, Path(runs) / STATE)
            return
        except PermissionError:
            time.sleep(0.002)


def _standing(config: Config, state: State) -> dict[str, dict[str, Any]]:
    """How each arm stands, as it is in state.json."""
    arms = {}
    for name, arm in config.arms.items():
        off = float(np.degrees(np.abs(state.q[name] - arm.home)[:4].max()))
        width, told, awake = float(state.jaws[name]), float(state.jaws_goal[name]), bool(state.awake[name])
        holds = awake and width - told > 2 and width > arm.jaws.empty + 1
        arms[name] = {"folded": off < FOLDED, "off": round(off, 1), "awake": awake, "flying": state.flying[name],
                      "jaws": round(width, 1), "jaws_goal": round(told, 1), "held": round(width, 1) if holds else 0}
    return arms


def _read_state(runs: Path) -> dict[str, Any]:
    try:
        return json.loads((Path(runs) / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ------------------------------------------------------------------ before anything moves
def hands_clear(camera: Camera, *, arms: State | None = None, config: Config | None = None, still: float = STILL,
                limit: float = 60.0) -> bool:
    """Wait until nothing has moved over the desk for `still` seconds. With `arms` the places where the arms themselves are get
    left out, so this also works while one of them is out there. False if it never came to rest within `limit`.

    `config` says which part of the picture the desk is in; without it all of the picture counts, and the arms can't be left
    out."""
    frame = camera.frame()
    counts, before = _counted(frame.image, arms, config), _small(frame.image, config)
    began = quiet_since = frame.t
    while frame.t - began < limit:
        frame = camera.frame(after=frame.t + 0.1)
        now = _small(frame.image, config)
        if ((np.abs(now - before) > SHADES) & counts).sum() >= CELLS:
            before, quiet_since = now, frame.t    # (held against the first picture of the rest, not the last: a slow hand moves, too)
        if frame.t - quiet_since >= still:
            return True
    return False


def bright_enough(frame: np.ndarray, config: Config) -> bool:
    """Could a hand be seen in this picture?"""
    return bool(_desk_part(frame, config).mean() >= config.camera.dark)


def against_starting(camera: Camera, state: State, config: Config, *, limit: float = WAITS) -> str:
    """Has somebody a hand over the desk? "" = no, and it was light enough to see one; else a sentence why nothing may start. Waits
    up to `limit` seconds for whatever moves to go away."""
    def light() -> bool:
        return bright_enough(camera.frame().image, config)

    try:
        if light() and not hands_clear(camera, arms=state, config=config, limit=limit):
            return MOVES
        return "" if light() else "It is too dark over the desk to see a hand there."      # (the lamp may have gone off meanwhile)
    except NotSeen as why:
        return f"Nobody can see whether a hand is over the desk: {why}."


class Lookout:
    """A motion.Body with somebody who looks before it starts. duo.Duo and both its hands move the arms through this one and through
    nothing else, so the first rule above holds for every job, for the calibrations and for the way home, and nobody has to think of it.

    What counts as a start: a ride, a move of the jaws or motors that go on, when nothing has flown for PAUSE seconds. Without a camera,
    in the simulator, there are no hands and nothing to look at."""

    def __init__(self, body: Body, config: Config, camera: Callable[[], Camera | None]) -> None:
        """camera = what to look through, asked anew each time."""
        self._body, self._config, self._camera = body, config, camera
        self._moved = -math.inf
        """when the arms last moved, or the desk was last seen to be clear, as far as anybody knows"""
        self.blind = False
        """True while a person has said that he has looked himself"""
        self.tell: Callable[[str], None] = lambda line: None
        """where to say what is being waited for"""
        self.starts = 0
        """rides and moves of the jaws given so far: has anything moved since ...?"""
        self._touched = ""
        """that an arm has met something, as a sentence, until the desk has been seen to be clear again or somebody has been told"""

    def __getattr__(self, what: str) -> Any:
        return getattr(self._body, what)

    def clear(self) -> bool:
        """Come back when the arms may start: at once while they move, else when nobody has a hand over the desk. -> False when somebody had, and
        may have left something there. Raises NotClear when nobody can see that, or it doesn't go away within WAITS seconds; nothing has moved then,
        and the arms hold still. When it was an arm that has just met something and was to get off it, that is said, too."""
        camera = self._camera()
        if camera is None or self.blind:
            return True
        nobody = True
        state = self._body.state()
        if not any(state.flying.values()):
            if time.monotonic() - self._moved <= PAUSE:
                return True
            against = against_starting(camera, state, self._config, limit=STILL)      # no longer than it has to be still
            if against == MOVES:
                nobody = False
                against = against_starting(camera, state, self._config, limit=SAYS)
            if against == MOVES:
                self.tell(f"{MOVES} The arms wait until it is gone.")
                against = against_starting(camera, state, self._config, limit=WAITS - SAYS)
            touched, self._touched = self._touched, ""
            if against:
                raise NotClear(f"{touched}{against} The arms hold still.")
        self._moved = time.monotonic()
        return nobody

    def looked(self) -> None:
        """Somebody has just asked `against_starting`, and may start."""
        self._moved = time.monotonic()

    def look_first(self) -> None:
        """Before the next start look in any case, however short the pause was."""
        self._moved = -math.inf

    # ---- what sets an arm going
    def ride(self, arm: str, ride: Ride) -> Ticket:
        self.clear()
        return self._started(self._body.ride(arm, ride))

    def jaws(self, arm: str, mm: float, **how: Any) -> Ticket:
        self.clear()
        return self._started(self._body.jaws(arm, mm, **how))

    def _started(self, ticket: Ticket) -> Ticket:
        self._moved = time.monotonic()
        self.starts += 1
        return ticket

    def wake(self, arm: str) -> None:
        if not self._body.state().awake[arm]:
            self.clear()
            self._body.wake(arm)

    def wait(self, *tickets: Ticket) -> list[Outcome]:
        try:
            outcomes = self._body.wait(*tickets)
        except BaseException:                     # a stop, above all: whoever starts after that looks first
            self.look_first()
            raise
        if bump := next((o for o in outcomes if o.why in ("bump", "stuck")), None):
            self._touched = f"An arm has met something with its {bump.joint}. "
        self._moved = time.monotonic()
        return outcomes

    @property
    def record(self) -> Record | None:
        return self._body.record

    @record.setter
    def record(self, record: Record | None) -> None:
        self._body.record = record


def preflight(config: Config, state: State, camera: Camera, *, measured: bool = True) -> list[str]:
    """Everything that speaks against moving, as sentences; [] = go. Light, hands, both arms where they should start from,
    servo faults, supply voltage, temperatures, and, if `measured`, numbers of an arm that nobody has measured yet."""
    against = [why] if (why := against_starting(camera, state, config, limit=10.0)) else []
    for name, arm in config.arms.items():
        off = np.degrees(np.abs(state.q[name] - arm.home)[:4])
        if not state.awake[name] and off.max() > (FOLDED if config.knows(f"arms.{name}.zero") else ROUGHLY):
            joint = JOINTS[int(off.argmax())]
            against.append(f"The {name} arm is limp and not folded up ({joint} {off.max():.0f} degrees off).")
        for what in ("stops", "zero", "jaws.counts") if measured else ():
            if not config.knows(f"arms.{name}.{what}"):
                against.append(f"Nobody has measured arms.{name}.{what} yet: `duo calibrate` does.")
        for id, joint in zip(arm.ids, (*JOINTS, "jaws")):
            health = state.health.get(id)
            if health is None:
                continue
            servo = f"Servo {id} (the {name} arm's {joint})"
            if wrong := serious(health.fault, jaws=joint == "jaws"):
                against.append(f"{servo} reports: {wrong}.")
            if health.volts < LEAST_VOLTS:
                against.append(f"{servo} gets only {health.volts:.1f} volts.")
            if health.celsius > MOST_CELSIUS:
                against.append(f"{servo} is {health.celsius:.0f} degrees hot: let it cool down.")
    return against


def _desk_part(image: np.ndarray, config: Config | None) -> np.ndarray:
    if config is None:
        return image
    u0, v0, u1, v1 = config.camera.search
    return image[v0:v1, u0:u1]


def _small(image: np.ndarray, config: Config | None) -> np.ndarray:
    """The part of the picture that counts, gray, every square of CELL x CELL pixels as one: that takes the camera's noise
    out."""
    import cv2      # here and not above: the loop's own process imports this file too, and has no use for pictures

    part = np.ascontiguousarray(_desk_part(image, config))
    gray = cv2.cvtColor(part, cv2.COLOR_BGR2GRAY) if part.ndim == 3 else part
    size = (part.shape[1] // CELL, part.shape[0] // CELL)
    return cv2.resize(gray.astype(np.float32), size, interpolation=cv2.INTER_AREA)


def _counted(image: np.ndarray, arms: State | None, config: Config | None) -> np.ndarray:
    """Which of those squares count: all but the ones an arm is in."""
    if arms is None or config is None:
        return np.ones(_small(image, config).shape, bool)
    from duo.eyes.camera import arms_in_picture      # (the same)

    return _small(arms_in_picture(arms.q, config).astype(np.uint8), config) == 0
