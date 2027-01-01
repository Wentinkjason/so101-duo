"""One process that keeps the arms, the camera and everything that is slow to load, and does one job after the other.

`duo serve` is this. Every other command finds it through a pipe of this computer (a named pipe on Windows, a socket file elsewhere:
never a network port), hands over its job and prints what comes back. When there is none yet, the first job starts it.

    client -> server    {"do": "tower", ..., "stop": which stop was in force when it was typed: see guard.StopFlag.which}
    server -> client    ("say", a line of text), any number of them, then ("end", how it ended: see CODES)
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import queue
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Mapping
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path
from typing import TYPE_CHECKING, Any

from duo import guard
from duo.config import MEASURED, Config, load, own_folder
from duo.errors import ConfigError, DriverGone, DuoError, NotSafe, PortTaken, ServoError, Stopped

if TYPE_CHECKING:
    from duo.duo import Duo

DONE, NOT_DONE, NOT_STARTED, STOPPED = range(4)
"""how a job ends, and what the `duo` command ends with"""
STARTS_IN = 60.0
"""seconds a server may take until it answers: on a new computer some parts are compiled first"""


# ------------------------------------------------------------------ the side that has the arms
def serve(config_path: str | None = None, *, open_duo: Callable[[Config], Duo] | None = None) -> int:
    """Keep one duo.duo.Duo and do what comes in over a local pipe, one job at a time. Opens no network port. open_duo = how to get
    at the arms, for trying this without them."""
    config = load(config_path)
    config.runs.mkdir(parents=True, exist_ok=True)
    if running(config):
        print("a server for this desk is running already")
        return NOT_STARTED
    if sys.platform != "win32":
        Path(_address(config)).unlink(missing_ok=True)                             # left behind by one that was killed
    waiting: queue.SimpleQueue[tuple[Connection, Mapping[str, Any]]] = queue.SimpleQueue()
    keeper = Keeper(config, open_duo)
    with Listener(_address(config), authkey=_key(config)) as door:
        threading.Thread(target=_take_orders, args=(door, waiting, keeper), name="orders", daemon=True).start()
        _note(f"ready for jobs ({config.file}). Ctrl-C ends this; the arms then hold still where they are")
        try:
            while True:
                try:
                    talk, job = waiting.get(timeout=0.5)                           # (or Ctrl-C wouldn't get through)
                except queue.Empty:
                    continue
                with talk:
                    asked = f"{time.strftime('%H:%M:%S')} { {k: v for k, v in job.items() if k != 'stop'} }"
                    if _has_gone(talk):
                        _note(f"{asked}: whoever asked for it has gone, so it isn't done")
                        continue
                    _note(asked)
                    how = DONE if job["do"] == "end" else keeper.do(job, lambda line, talk=talk: _tell(talk, "say", line))
                    _tell(talk, "end", how)
                if job["do"] == "end":
                    return DONE
        except KeyboardInterrupt:
            return STOPPED
        finally:
            keeper.close()


def _take_orders(door: Listener, waiting: queue.SimpleQueue, keeper: Keeper) -> None:
    """Whoever comes while a job is being done is told that he has to wait."""
    while True:
        try:
            talk = door.accept()
            job = talk.recv()
        except (OSError, EOFError, AuthenticationError):
            if door._listener is None:            # noqa: SLF001 (it is closed, and the library has no other way to ask)
                return
            continue                              # somebody came and went, or doesn't know the key
        if keeper.busy:
            _tell(talk, "say", f"The arms are busy with {keeper.busy!r}. This one is next.")
        waiting.put((talk, job))


def _has_gone(talk: Connection) -> bool:
    """Has whoever asked closed his window while he waited? He sends nothing more, so all there could be to read is the end of the line."""
    try:
        return talk.poll()
    except OSError:
        return True


def _note(line: str) -> None:
    """One line for the window or the log of this process. When the disk is full, nobody reads it, and the jobs go on."""
    with contextlib.suppress(OSError):
        print(line, flush=True)


def _tell(talk: Connection, what: str, value: object) -> None:
    """Whoever asked may have gone. The job goes on all the same."""
    with contextlib.suppress(OSError, ValueError):
        talk.send((what, value))


class Keeper:
    """The one Duo, from the first job that needs it. Opened anew when a number in the files has changed or the driver is gone."""

    def __init__(self, config: Config, open_duo: Callable[[Config], Duo] | None = None) -> None:
        self.config, self._open, self.duo = config, open_duo, None
        self._read = self._dates()
        self.busy = ""
        """the job that is being done right now"""

    def do(self, job: Mapping[str, Any], say: Callable[[str], None]) -> int:
        """-> one of CODES. Never raises: whatever goes wrong is said, and the next job can come."""
        from duo import jobs

        self.busy = job["do"]
        try:
            self._look_at_the_files()
            if jobs.needs_arms(job):
                return self._with_arms(job, say)
            if self.duo is not None:
                return run(self.duo, job, say)
            onlooker = self._onlooker()
            try:
                return run(onlooker, job, say)
            finally:
                onlooker.close()
        except (DuoError, OSError) as why:
            say(str(why))
            return NOT_STARTED
        finally:
            if self.duo is not None and (job["do"] == "calibrate" or not self._alive()):
                self.close()
            self.busy = ""

    def _with_arms(self, job: Mapping[str, Any], say: Callable[[str], None]) -> int:
        """A job that moves them. While a stop is in force only `duo home` may, and only when it was typed after that stop: one that has
        waited in the queue since before doesn't know of it, nor does one whose arms were being opened when somebody said stop."""
        flag, home = guard.StopFlag(self.config.runs), job["do"] == "home"
        known = job.get("stop", flag.which())
        if flag.which() not in (0, known):
            return self._said_since(flag, say)
        if flag.is_up() and not home:
            raise self._stopped(flag)
        if self.duo is None:
            self.duo = self._opened()             # seconds, in which somebody may say stop
            left = guard.still_out(self.config, self.duo.body.state())
            if left and not flag.is_up():
                flag.up(left)
                if not home:
                    raise self._stopped(flag)
                known = flag.which()
        stopped = flag.why() if flag.is_up() else ""
        if not flag.down(known):
            return self._said_since(flag, say)
        how = run(self.duo, job, say, runs=self.config.runs)
        if how == NOT_STARTED and stopped and not flag.is_up():
            flag.up(stopped)                      # the way home was refused, so nothing has been lifted
        if how != DONE:
            left = guard.left(self.config)
            say(left.words if left.folded or home else f"{left.words} `duo home` folds both arms up.")
        return how

    @staticmethod
    def _said_since(flag: guard.StopFlag, say: Callable[[str], None]) -> int:
        say(f"Stopped ({flag.why()}) after this had been asked for, so it isn't done.")
        return STOPPED

    @staticmethod
    def _stopped(flag: guard.StopFlag) -> NotSafe:
        return NotSafe(f"The arms were stopped ({flag.why()}). `duo home` folds them up, and then they may move again.")

    def close(self) -> None:
        duo, self.duo = self.duo, None
        if duo is not None:
            with contextlib.suppress(DuoError, OSError):
                duo.close()

    def _opened(self) -> Duo:
        if self._open is not None:
            return self._open(self.config)
        from duo.duo import Duo

        return Duo.open(self.config)

    def _onlooker(self) -> Any:
        from duo.eyes.camera import Camera
        from duo.eyes.look import Eyes
        from duo.jobs import Onlooker

        return Onlooker(self.config, Eyes(Camera(self.config.camera), self.config))

    def _alive(self) -> bool:
        try:
            self.duo.body.state()
        except (DriverGone, ServoError):
            return False
        return True

    def _dates(self) -> list[float]:
        return [file.stat().st_mtime if file.exists() else 0.0 for file in (self.config.file, self.config.file.with_name(MEASURED))]

    def _look_at_the_files(self) -> None:
        if self._dates() != self._read:
            self.close()
            self.config = load(self.config.file)
            self._read = self._dates()


def run(duo: Any, job: Mapping[str, Any], say: Callable[[str], None], *, runs: Path | None = None) -> int:
    """One job with this Duo. -> one of CODES; what went wrong is the last thing said. runs = where to keep a record of it: one is written
    however the job ends, also when the arms or this program are gone by then."""
    from duo import jobs
    from duo.record import Record

    record = Record(runs, job["do"]) if runs is not None and jobs.needs_arms(job) else None
    body, how, why = getattr(duo, "body", None), NOT_DONE, "the server was ended in the middle of it"
    starts = getattr(body, "starts", 0)

    def note(line: str) -> None:
        if record is not None:
            record.note(line)
        say(line)

    try:
        if body is not None:
            body.tell, duo.doubts = note, ()     # each job is told of them anew
            body.look_first()                     # this one may have waited its turn, and begins the moment the last one is over
        if record is not None:
            body.record = record
        how, why = (DONE, "") if jobs.do(duo, job, note) else (NOT_DONE, "")
    except Stopped as stopped:
        how, why = STOPPED, f"Stopped: {stopped}"
    except (NotSafe, PortTaken, ConfigError) as no:
        how, why = NOT_STARTED if getattr(body, "starts", 0) == starts else NOT_DONE, str(no)
    except NotImplementedError:
        how, why = NOT_STARTED, f"{job['do']!r} isn't built yet"
    except DuoError as wrong:
        why = str(wrong)
    except Exception as bug:                      # noqa: BLE001 (a bug in one job must not take the arms' keeper with it)
        with contextlib.suppress(OSError):
            traceback.print_exc()
        why = f"this should not have happened: {type(bug).__name__}: {bug}"
    finally:
        if why:
            note(why)
        if record is not None:
            with contextlib.suppress(DuoError):   # the arms may be gone: what there is gets written down all the same
                body.record = None
            try:
                _look_for_loose_screws(record.close(why or ("done" if how == DONE else "not done")), duo.config, say)
            except OSError as full:
                say(f"(No record of this job: {full})")
    return how


def _look_for_loose_screws(folder: Path, config: Config, say: Callable[[str], None]) -> None:
    """After every job: did a hand swing to and fro while it should have flown evenly?"""
    from duo import motion, record

    _, ticks = record.read(folder)
    for name, arm in config.arms.items():
        if (mm := motion.shaking(ticks, arm)) > motion.SHAKES:
            say(f"The {name} hand swung to and fro by {mm:.0f} mm: something on that arm is loose. Look at its screws, and at the clamp of its base.")


# ------------------------------------------------------------------ the side that asks
def ask(job: Mapping[str, Any], *, config_path: str | None = None, start: bool = True) -> int:
    """Hand a job to the running server (start one if there is none), print what it says while it works, return how it ended.
    Ctrl-C here is `duo stop`."""
    config = load(config_path)
    job = {**job, "stop": guard.StopFlag(config.runs).which()}                     # now, and not when its turn comes
    talk = _call(config)
    if talk is None and start:
        print("Starting the server. That takes a few seconds, once.", flush=True)
        talk = _started(config)
    if talk is None:
        print(f"There is no server for this desk{f', and none would start: see {_log(config)}' if start else ''}.", file=sys.stderr)
        return NOT_STARTED
    with talk:
        talk.send(job)
        while True:
            try:
                while not talk.poll(0.2):         # not for ever: Ctrl-C has to get through
                    pass
                what, value = talk.recv()
            except KeyboardInterrupt:
                print(guard.stop(config, why="Ctrl-C").words, flush=True)
                continue
            except (EOFError, OSError):
                print("The server is gone. `duo home` starts a new one and folds the arms up.", file=sys.stderr)
                return NOT_DONE
            if what == "end":
                return int(value)
            print(value, flush=True)


def running(config: Config) -> bool:
    """Is there a server for this desk?"""
    talk = _call(config)
    if talk is not None:
        talk.close()                              # the server takes no notice of somebody who says nothing
    return talk is not None


def _call(config: Config) -> Connection | None:
    """The server's pipe. None = nobody is there."""
    if not _key_file(config).exists():
        return None
    try:
        return Client(_address(config), authkey=_key(config))
    except (OSError, EOFError, AuthenticationError):
        return None


def _started(config: Config) -> Connection | None:
    how = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if sys.platform == "win32" else {"start_new_session": True}
    config.runs.mkdir(parents=True, exist_ok=True)
    with open(_log(config), "a", encoding="utf-8") as log:
        process = subprocess.Popen([sys.executable, "-m", "duo", "serve", "--config", str(config.file)], stdin=subprocess.DEVNULL, stdout=log, stderr=log, **how)
    late = time.monotonic() + STARTS_IN
    while time.monotonic() < late and process.poll() is None:
        talk = _call(config)
        if talk is not None:
            return talk
        time.sleep(0.1)
    return None


def _log(config: Config) -> Path:
    return config.runs / "server.log"


def _name(config: Config) -> str:
    """One for every desk: made from where its duo.toml is. Not from the runs folder: that may be deleted or moved while a server runs."""
    return f"duo-{hashlib.sha256(str(config.file.resolve()).encode()).hexdigest()[:16]}"


def _address(config: Config) -> str:
    name = _name(config)
    return rf"\\.\pipe\{name}" if sys.platform == "win32" else str(Path(tempfile.gettempdir()) / f"{name}.sock")


def _key_file(config: Config) -> Path:
    return own_folder() / f"{_name(config)}.key"


def _key(config: Config) -> bytes:
    """Only who can read this person's own folder may give orders."""
    _key_file(config).parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileExistsError), open(_key_file(config), "x", encoding="utf-8", opener=lambda f, how: os.open(f, how, 0o600)) as new:
        new.write(secrets.token_hex(32))
    return _key_file(config).read_text(encoding="utf-8").encode()
