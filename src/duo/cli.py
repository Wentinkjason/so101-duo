"""One command for one job. None of them wants a pixel, an angle or a coordinate.

    duo look                        what is on the desk, with a picture of it
    duo tidy | tower | house        build it
    duo jenga [--turns 3]           push one out, catch it, put it back; --turns 0 only stands the tower up
    duo pass [WHAT]                 from one hand to the other, in the air (WHAT: a name from `duo look`; else the nearest)
    duo home [--blind]              fold both arms up, from wherever they are (--blind: the camera is broken, and you have seen for yourself
                                    that nobody reaches in)
    duo stop                        stop now: both arms hold still
    duo serve                       keep the arms, the camera and the planner ready; every other command uses it, and starts
                                    it when it isn't there. `duo serve --end` ends it
    duo new                         a new desk: writes a duo.toml here and says what to put into it
    duo calibrate [WHAT] [--arm left|right]
                                    measure this desk and these arms; without WHAT: which one is next, and what it takes
    duo config                      every number, where it came from and how old it is
    duo ports                       which servo boards are plugged in
    duo runs [N]                    the last jobs and how they went

    duo wheel | handshake | dance | draw FILE       aren't built yet

    --sim [DESK]   do it in the simulator, on a desk full of logs, or on one that `duo look` has saved (runs/look.json). It opens no port and no
                   camera, and all it writes goes into runs/sim. Without a duo.toml it takes the example's desk
    --dry          say what would be done, in words and as a picture, and move nothing
    --config FILE  another duo.toml
    --stacks       take logs from stacks as well. Else whatever belongs to something 40 mm high or more is left alone

Ends with 0 when the job is done, 1 when it isn't (the reason is the last line), 2 when it didn't start, 3 when it was stopped.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from duo.errors import ConfigError, DuoError, NotSafe
from duo.shows import SHOWS

if TYPE_CHECKING:
    from duo.config import Config
    from duo.eyes.camera import Camera
    from duo.world import Desk

# Nothing else is imported up here: most of this package takes a second to load, and `duo stop` can't wait that long.

NOT_STARTED, STOPPED = 2, 3
NOT_BUILT = ("wheel", "handshake", "dance", "draw")
"""shows that have a plan and no hands yet: nothing is started for them"""
CALIBRATIONS = ("limits", "camera", "hand", "touch", "jaws", "lag", "meet")
"""calibrate.ORDER, which takes too long to load for a `duo stop`"""
LETS_GO = 10.0
"""seconds that a server may take to let go of the arms when it is ended"""
THROWN = 10
"""how many logs lie about in the simulator when nobody names a desk"""


def parser() -> argparse.ArgumentParser:
    """All commands and options; the shows come from shows.SHOWS."""
    every = argparse.ArgumentParser(add_help=False)
    every.add_argument("--config", metavar="FILE", help="another duo.toml")
    job = argparse.ArgumentParser(add_help=False, parents=[every])
    job.add_argument("--sim", nargs="?", const="", metavar="DESK", help="in the simulator; DESK = a desk that `duo look` has saved")
    drawn = argparse.ArgumentParser(add_help=False, parents=[job])
    drawn.add_argument("--dry", action="store_true", help="say what would be done, and move nothing")
    drawn.add_argument("--stacks", action="store_true", help="take logs from stacks as well")
    top = argparse.ArgumentParser(prog="duo", description="Two small arms and a camera.", epilog=(__doc__ or "").split("\n\n")[-1])
    commands = top.add_subparsers(dest="do", required=True, metavar="COMMAND")

    def add(name: str, words: str, parent: argparse.ArgumentParser) -> argparse.ArgumentParser:
        listed = {} if name in NOT_BUILT else {"help": words}
        return commands.add_parser(name, description=words[0].upper() + words[1:] + ".", parents=[parent], **listed)

    add("look", "what is on the desk, with a picture of it", job)
    for name, (_, words) in SHOWS.items():
        show = add(name, words, drawn)
        if name in ("tidy", "tower", "wheel"):
            show.add_argument("what", nargs="*", metavar="KIND", help={"tower": "the kinds of blocks, bottom first"}.get(name, "only these kinds of blocks"))
        elif name == "draw":
            show.add_argument("what", nargs=1, metavar="FILE", help="an svg file with the lines")
        elif name == "jenga":
            show.add_argument("--turns", type=int, default=1, metavar="N", help="how many logs to push out (1); 0 = only stand the tower up")
    add("pass", "a log from one hand to the other, in the air", job).add_argument("what", nargs="*", metavar="WHAT", help="its name, from `duo look`; else the nearest")
    add("home", "fold both arms up, from wherever they are", job).add_argument(
        "--blind", action="store_true", help="without the camera, when it is broken: see for yourself that nobody reaches in")
    add("stop", "stop now: both arms hold still, motors on", every)
    add("serve", "keep the arms, the camera and the planner ready for every other command", every).add_argument("--end", action="store_true", help="end the one that is running")
    add("new", "a new desk: writes a duo.toml here and says what to put into it", argparse.ArgumentParser(add_help=False))
    calibrate = add("calibrate", "measure this desk and these arms; without WHAT: which one is next, and what it takes", job)
    calibrate.add_argument("what", nargs="?", metavar="WHAT", choices=CALIBRATIONS, help=", ".join(CALIBRATIONS[:-1]) + f" or {CALIBRATIONS[-1]}, in this order")
    calibrate.add_argument("--arm", choices=("left", "right"), help="only this one")
    add("config", "every number, where it came from and how old it is", every)
    add("ports", "which servo boards are plugged in", every)
    add("runs", "the last jobs and how they went", every).add_argument("n", nargs="?", type=int, default=10, metavar="N")
    return top


def main(argv: Sequence[str] | None = None) -> int:
    """What the `duo` command runs."""
    asked = vars(parser().parse_args(_kinds_apart(sys.argv[1:] if argv is None else argv)))
    name, config_path, sim, end = asked["do"], asked.pop("config", None), asked.pop("sim", None), asked.pop("end", False)
    try:
        if name in NOT_BUILT:
            raise NotSafe(f"`duo {name}` isn't built yet")
        if name == "new":
            return _new()
        if name == "stop":
            return _stop(config_path)
        if name == "serve":
            return ask({"do": "end"}, config_path=config_path, start=False) if end else serve(config_path)
        if name in ("config", "ports", "runs") or name == "calibrate" and asked["what"] is None:
            return {"config": _config, "ports": _ports, "runs": _runs, "calibrate": _stale}[name](config_path, asked)
        if name == "calibrate":
            if asked["what"] == "limits":
                return _by_hand(config_path, asked["arm"], sim is not None)
            asked["what"] = [asked["what"]]
        job = {k: v for k, v in asked.items() if v is not None and v is not False and v != []}      # (0 is something that was typed)
        if sim is not None:
            return _in_the_simulator(config_path, job, sim)
        if job.get("dry") or name == "look":
            return _watch_only(config_path, job)
        if name == "home":
            _somebody_knows_the_arms(config_path)
        how = ask(job, config_path=config_path)
        if name == "calibrate" and how == 0:
            _say_whats_next(config_path)
        return how
    except DuoError as why:
        print(why, file=sys.stderr)
        return NOT_STARTED


def _somebody_knows_the_arms(config_path: str | None) -> None:
    """The server asks the same; but for this no server has to be started, which would open the port and the camera."""
    from duo.config import load
    from duo.guard import stands_anywhere

    if why := stands_anywhere(load(config_path)):
        raise NotSafe(why)


def _kinds_apart(argv: Sequence[str]) -> list[str]:
    """`duo tower --sim log`: the word after --sim is a desk when it is a file, or is called like one. Else it is what the command is about, and
    --sim stands by itself."""
    words = list(argv)
    if "--sim" in words[:-1]:
        n = words.index("--sim")
        word = words[n + 1]
        if not word.startswith("-") and not word.endswith(".json") and not Path(word).is_file():
            words.append(words.pop(n))
    return words


def serve(config_path: str | None = None) -> int:
    """Keep one duo.duo.Duo and do what comes in over a local pipe, one job at a time. Opens no network port. See duo.server."""
    from duo import server

    return server.serve(config_path)


def ask(job: dict[str, Any], *, config_path: str | None = None, start: bool = True) -> int:
    """Hand a job to the running server (start one if there is none), print what it says while it works, return how it ended.
    Ctrl-C here is `duo stop`."""
    from duo import server

    return server.ask(job, config_path=config_path, start=start)


# ------------------------------------------------------------------ jobs
def _watch_only(config_path: str | None, job: dict[str, Any]) -> int:
    """Nothing moves, so this needs no arms. But if a server has the camera, it is the one to ask."""
    from duo.config import load
    from duo.eyes.camera import Camera
    from duo.eyes.look import Eyes
    from duo.jobs import Onlooker
    from duo.server import run, running

    config = load(config_path)
    if running(config):
        return ask(job, config_path=config_path, start=False)
    camera = Camera(config.camera)
    try:
        if job["do"] == "look" and not config.knows("camera.h"):
            return _first_picture(config, camera)
        return run(Onlooker(config, Eyes(camera, config)), job, print)
    finally:
        camera.close()


def _first_picture(config: Config, camera: Camera) -> int:
    """Nobody knows yet where a pixel lies on the desk. But what the camera sees says what to type into duo.toml."""
    from duo.record import save_picture

    picture, config_runs = camera.frame().image, config.runs
    config_runs.mkdir(parents=True, exist_ok=True)
    save_picture(config_runs / "look.jpg", picture)
    print(f"This is what the camera sees, {picture.shape[1]} x {picture.shape[0]} pixels: {config_runs / 'look.jpg'}\n"
          f"camera.search in {config.file.name} has to be the part of it that the desk is in: left, top, right, bottom. It is {list(config.camera.search)}.\n"
          "What lies there can be told once the camera has been measured: `duo calibrate` says how.")
    return 0


def _in_the_simulator(config_path: str | None, job: dict[str, Any], desk: str) -> int:
    """The same job with the same code, on a desk that isn't there. What it looks like in the end is in runs/sim.png. Everything else that is
    written, records, pictures and what a calibration finds, goes into runs/sim: the real arms never fly by a number from in here."""
    import shutil
    from dataclasses import replace

    import numpy as np

    from duo import sketch
    from duo.config import MEASURED
    from duo.duo import Duo
    from duo.plan.handover import STORED
    from duo.server import run
    from duo.trust import Trust

    real = _desk_or_example(config_path)
    own = real.runs / "sim"
    own.mkdir(parents=True, exist_ok=True)
    config = replace(real, runs=own, file=own / real.file.name)
    if (real.runs / STORED).exists():
        shutil.copy2(real.runs / STORED, own)     # where both hands can meet was worked out, and holds in here as well
    # How a block moves when it is let go of was measured with the real hands. The simulated ones do it in their own way.
    config = replace(config, arms={name: replace(arm, landing=np.zeros_like(arm.landing)) for name, arm in config.arms.items()})
    start = Trust(config).of(_saved(desk, config)) if desk else _thrown(config)
    with Duo.open(config, sim=start) as duo:
        how = run(duo, job, print)
        sketch.draw(duo.world.desk(), config, path=real.runs / "sim.png")
        print(f"Simulated, {duo.body.state().t:.0f} s of it. The desk afterwards: {real.runs / 'sim.png'}")
        if job["do"] == "calibrate":
            print(f"What was measured in there is in {own / MEASURED}. Your own arms keep their numbers.")
        if how not in (0, 1):
            duo.body.hold()
    return how


def _desk_or_example(config_path: str | None) -> Config:
    """duo.toml; or, when there is none and nobody has named one, the example's desk, with a runs folder in here."""
    from dataclasses import replace

    from duo.config import example, find, load

    if config_path is not None or find() is not None:
        return load(config_path)
    print("There is no duo.toml here, so this is the example's desk.")
    return replace(load(example()), runs=Path.cwd() / "runs")


def _saved(desk: str, config: Config) -> Desk:
    """With what duo.toml says today about the things that never move, and not what it said when the desk was saved."""
    from dataclasses import replace

    from duo.world import Desk

    try:
        found, names = Desk.load(desk), {s.name for s in config.desk.fixed}
        return replace(found, fixed=(*config.desk.fixed, *(s for s in found.fixed if s.name not in names)))
    except (OSError, ValueError, KeyError, TypeError) as why:
        raise ConfigError(f"{desk} is no desk that `duo look` has saved: {type(why).__name__}, {why}") from None


def _thrown(config: Config, seed: int = 4) -> Desk:
    """Logs as if somebody had thrown them on the desk, in front of both arms, none on top of another."""
    import numpy as np

    from duo.world import Desk, Thing, apart, solid

    rng, (near, far), things = np.random.default_rng(seed), config.desk.reach, []
    log = config.kinds["log"]
    while len(things) < THROWN:
        base, way, away = config.arm("left" if len(things) % 3 else "right").base, rng.uniform(-1.0, 1.0), rng.uniform(near + 15, far - 15)
        t = Thing("log", f"log {len(things) + 1}", float(base.x + away * math.sin(way)), float(base.z + 30.4 - away * math.cos(way)),
                  float(rng.uniform(0, math.pi)), up=str(rng.choice(["flat", "flat", "edge"])))
        if all(apart(solid(log, t), solid(log, o)) > 3.0 for o in things) and all(apart(solid(log, t), s) > 3.0 for s in config.desk.fixed):
            things.append(t)
    return Desk(tuple(things), config.desk.fixed, kinds=tuple(config.kinds.values()))


# ------------------------------------------------------------------ what needs no arms at all
def _stop(config_path: str | None) -> int:
    """Has to work whatever else is broken: also with a duo.toml that can't be read, or with none."""
    _flag_up(config_path)
    from duo import guard
    from duo.config import load

    try:
        config = load(config_path)
    except Exception:                             # noqa: BLE001 (a slip in the file, or no file: guard.stop finds the arms without it)
        config = None
    print(guard.stop(config).words)
    return 0


def _flag_up(config_path: str | None) -> None:
    """The stop flag is only a file in the runs folder, so it can be there long before the rest of this package is loaded. guard.stop does
    the same again with all due care, and waits until the arms hold still."""
    import tomllib

    here = [Path(config_path)] if config_path else [folder / "duo.toml" for folder in (Path.cwd(), *Path.cwd().parents)]
    file = next((f for f in here if f.is_file()), None)
    try:
        if file is not None:
            (file.parent / tomllib.loads(file.read_text(encoding="utf-8")).get("runs", "runs") / "stop").write_text("duo stop\n", encoding="utf-8")
    except Exception:                             # noqa: BLE001 (no runs folder yet, or something in the file that can't be: guard.stop is next)
        pass


def _config(config_path: str | None, asked: dict[str, Any]) -> int:
    from duo.calibrate import stale
    from duo.config import load

    config = load(config_path)
    values = _numbers(config)
    wide = max((len(name) for name in config.origin), default=0)
    for name, source in sorted(config.origin.items()):
        value = str(values.get(name, ""))
        print(f"{name:{wide}}  {value if len(value) < 60 else value[:57] + '...':60}  {source}")
    for line in stale(config):
        print(f"to be measured: {line}")
    for line in _too_wide(config):
        print(line)
    return 0


def _too_wide(config: Config) -> list[str]:
    """For each arm whose jaws have been measured, but not with the widest things they may be asked to hold: by what they open for those."""
    sides = {(width, name) for name, kind in config.kinds.items() for width in kind.size}
    lines = []
    for name, arm in config.arms.items():
        wide = [f"{width:.0f} (a {kind})" for width, kind in sorted(sides) if width > arm.jaws.measured]
        if wide and config.knows(f"arms.{name}.jaws.counts"):
            lines.append(f"arms.{name}.jaws: measured up to {arm.jaws.measured:.0f} mm. Wider than that they open as an SO-101's do, which nobody has "
                         f"measured on this arm: {', '.join(wide)} mm")
    return lines


def _numbers(config: Config) -> dict[str, Any]:
    """Dotted name -> the value, as it stands in the two files; what was measured counts."""
    import tomllib

    from duo.config import MEASURED

    found: dict[str, Any] = {}

    def walk(table: dict[str, Any], name: str) -> None:
        for key, value in table.items():
            dotted = f"{name}.{key}" if name else key
            found[dotted] = value
            if isinstance(value, dict):
                walk(value, dotted)

    for file in (config.file, config.file.with_name(MEASURED)):
        if file.exists():
            walk(tomllib.loads(file.read_text(encoding="utf-8")), "")
    return found


def _stale(config_path: str | None, asked: dict[str, Any]) -> int:
    from duo.calibrate import stale
    from duo.config import load

    print("\n".join(stale(load(config_path))) or "Everything has been measured, and not too long ago.")
    _say_whats_next(config_path)
    return 0


def _say_whats_next(config_path: str | None) -> None:
    from duo.calibrate import next_one
    from duo.config import load

    if line := next_one(load(config_path)):
        print(line)


def _by_hand(config_path: str | None, arm: str | None, sim: bool) -> int:
    """`duo calibrate limits`: in this window and not in the server, because whoever moves the arm has to read what to do. Needs no camera."""
    import time

    from duo import calibrate, guard, server
    from duo.config import load

    if sim:
        raise NotSafe("`limits` is done by a person's hands on a limp arm, and in the simulator there is neither. Nothing was opened.")
    config = load(config_path)
    if server.running(config):                    # it may have the arms, and only one program can
        server.ask({"do": "end"}, config_path=config_path, start=False)
        late = time.monotonic() + LETS_GO
        while guard.PortLock(config.runs).owner() is not None and time.monotonic() < late:
            time.sleep(0.05)
    try:
        good = all(m.good for m in calibrate.by_hand(config, arm=arm))
    except KeyboardInterrupt:
        print("\nEnded. Of the arm that wasn't finished nothing was written down.")
        return STOPPED
    if good:
        _say_whats_next(config_path)
    return 0 if good else 1


def _new() -> int:
    """duo.toml for somebody who has none. The number of the servo board is put in when there is only one it can be; no port is opened for that."""
    from duo.bus import find_boards
    from duo.config import example

    file, text, boards = Path.cwd() / "duo.toml", example().read_text(encoding="utf-8"), [serial for _, serial in find_boards() if serial]
    if file.exists():
        raise ConfigError(f"there is a {file} already")
    if len(boards) == 1:
        text = text.replace('serial = "0000000000"', f'serial = "{boards[0]}"')
    file.write_text(text, encoding="utf-8", newline="\n")
    print(f"""{file} is there. It describes the desk of the example, so go through it once:
  board.serial    {'the servo board that is plugged in now' if len(boards) == 1 else '`duo ports` prints it'}
  camera.source   the number of your webcam, or its address. Then `duo look` shows what it sees, for camera.search
  desk, arms      a tape measure is good enough. Both arms stand at the same edge, the left one is at x = 0
  kinds           what your blocks measure
Then type `duo calibrate`. Each time it says what is to be measured next, and what has to be on the desk for it.""")
    return 0


def _ports(config_path: str | None, asked: dict[str, Any]) -> int:
    from duo.bus import find_boards

    boards = find_boards()
    for port, serial in boards:
        print(f"{port}  serial number {serial}")
    if not boards:
        print("No servo board is plugged in, or it has no power.")
    return 0 if boards else 1


def _runs(config_path: str | None, asked: dict[str, Any]) -> int:
    from duo.config import load

    folders = sorted((f.parent for f in load(config_path).runs.glob("*/job.json")), reverse=True)[:max(0, asked["n"])]
    for folder in reversed(folders):
        try:
            job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
            print(f"{job['began']}  {job['job']:10} {job['seconds']:5.0f} s  {job['how']}  ({folder.name})")
        except (OSError, ValueError, KeyError):   # the disk was full, or the computer went off
            print(f"{folder.name}: what is written there can't be read")
    if not folders:
        print("Nothing has been done yet.")
    return 0
