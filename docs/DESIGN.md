# Design

What each module owns and promises, why it is made like that, and what was measured. Signatures in here are the ones in `src/duo`; when the two disagree, the code is right and this text has to be fixed.

This program replaces an older one by the same people, which moved the same two arms with many scripts and 198 settings typed in by hand. That one isn't published. Where this text says "the old program", it is there for what was learned or measured with it, and nobody needs it to understand the rest.

**Measured** means: on 2026-12-31, from the logs of real runs or by running code by itself. What comes from older notes about the real arms is marked as such where it matters.

**What is where:** [0 Basics](#0-basics) (frame, units, processes, layers) · [1 Modules](#1-modules) · [2 Every number that belongs to one desk](#2-every-number-that-belongs-to-one-desk) · [3 One job from start to finish](#3-one-job-from-start-to-finish) · [4 Both arms, one wire, one owner](#4-both-arms-one-wire-one-owner) (stop, crash, safety) · [5 Without the arms](#5-without-the-arms) · [6 What has to be shown](#6-what-has-to-be-shown) · [7 What is left out, and why](#7-what-is-left-out-and-why) · [8 Third-party pieces](#8-third-party-pieces) · [9 `arrange`](#9-arrange-every-building-job-is-a-drawing) · [10 Doubts](#10-doubts) · [11 By the clock](#11-by-the-clock)

## Look at these decisions first

1. **No number is typed for a job.** Not a pixel, not an angle, not a coordinate: see 0.5.
2. **The 100 Hz loop runs in a process of its own,** started and owned by `duo serve`. In one process the loop starves whenever anything else holds Python's global lock: up to a full second in the test in 4.1. To everybody else it still looks like one long-lived program.
3. **Joint angles are radians from the URDF's zero, the same for both arms.** Servo counts exist only in `bus.py` and `calibrate/`. Describe one arm as "the other one's counts plus an offset", and a new calibration of the one silently moves the other.
4. **Heights are counted from the desk top** (y = 0).
5. **Two settings files:** `duo.toml` is written by a person, `duo.measured.toml` only by `duo calibrate`.
6. **Every building job is one engine and a drawing** (section 9). A prototype was given a real collapsed pile, as labelled from its picture: 6 moves to the standing tower, about 38 s of arm time, found in 0.9 s (geometry only, nothing moved). With the old program only taking that pile apart took 15.7 minutes, and the arm moved for 61 s of them.
7. **A stop holds; it never lets go.** If the program doesn't answer within 0.3 s it is ended, and the servos hold by themselves.
8. **MuJoCo is a normal dependency,** not only for the simulator: two claws 5 mm apart need exact distances.

---

## 0. Basics

### 0.1 The frame

Seen from above, which is also how the camera sees it:

```
                              far edge of the desk
      z = -300  +------------------------------------------------------+
                |                                                      |
                |           x   a block at (-60, -190)                 |
                |                                                      |
                |                                                      |
      z = -100  |                                                      |
                |                                                      |
                |                 yaw:   0 deg  ---->  along +x        |
                |                       90 deg    |    toward the arms |
      z =    0  |              +----> x           v         +          |     + = each arm's own origin
                |              |                            |          |
      z = +30.4 |             (o) left arm                 (o) right   |   (o) = its pan axle
                +--------------|---------------------------------------+
                               v z         people sit here
                             x = 0                       x = 288.5
```

- **x** points right as the arms look out, **z** toward the arms (farther away is more negative), **y** up from the desk top. Millimetres.
- The origin is on the desk top, 30.4 mm in front of the left arm's pan axle.
- **yaw** turns from +x toward +z: clockwise in this picture. A block's yaw is the direction of its longest side seen from above. A box turned end for end is the same box, so a log's yaw counts modulo 180 degrees.
- Each arm also has **its own frame**: the same directions, its own origin, y from the underside of its base plate. Only `kinematics.Base` converts. Everything in `kinematics` is in the arm's frame, everything in `world`, `eyes` and every public call of `hand` and `duo` is in the desk's.

The claw, from the side, with the arm to the left:

```
      lean 0            lean 45             lean 90
         |                 \
         |                  \               ------->     outward
         v                   \
      straight down                         level
```

### 0.2 Units and words

| Thing | In code | In the toml files and on the screen |
|---|---|---|
| lengths | mm | mm |
| angles | radians | degrees |
| time | seconds | seconds |
| joints | 5 radians: pan, lift, elbow, wrist, roll | degrees |
| jaws | mm between the pads | mm |
| servo positions | raw counts, 4096 a turn, only in `bus` and `calibrate` | raw counts, only in `duo.measured.toml` |

One count is 0.0879 degrees or 0.001534 rad. **Finger** = the jaw that is part of the hand; **thumb** = the jaw that swings. **Tool point** = on the finger's pad, between the tips. **Foot** = height of a thing's underside. **flat / edge / end** = lying on its largest, its long narrow, or its smallest side; the labelled pictures in `tests/data/wood` use the same words.

### 0.3 Who runs where

```
  duo tidy ----.                       +--------------------- duo serve ----------------------+
               |     local pipe        |  Duo: eyes, planner, hands, shows                    |
               '---------------------->|       |  rides (pipe)          ^  where the arms are |
                                       |       v                        |  (shared memory)    |
                    a file, the        |  +--- driver process --------------------------+     |
  duo stop --------- stop flag ------->|  |   motion.Loop at 100 Hz, high priority      |     |
                                       |  +------------------|--------------------------+     |
                                       +---------------------|--------------------------------+
                                                   one serial port, 12 servos
```

### 0.4 Who may import whom

| Layer | Modules | May use |
|---|---|---|
| 0 | `errors`, `kinematics`, `world` | nothing of ours |
| 1 | `config` | layer 0 |
| 2 | `bus`, `motion`, `record`, `guard`, `grip`, `eyes`, `plan` | layers 0 and 1; `plan` also `grip` and `motion.Gate`, `eyes` also `motion.State`: both are plain data |
| 3 | `driver`, `hand` | everything below |
| 4 | `duo` | everything below |
| 5 | `build`, `shows`, `calibrate`, `cli` | everything |
| beside | `sim` | stands in for the bus, the camera and the eyes; nothing outside `duo.open(sim=...)`, `cli` and the tests imports it |

`plan` never imports `eyes`, `hand` or `driver`: thinking needs no hardware, and a plan can be tested with nothing plugged in.

### 0.5 The two tests, and what they mean for the design

**No command needs a pixel, an angle or a coordinate typed in.** The old program read 198 different settings, and most of its two-handed jobs took places as arguments. Each of those is a question somebody answered by looking at a picture. They go away in three steps: the eyes find things without a hint (1.9), places are worked out (1.12 to 1.14, section 9), and what really belongs to the desk is measured by a command (1.17).

**Every job is faster than before, by the clock.** The arm is not the slow part:

| Where the time went | Old | What removes it |
|---|---|---|
| finding an order by hand and by trial | 14.7 of 15.7 min for one collapsed pile | `arrange` |
| thinking before a pass (speed study) | 10.6 s, of which 7.4 s are 2329 exact distances between the arms, one after the other | compiled checks that measure only what is near; a process that stays loaded |
| starting a new Python for every step | about 1 s each, several times a step | `duo serve` |
| between two logs: fold up, wait for a still picture, look, plan | 5.3 of every 10.0 s (47 pairs of logs) | the eyes leave out the arm's own shape and look while it flies home; the next move is thought out meanwhile |
| standing still in the middle of a pass | left 3.0 of 11.2 s, right 2.0 of 8.7 s | gates instead of "wait until the other one is completely done" |
| looking (speed study) | 7.1 of the 15.6 s one log took; 5.7 of them went into opening the camera map's file again for every single point | the map is read once |
| slow places on the way | the hand all but stops 85 mm over a block | straightened and rounded ways: on 108 routes 24 % off a reach, 17 % off a carry, 20 % off a way home |

---

## 1. Modules

| Module | Owns |
|---|---|
| `errors` | the exceptions |
| `config` | every number of one desk, from two files |
| `kinematics`, `shape` | joints to claw and back, the arm's place on the desk; the exact shapes of its parts |
| `bus` | twelve servos on one wire, raw counts |
| `motion`, `pilot`, `pacing` | the loop that flies both arms; one arm in it; the clock on a path |
| `driver` | the process that owns the port |
| `guard` | port lock, stop, hands over the desk, checks before a start |
| `record` | one folder a job: ticks, pictures, what happened |
| `sim/` | the arms, the desk and the camera without hardware |
| `world` | what is on the desk, as plain data |
| `eyes/` | pictures to things |
| `grip` | how a block sits in the fingers |
| `plan/room`, `routes`, `ends`, `together`, `handover`, `shot` | air, ways, both ends of a carry, two at once, hand to hand, push and catch |
| `plan/moves`, `claws`, `order` | what can be done to a block, with which claw, and in which order |
| `hand` | pick, place, hook, shove, home |
| `duo`, `turns` | both hands: pass, push and catch; two jobs at once |
| `calibrate/` | measuring the arms and the camera |
| `trust` | which blocks may be touched at all: what belongs to something high, or is told differently from look to look, is left alone |
| `build` | the closed loop: one move, a look, think again |
| `sketch` | the desk from above with the moves drawn in |
| `shows/` | drawings and acts |
| `jobs` | what each command does once there is a `Duo`: the same for the server and for `--sim` |
| `server`, `cli` | the process that keeps the arms and takes one job after the other; the commands |

Every block below lists signatures with the first sentence of their docstrings. Arrays are numpy, float; shapes are in brackets. `plan.moves` and `plan.order` are in section 9.

A caller can catch any of these by name, and each carries a sentence a person can read: `ConfigError`, `PortTaken` (`.pid`), `ServoError`, `DriverGone`, `Stopped`, `NotSafe` (nothing has moved) and `NotClear`, which is one (a hand over the desk, or nobody could see one), `OutOfReach` (`.short`, mm), `NoWay` (`.blockers`, names), `Bumped` (`.arm`, `.joint`), `Missed`, `Dropped`, `NotSeen`; all of them are `DuoError`.

### 1.1 `config`: every number that belongs to one desk

Two files side by side. `duo.toml` is written by a person: the board, the camera's address, what the blocks measure, what stands on the desk. `duo.measured.toml` is written by `duo calibrate` only. Where both have a number the measured one counts, and `duo config` prints for every number which file it came from and how old it is. `docs/duo.example.toml` shows the whole shape.

A default may live in the code when it is a property of the SO-101 or of the method (the length of the forearm, how long the jaws take to close). If it would be different on somebody else's desk, it belongs here.

```python
class JawTable                                  # What the jaw servo reads against the width between the pads.
    counts: tuple[float, ...]
    mm: tuple[float, ...]
    empty: float
        # what the table gives (mm) after the jaws have closed hard on nothing; anything held reads more than this
    full_squeeze: float                         # how many counts past the width the goal is set for a squeeze of 1.0
    low: float
    high: float                                 # raw counts the jaws are never sent past
    measured: float                             # the widest thing the arm's own jaws were measured with, mm
    def to_mm(counts: float) -> float           # Width between the pads for a servo reading.
    def to_counts(mm: float, squeeze: float = 0.0) -> float
        # Servo goal for a width; with `squeeze` (0..1) set past it by that share of a full squeeze.
class Gains                                     # Servo stiffness (P) and damping (D), one number per joint, jaws not included.
    p_move: tuple[int, ...]
    d_move: tuple[int, ...]
    p_rest: tuple[int, ...]
    d_rest: tuple[int, ...]
class Feel
    # How far a joint may trail its plan before that counts as touching something: `room` + `per_speed` * |speed|.
    room: Array                                 # (5,) rad
    per_speed: Array                            # (5,) seconds
class ArmConfig                                 # One arm: its servos, where it stands, and what has been measured about it.
    name: str
    ids: tuple[int, int, int, int, int, int]    # servo numbers: pan, lift, elbow, wrist, roll, jaws
    base: Base
    zero: Array                                 # (5,) raw counts at which the model's joint angles are 0
    low: Array
    high: Array                                 # (5,) rad: the joints' ranges, the safety margin already taken off
    home: Array                                 # (5,) rad: folded up. kinematics.HOME, brought inside this arm's own range when it is loaded
    jaws: JawTable
    gains: Gains
    speed: Array                                # (5,) rad/s: the fastest each joint has really been seen to follow
    push: Array                                 # (5,) rad/s^2
    lag: Array                                  # (5, 8) weights of the lag model (motion.Lag)
    feel: Feel
    landing: Array
        # (4,) mm, in the claw's frame (toward the finger, along the jaws, outward, sideways): where a thing ends up against where it was put down.
class CameraConfig                              # The camera over the desk.
    source: str | int                           # a web address that answers with one picture, a stream address, or the number of a webcam
    search: tuple[int, int, int, int]           # the part of the picture the desk is in: u0, v0, u1, v1
    map: Mapping[str, float]                    # the numbers of eyes.camera.CameraMap
    dark: float                                 # mean brightness (0..255) below which nothing may move
    lamps: tuple[tuple[float, float], ...] = ()
        # for each lamp, where a shadow falls: mm to the right and toward the arms, for every mm of height
class DeskConfig                                # The desk and what never moves on it.
    outline: tuple[tuple[float, float], ...]    # corners (x, z), mm
    reach: tuple[float, float]
        # nearest and farthest a thing may be set down from an arm's pan axle and still be fetched again, mm
    fixed: tuple[Solid, ...] = ()
    places: Mapping[str, Place]                 # named spots, such as where `duo tidy` puts each thing
    wheel: Mapping[str, Any]                    # the turning block holder, when there is one: see shows.wheel
class Config                                    # One desk, complete.
    board: Mapping[str, Any]                    # `serial` (the driver board's USB serial number) or `port`, and `baud`
    arms: Mapping[str, ArmConfig]               # "left" and "right", as seen from behind the arms, looking out over the desk
    camera: CameraConfig
    desk: DeskConfig
    kinds: Mapping[str, Kind]
    runs: Path                                  # folder for logs, pictures and the state file; safe to delete
    origin: Mapping[str, str]                   # dotted name of a number -> which file it came from, and when it was measured
    def arm(name: str) -> ArmConfig             # The arm called "left" or "right"; ConfigError for anything else.
    def knows(name: str) -> bool                # Has somebody measured this number, or typed it in?
def load(path: str | Path | None = None) -> Config  # Read duo.toml and, beside it, duo.measured.toml.
def find() -> Path | None                       # The duo.toml that counts here when nobody names one.
def example() -> Path                           # The duo.toml that `duo new` begins with.
def zero_from_stops(stops: Array) -> Array      # (5,) raw counts where the zeros are if each joint's range lies between its stops as the URDF has it.
def save_measured(config: Config, section: str, values: Mapping[str, Any], *, left_over: float, note: str) -> Path
    # Write one calibration's result into duo.measured.toml (`section` such as "arms.left"), dated, with what the fit left over and one line on how it was ...
def as_toml(section: str, values: Mapping[str, Any]) -> str  # One section of a toml file.
```

An arm's `zero` counts as measured only when `calibrate hand` has found it. What is known before that, from the stops and from how somebody held the folded arm, stands under `zero_about` and is good enough for the calibrations and for nothing else. While somebody else has `duo.measured.toml` open, Windows lets nobody replace it: that is waited out for 3 s, and then the numbers are said instead.

### 1.2 `kinematics`: joints and claw

```python
JOINTS = ('pan', 'lift', 'elbow', 'wrist', 'roll')
HOME = np.array([-0.031, -1.517, 1.522, -1.551, 3.201])
class Base                                      # Where an arm stands on the desk.
    x: float = 0.0
    z: float = 0.0                              # its frame's origin, mm, desk frame
    y: float = 0.0                              # how far its base plate is over the desk top, mm
    turn: float = 0.0                           # rad, like a yaw
    tip_x: float = 0.0
    tip_z: float = 0.0                          # how crooked it stands: turned about x and about z, rad.
    def to_arm(P: Array) -> Array               # Points (..., 3) from the desk's frame into the arm's.
    def to_desk(P: Array) -> Array              # Points (..., 3) from the arm's frame into the desk's.
class Claw                                      # Where the claw is, for n poses.
    P: Array                                    # (n, 3) tool points, mm
    R: Array                                    # (n, 3, 3) the claw's axes as columns
    lean: Array                                 # (n,) rad
    yaw: Array                                  # (n,) rad
def fk(q: Array) -> Claw                        # Joints (n, 5) or (5,) -> where the claw is.
def ik(P: Array, lean: Array | float, *, roll: Array | float | None = None, yaw: Array | float | None = None) -> tuple[Array, Array]
    # Tool points (n, 3) and lean, with EITHER the roll joint or the closing axis' heading given -> joints (n, 5) and how many mm each point is out of ...
def roll_for(P: Array, lean: Array | float, yaw: Array | float) -> Array
    # The roll joint (n,) that turns the closing axis to this heading.
def heading(x: Array | float, z: Array | float) -> Array
    # Direction from the pan axle to (x, z): 0 = straight out, positive to the right, rad.
def reach(x: Array | float, z: Array | float) -> Array  # Distance from the pan axle to (x, z), mm.
def links(q: Array) -> Array
    # (n, 5) joints -> (n, 6, 3): shoulder, elbow, wrist, roll, tool point and thumb hinge, mm.
def inside(q: Array, low: Array, high: Array, spare: float = 0.006) -> Array
    # (n,) yes or no: every joint inside its range, with `spare` rad to go.
```

**A closed form, and no solver.** The arm is a two-link triangle on a turntable, so the answer can be written down. Measured on the same poses, against damped least squares over all five joints:

| | old solver with its guess | closed form |
|---|---|---|
| 1 pose | 4.9 ms | 0.02 ms |
| a path of 170 poses | 11.7 ms | 0.045 ms compiled, 0.12 ms in plain numpy |
| left over | up to 0.25 mm and 0.37 degrees on the path below | exact; 0.009 mm against the URDF |

It gives the elbow-up answer only.

**Blend the roll joint, never the heading.** A route could say how the claw is turned by the compass heading of its closing line. But where the claw is level, that heading says nothing: seen from above the closing line has the same heading however the wrist is turned. So the solver spins the wrist to please a number that no longer means anything. Reproduced: on a pass whose lean goes from 103 to 30 degrees the wrist travels 4802 counts where 1238 are needed, 1827 of them in one row, at a lean of 90.8 degrees. With the roll joint blended instead, the same path has no step above 35 counts and takes 2.55 s instead of 4.43.

### 1.3 `bus`: twelve servos on one wire

```python
COUNTS_PER_RAD = 4096 / (2 * np.pi)
class Health                                    # What one servo says about itself.
    id: int
    load: float                                 # share of its strongest push, -1..1
    volts: float
    celsius: float
    fault: str                                  # "" when all is well
class ServoBus(Protocol)                        # What motion.py needs from a bus, real or simulated.
    ids: tuple[int, ...]
    faults: Mapping[int, str]                   # what each servo complained of in its last answer
    def read() -> Array                         # (12,) where every servo is now, one message for all.
    def write(goal: Array)                      # (12,) where every servo should be, one message for all.
    def goals() -> Array                        # (12,) what the servos were last told.
    def torque(on: bool, ids: Sequence[int] | None = None)  # Motors on or off.
    def powered() -> Array                      # (12,) yes or no: is the motor on?
    def gains(ids: Sequence[int], p: Sequence[int], d: Sequence[int])  # Stiffness and damping, in force at once.
    def health(id: int) -> Health               # One servo's load, voltage and temperature.
    def clock() -> float                        # Seconds.
    def nap(seconds: float)                     # Wait.
    def close()                                 # Let go of the port.
class Bus                                       # The real one.
    def __init__(ids: Sequence[int], *, serial: str | None = None, port: str | None = None, baud: int = 1000000)
        # Opens the port by the board's USB serial number (port names move about) or by name.
    def setup(settings: Mapping[int, Mapping[str, int]]) -> dict[int, dict[str, tuple[int, int]]]
        # Bring the settings kept in each servo's own memory to what they should be.
def find_boards() -> list[tuple[str, str]]      # (port, USB serial number) of every servo board that is plugged in.
def settings_for(ids: Sequence[int]) -> dict[int, dict[str, int]]
    # What each servo of one arm has to be set to: no answer delay, no speed ramp of its own, and for the jaws a limit on torque and current, so that a ...
```

One object with twelve ids needs no lock round the wire, and half the messages that one for each arm would. Positions only, as an array, in the order of the ids. `setup` runs for all twelve servos at every start and writes only what differs.

### 1.4 `motion`: the clock and the loop

```python
DT = 0.01
class Until                                     # A reason to end a ride early.
    kind: Literal['touch', 'held', 'lost']
    value: float
class Gate
    # Don't go past `row` of this ride before the other arm's ride called `other` has gone past its `other_row`.
    row: int
    other: str
    other_row: int = -1                         # -1 = until that ride is over
    held: bool = False                          # and only if it ended by its own `until`.
class Ride                                      # One motion of one arm, its clock already in it.
    q: Array                                    # (n, 5) rad, one row every DT
    jaws: Array | float | None = None           # mm between the pads, for every row or for the whole ride.
    squeeze: float = 0.0                        # 0..1: how hard the jaws pull past that width
    feel: float | None = 1.0                    # how much room the reflex gives: 1 = what was measured, 2 = twice that.
    tol: Array | None = None                    # (5,) rad.
    settle: float = 0.3
    until: Until | None = None
    gates: tuple[Gate, ...] = ()
    group: str = ''                             # rides of one group stop together when one of them bumps
    name: str = ''
    faster: float = 1.0                         # how many times its known speed a joint may be asked for; only calibrate.lag needs it
class Outcome                                   # How a ride went.
    why: Literal['done', 'bump', 'until', 'stuck', 'stopped']
    row: int
    rows: int
    joint: str                                  # which joint bumped or got stuck, "" otherwise
    q: Array                                    # (5,) rad, where the arm is now
    jaws: float                                 # mm between the pads now
    worst: Array                                # (5,) rad, the furthest each joint was from its plan
    seconds: float
    waited: float                               # seconds by which the ride took longer because a joint was held up
    late: int                                   # ticks that came more than 3 ms late
class State                                     # Both arms at one moment, by arm name.
    t: float
    q: Mapping[str, Array]
    jaws: Mapping[str, float]
    jaws_goal: Mapping[str, float]
    flying: Mapping[str, str]                   # name of the ride each arm is on, "" = standing still
    awake: Mapping[str, bool]
    health: Mapping[int, Health]                # what each servo last said about itself
    rest: Mapping[str, Array]                   # where each arm will stand when it has flown all it was given: its next ride begins there, not at q
class Body(Protocol)
    # Both arms, as everything above this file sees them: LocalBody in the simulator, driver.Driver for real.
    record: Record | None                       # where the ticks go: set it when a job begins, None when it is over
    def ride(arm: str, ride: Ride) -> Ticket    # Start it and come back at once.
    def jaws(arm: str, mm: float, *, squeeze: float = 0.0, until: Until | None = None, seconds: float = 0.7, name: str = '', gates: tuple[Gate, ...] = (), group: str = '') -> Ticket
        # Move only the jaws.
    def wait(*tickets: Ticket) -> list[Outcome]  # Until all of these are over.
    def state() -> State                        # The newest reading, at most one tick old.
    def wake(arm: str)                          # Motors on, holding right here.
    def limp(arm: str)                          # Motors off.
    def hold()                                  # Both arms stop where they are, now.
    def close()                                 # Brake, hold, let go of the port.
def pace(Q: Array, speed: Array, push: Array, *, hand: Array | None = None, hand_speed: Array | None = None, soft: float = 0.14) -> Array
    # Path (m, 5) rad -> (n, 5), one row every DT, as fast as it goes: every joint inside `speed` (rad/s) and `push` (rad/s^2) at every tick, at rest at ...
class Lag                                       # By how much a joint trails its goal, from how it moves and what it carries.
    def __init__(weights: Array)
        # (5, 8), one row a joint: constant, speed, tanh(speed), sin and cos of the three links' slopes, push, speed*|speed|.
    def lead(q: Array, v: Array, a: Array) -> Array
        # (5,) rad to add to a goal so that the joints are where they should be one tick from now.
    @staticmethod def features(q: Array, v: Array, a: Array) -> Array  # (n, 5, 8), what the weights multiply.
class Loop                                      # 100 times a second, both arms.
    def __init__(bus: ServoBus, config: Config, *, stop: StopFlag | None = None, record: Record | None = None)
    def submit(arm: str, ride: Ride) -> Ticket  # Queue a ride.
    def submit_jaws(arm: str, mm: float, squeeze: float, until: Until | None, seconds: float, name: str = '', gates: tuple[Gate, ...] = (), group: str = '') -> Ticket
        # Queue a move of the jaws alone.
    def outcome(ticket: Ticket) -> Outcome | None  # How it went, or None while it still flies or waits its turn.
    def state() -> State
    def wake(arm: str)
    def limp(arm: str)
    def hold(why: str = '')                     # Both arms: goal = where each joint is, plus what it hangs by.
    def tick()                                  # One round: read, decide, write, nap.
class LocalBody                                 # A Body whose loop runs right here, one tick at a time, while somebody waits.
    def __init__(loop: Loop)
def shaking(log: Array, arm: ArmConfig) -> float
    # How far the hand swung to and fro while it should have stood or flown evenly, mm.
```

**`pace` keeps inside the limits at every tick.** A simpler way of laying the clock on a path planned more push than allowed in 3.8 % of the moving ticks of the lift joint and 4.5 % of the elbow's, on 162 real runs.

**What one tick does, in this order:** read twelve positions; for each arm work out where it should be one tick from now, add the predicted lag and the slow correction, slow its time down if a joint is more than 4 degrees behind (stop it at 11), check the reflex, the stop conditions and the gates; write twelve goals; every sixth tick read one servo's load, voltage and temperature; publish the state; nap. Reading and deciding come before writing, so a touch is answered in the tick it is felt.

**What to know about it:**

- Both arms in one loop. Lag weights, reflex room, ranges and jaw table are each arm's own.
- Conditions to end a ride early are plain data (`Until`), because the loop is in another process.
- `Gate` lets two rides overlap safely, and it lets a giver's "open" wait until the taker's jaws really hold something.
- The reflex is on by default. A ride may leave it out only while it pushes something on purpose.
- `wake` keeps a squeeze: a block in the jaws is still held after a restart.
- The next ride may be given while one is flying; the joint between two rides is then flown without a stop if the first one ends where the second begins.

### 1.5 `driver`: the process that owns the port

```python
class Driver                                    # A motion.Body whose loop runs in a process of its own.
    def __init__(config: Config, *, open_bus: Callable[[Config], ServoBus] = open_servos)
        # Take the port lock, start the process, bring all twelve servos' settings to what they should be, wait for the first reading (about a second).
def main(pipe: Connection, config: Config, *, memory: Any = None, open_bus: Callable[[Config], ServoBus] = open_servos)
    # What the process runs: open the bus, build the loop, tick until the pipe closes.
```

The reason and the measurement are in 4.1.

### 1.6 `guard`: what keeps people, blocks and motors whole

```python
class PortLock                                  # One program at a time.
    def __init__(runs: Path)
    def take()                                  # Raises PortTaken while another living process has it.
    def release()
    def owner() -> int | None                   # Process number of whoever has the arms, or None.
class StopFlag                                  # A file whose being there means: stop.
    def __init__(runs: Path)
    def up(why: str)                            # Stop.
    def is_up() -> bool
    def why() -> str                            # What whoever put it there has to say.
    def which() -> int                          # Which stop is in force: a number that every stop has for itself. 0 = none.
    def down(only: int | None = None) -> bool   # May move again. Only `duo home` does this, when a person has typed it after the stop. only = lift the stop with this number (see `which`) and no other ...
class Left                                      # How the arms were left.
    folded: bool
    holding: dict[str, float]                   # arm -> width of what is in its jaws, mm
    age: float                                  # seconds since this was written
    words: str                                  # the same as one sentence
def running() -> list[Path]                     # The runs folder of every program on this computer that has arms in its hands right now.
def stop(config: Config | None = None, *, why: str = 'duo stop', patience: float = 0.3) -> Left
    # What `duo stop` does, from any process: raise the flag; if the loop hasn't said "holding" within `patience` seconds, end the process that has the ...
def left(config: Config) -> Left                # Read state.json: how the arms stand, without touching them.
def hands_clear(camera: Camera, *, arms: State | None = None, config: Config | None = None, still: float = 0.6, limit: float = 60.0) -> bool
    # Wait until nothing has moved over the desk for `still` seconds.
def bright_enough(frame: Array, config: Config) -> bool  # Could a hand be seen in this picture?
def against_starting(camera: Camera, state: State, config: Config, *, limit: float = 60.0) -> str
    # Has somebody a hand over the desk? "" = no, and it was light enough to see one; else a sentence why nothing may start.
class Lookout                                   # A motion.Body with somebody who looks before it starts. Duo and its hands have no other one.
    def __init__(body: Body, config: Config, camera: Callable[[], Camera | None])
    blind: bool                                 # a person has looked himself
    tell: Callable[[str], None]                 # where to say what is being waited for
    starts: int                                 # rides and moves of the jaws given so far
    def clear() -> bool                         # Come back when the arms may start. False = somebody had a hand there meanwhile. Raises NotClear.
    def looked()                                # Somebody has just asked `against_starting`.
    def look_first()                            # Before the next start look in any case, however short the pause was.
def still_out(config: Config, state: State) -> str  # Has somebody left an arm out, or something in its jaws, with the motors on?
def stands_anywhere(config: Config) -> str      # Has an arm here whose stops nobody has measured? Then it isn't flown, not even home.
def preflight(config: Config, state: State, camera: Camera, *, measured: bool = True) -> list[str]
    # Everything that speaks against moving, as sentences; [] = go. measured False = numbers that nobody has measured yet don't.
```

### 1.7 `record`: what happened

```python
class Record                                    # Collects one job in memory; writes when it ends, and also when it ends badly.
    def __init__(runs: Path, job: str)
    def tick(row: Array)                        # Called by the loop.
    def note(what: str, **facts: Any)           # One line for job.json.
    def picture(name: str, frame: Array)
    def close(how: str) -> Path                 # Write it all down.
def save_picture(path: str | Path, picture: Array)  # As jpg or png by its name, into a folder with any name. Every picture is written by this.
def read(folder: str | Path) -> tuple[Mapping[str, Any], Array]  # (job.json, the ticks) of one job.
```

`calibrate.lag` reads these records, so the row layout is fixed in the docstring.

### 1.8 `world`: what is on the desk

```python
class Kind                                      # What a block is like.
    name: str
    size: tuple[float, float, float]            # long, wide, thick, mm.
    round: bool = False
    tag: int | None = None                      # number of the printed marker on its top, if it has one
    tag_turn: float = 0.0                       # how far that marker is turned on the block, rad
    count: int | None = None                    # how many of them there are; None = nobody has counted (logs)
    grams: float = 20.0
    squeeze: float = 1.0                        # how hard to hold it, 0..1: a thin slick one shoots out of the jaws at 1
    parts: int = 1                              # more than 1: so many blocks side by side, taken as one (grip.Several)
class Thing                                     # One thing on the desk, as the eyes have it.
    kind: str
    name: str                                   # its own name for as long as it is watched: "cube 1", "log 7"
    x: float
    z: float                                    # its middle, mm, desk frame
    yaw: float
    foot: float = 0.0
    up: str = 'flat'
    sure: float = 1.0                           # 0..1.
    tilt: float = 0.0                           # how far it leans over, rad; 0 = it stands or lies level
    tilt_to: float = 0.0                        # which way its top leans, a yaw
    foot_sure: float = 1.0                      # 0..1: how sure `foot` is. Below `world.GUESS` the eyes have guessed it
    foot_guess: tuple[float, float] | None = None  # mm: where it lies most likely, and where at the least; `foot` is told on the high side
    height_in_words: str                        # what to add when its height is said, if it may well lie lower; "" = nothing
class Place                                     # Where a thing should be.
    x: float
    z: float
    yaw: float
    foot: float = 0.0
    up: str = 'flat'
    kind: str = 'log'
    name: str = ''
    on: tuple[str, ...] = ()                    # names of the places whose things this one stands on; () = the desk
class Solid                                     # A box or an upright cylinder to keep clear of.
    name: str
    x: float
    z: float
    yaw: float
    long: float
    wide: float
    foot: float
    high: float
    round: bool = False
    holds: bool = False                         # a holder, in which a hand may reach down to what stands there
class Change                                    # One difference between two desks.
    name: str
    what: str                                   # "moved", "turned", "gone", "new", "fell over"
    mm: float = 0.0
    deg: float = 0.0
class Desk                                      # Everything on the desk at one moment.
    things: tuple[Thing, ...] = ()
    fixed: tuple[Solid, ...] = ()
    t: float = 0.0                              # when it was seen, seconds
    def find(name: str) -> Thing                # Raises NotSeen.
    def without(*names: str) -> Desk
    def moved(name: str, place: Place) -> Desk  # The same desk with this thing there.
    def on_top_of(name: str) -> tuple[Thing, ...]  # What stands on it.
    def leaning_on(name: str) -> tuple[Thing, ...]
        # What would fall if it went away sideways: things tilted toward it, close enough to touch.
    def solids(kinds: Sequence[Kind], *, skip: Sequence[str] = ()) -> list[Solid]
        # Everything as shapes to keep clear of, the fixed ones included.
    def changes(later: Desk, *, mm: float = 4.0, deg: float = 5.0) -> list[Change]
        # What is different in `later`, beyond what the eyes can be wrong by.
    def save(path: str | Path)
    @staticmethod def load(path: str | Path) -> Desk
def height(kind: Kind, up: str) -> float        # How high it stands when it lies this way, mm.
def outline(kind: Kind, up: str) -> tuple[float, float]  # (along its yaw, across it), mm, seen from above.
def corners(kind: Kind, thing: Thing | Place, pad: float = 0.0) -> Array
    # (4, 2) its outline's corners on the desk (x, z), `pad` mm wider all round.
def near(thing: Thing, place: Place, *, mm: float = 5.0, deg: float = 6.0) -> bool
    # Is it where it should be, the right way up?
```

One kind of record for everything: a log, a marked block, a thing to go round. Angles are degrees in the files and radians in memory.

### 1.9 `eyes`: pictures to things

**`eyes.camera`**

```python
class Frame                                     # One picture.
    image: Array                                # (h, w, 3) uint8, blue green red
    t: float                                    # when it was taken, same clock as the loop's, seconds
class Camera                                    # A webcam by number, a stream, or an address that answers with one picture at a time.
    def __init__(config: CameraConfig)
    def frame(*, after: float | None = None) -> Frame
        # The newest picture; with `after` one that was taken later than that.
    def frames(n: int, *, gap: float = 0.05, after: float | None = None) -> list[Frame]  # n different ones.
    def close()
class CameraMap                                 # Pixel <-> desk.
    def __init__(numbers: Mapping[str, float])
    def to_desk(uv: Array, y: Array | float = 0.0) -> Array
        # Pixels (n, 2) on something `y` mm over the desk -> (n, 2) x, z in mm.
    def to_pixel(xz: Array, y: Array | float = 0.0) -> Array  # (n, 2) mm at height y -> pixels (n, 2).
    def scale(y: float = 0.0) -> float          # Pixels a millimetre at this height.
    def straight_down(xz: Array) -> Array
        # (n, 3) unit vectors from the lens to these desk points: which way the sides of a block show.
def arms_in_picture(q: Mapping[str, Array], config: Config, *, pad: float = 12.0) -> Array
    # (h, w) yes or no: where the arms hide the desk, `pad` mm wider than they are.
def moved_since(a: Frame, b: Frame, config: Config) -> tuple[float, str]
    # Has somebody pushed the camera or the desk between these two? By how many mm, and in words. Every look with both
    # arms at home asks it about the first one of all, at most every 10 s. From 4 mm on, and when the last picture that was like the
    # first says so as well, it raises NotSafe; else it is one of the look's `doubts`.
```

**`eyes.tags`**

```python
def markers(image: Array, search: tuple[int, int, int, int]) -> list[tuple[int, Array]]
    # Every marker in that part of the picture: (number, its four corners (4, 2) in pixels).
def find(image: Array, where: CameraMap, kinds: Sequence[Kind], search: tuple[int, int, int, int], known: Sequence[Thing] = ()) -> list[Thing]
    # The blocks these markers belong to.
```

**`eyes.blanks`**

```python
def find(image: Array, where: CameraMap, kinds: Sequence[Kind], search: tuple[int, int, int, int], *, known: Sequence[Thing] = (), hidden: Array | None = None) -> list[Thing]
    # Everything white that is one of these blocks, lying any way a block can lie.
def fit(image: Array, where: CameraMap, guess: Thing, kind: Kind) -> tuple[Thing, float]
    # Move, turn and weigh one guess until the block's drawn sides lie on the picture's edges.
```

**`eyes.wood`**

```python
def find(images: Sequence[Array], where: CameraMap, kind: Kind, search: tuple[int, int, int, int], *, known: Sequence[Thing] = (), hidden: Array | None = None) -> list[Thing]
    # Every log, WITHOUT being told where to look: flat, on edge, and stacked. Not yet: on end.
def refine(images: Sequence[Array], where: CameraMap, guess: Thing, kind: Kind, *, reach: float = 7.0) -> tuple[Thing, int]
    # One log whose place is known to within `reach` mm -> where it really is, and how many of its four edges were seen.
def tilt(images: Sequence[Array], where: CameraMap, log: Thing, kind: Kind) -> tuple[float, float]  # Does it lean?
```

**`eyes.look`**

```python
class Look                                      # One look: what was seen and in which pictures.
    desk: Desk
    frames: tuple[Frame, ...]
    hidden: tuple[str, ...]                     # things an arm was in front of: taken over from before, not seen
    seconds: float
    doubts: tuple[str, ...]                     # what this look is less good for than others, in words
class Eyes                                      # Turns pictures into a Desk.
    def __init__(camera: Camera, config: Config)
    def look(before: Desk | None = None, *, arms: State | None = None, frames: int = 3, after: float | None = None) -> Look
        # What is on the desk now. What has no name is in `desk.fixed` as "something 1".
    def check(thing: Thing, *, frames: int = 2) -> Thing | None  # Just this one, near where it is believed to be.
    def still(things: Sequence[str], before: Look, after: Look) -> dict[str, float]
        # How much the picture of each of these has changed between two looks, in shades: 1 to 3 is standing still.
def draw(look: Look, config: Config, path: str | None = None) -> Array
    # The picture with everything drawn in that was found, each with its name: what `duo look` shows.
```

What was learned on the way:

**What the eyes can't name is told all the same** (`eyes._other`): a telephone, a cup, a hand that lies still. What can't be bare desk by its colour, and that no block, arm, holder or marker explains, comes back as boxes in `desk.fixed`, all parts of one thing under one name ("something 1"), and every planner goes round them. Nobody has measured how high such a thing is: it is taken for 160 mm. A bare log that touches it, or that is far darker than the desk, may be one of its fingers and gets `sure` below 0.5. So does everything within 80 mm of something that has the colour of skin, however high it is said to lie: the palest fingers are missing from the boxes and look like logs. In 52 drawn hands none was free to be taken any more, with `--stacks` or without, and on 80 real pictures without a hand not one log was lost by it. It doesn't see a log that stands on its end (75 mm high: it is knocked over by what comes by), what is thin (a cable, a pair of glasses), nor bare wood that is no log; and under one dim lamp light skin can't be told from a shadow, which the look says among its `doubts`. What is not seen at all stands under every picture and in the list of every `duo look` (`eyes.NOT_SEEN`). It was set on real pictures with drawn hands in them: no real hand has been tried.

**What a person has fenced off** stands in one place only, `[[desk.fixed]]` in `duo.toml`. Every Room, every plan and every calibration has it from there. A log in there is seen and never taken, also not by a hand that was told to directly: only the turning holder is a thing one may reach into (`Solid.holds`). A fence goes stale when somebody moves the thing, so every look compares: bare desk over 95 % of a fence, and no block in it, is one of the look's `doubts`. On two real pictures the two fences that had something in them gave no alarm, and two that were put over bare desk did. It can't tell when a thing of light wood that is no log stands there.

- A camera map of scale, turn and shift can't describe a camera that hangs slightly crooked (doubt 2). So it is eight numbers for the desk, plus the lens's height and the point below it.
- Markers are looked for in the gray, the sharpened and the blue picture. The smallest one was read in 7 pictures of 14 before, in 14 of 14 after.
- White blanks are named by several pictures that vote. Single pictures were wrong in 4 of 9, the vote was right in all three messes.
- Most of the time of one look used to go into asking one point after the other. `wood.refine` asks for all at once: the same answer to 0.01 mm, 20 to 30 times faster.

**How high a tower is, is told on the high side.** From straight above nothing shows it plainly: a log 105 mm up looks 10 % longer than one on the desk, a pixel for every layer, and one log's length is good to 10 mm where it is sharp and to 38 far out; its shadow has no edge any more from 170 mm of length on. So for every height there is a likelihood, and `foot` is the one that it is under 19 times of 20: who believes a tower is lower than it is runs into it. On the labelled pictures that makes what is said to be 40 mm up or more 14 to 19 mm too high, a layer or two (71 logs), and never too low. That is no mistake in the sums, and the length of the log is in them already; but it wasn't said. Now every look says with it where the log lies most likely (`foot_guess`: 1 mm too low to 2 too high on average, right within half a layer for 83 % of the pictures its numbers were set on and for 48 % of the others, against 21 and 36) and how low it may be. Two real piles whose layers were counted: 75 mm was told as 100, most likely 70; 90 mm as 100, most likely 75, 50 at the least. Nobody should send a hand to either of those by the picture alone.

`wood.find` is the hardest single piece. It gets no hint where a log is: having to give one is where the typing came from. 80 labelled pictures with 1105 logs are in `tests/data/wood`, half of them marked `held`: don't tune on those. There is no neural network in it, but it isn't free of training either: the weights with which it scores a log were fitted to labelled pictures of this one desk, its light and its wood. On another desk they may have to be fitted again (`tests/eyes/wood_weights.py`).

### 1.10 `grip`: how a block sits in the fingers

```python
class Hold                                      # Which of the many ways to hold a block.
    along: float = 0.0                          # mm from its middle along its length.
    side: int = 1                               # +1: the fixed finger stands a quarter turn from the block's yaw; -1: on the other side
    lean: float = 0.0                           # of the claw, rad
    low: float | None = None
        # mm between the fingertips and the block's underside; None = the rule for its height (`low_for`)
    ends: bool = False                          # by its two short ends: then it can lie flat against another one, no finger between
class Grip                                      # Where the claw stands when it has the block, in the arm's frame.
    P: Array                                    # (3,) tool point, mm
    R: Array                                    # (3, 3) the claw's axes as columns
    lean: float
    yaw: float
    width: float                                # mm between the pads when they are closed on it
    hold: Hold
def grip(thing: Thing | Place, kind: Kind, hold: Hold, base: Base) -> Grip
    # Where the claw has to be to hold this block this way where it is (or where it is to go).
def beside(g: Grip, room: float) -> Grip
    # The same claw `room` mm away on the finger's side: where it comes down, and where it backs off to.
class Held                                      # A block in the claw: how it sits there, and therefore where the claw must go to set it down somewhere.
    def __init__(g: Grip, thing: Thing, kind: Kind, base: Base, several: Several | None = None)
    names: tuple[str, ...]                      # of every block in it
    def laid(where: Place, R: Array) -> tuple[Thing, ...]  # Every block in it, when it is let go of there by a claw with the axes R.
    def claw_for(place: Place) -> list[Grip]
        # Every way to have the claw so that the block is at `place`: as it is, and turned end for end where its shape allows.
    def where(P: Array, R: Array) -> Thing
        # Where the block is while the claw is at P, R: what the eyes should see while it is carried.
    def shape(n: int = 400) -> Array
        # (n, 3) points on the block in the claw's frame, to be carried along in every clearance check.
class Several                                   # Blocks that lie flat next to each other, taken in one grab.
    whole: Thing                                # all of them as one, gaps included: what the claw comes down round
    kind: Kind                                  # what that is like
    closed: Kind                                # and when they are together
    parts: tuple[Thing, ...]                    # each of them, from one side to the other
def side_by_side(things: Sequence[Thing], kind: Kind) -> Several
    # These blocks of one kind as one. Raises NoWay when they don't lie like that, or are too wide together for a hand.
def low_for(high: float, *, round: bool = False, on_desk: bool = True) -> float
    # How far over a block's underside the fingertips go, mm: never closer to the desk than 4, 6.4 where the block is high enough.
def ease(kind: Kind) -> float                   # Squeeze (0..1) for a block of this kind.
def fingers(open_mm: float) -> Array
    # (n, 3) points all over the finger, the thumb at this opening, and the housing behind them, in the claw's frame, mm.
def room_to_open(kind: Kind, up: str, *, snug: bool = False) -> float
    # How much free air (mm) the thumb needs beside a block to let go of it: about 26, or 21 when it only opens by 5 mm.
```

**By its ends.** A flat log can be held by its two short ends, 75 mm apart, and so be laid flat against another one. Jaws that are open that wide have the thumb's tip 18 mm above the finger's, which is over the top of a log 15 mm high: a level claw puts its thumb down on top of it. So the claw leans outward, its finger on the far side, until the thumb is no higher than the finger (`thumb_down`: 11 degrees). The first try on the real desk was level and failed; tipped by 8 degrees it worked. In the simulator it was lost 3 times of 3 with 8 degrees, 3 of 6 with 9 and 10, and none of 12 from 11 on; then 22 logs anywhere on the desk, all held, 3.0 mm off at the most. Where the log lies across the arm no lean tips the jaws, and it can't be held like that. `pick(to=...)` and the planner choose it by themselves when no finger fits beside the log, here or where it goes; it costs 4 seconds extra, so the sides are tried first.

**Several at once.** `hand.pick([log 1, log 2, log 3], to=...)` squeezes flat logs that lie side by side from outside: they close up and lift as one, and `to` is for the middle of them all. The finger stands still and the thumb pushes, so their common middle comes half of all the gaps toward the finger; `Held` knows that, and afterwards the desk has every log where it really is. Here, too, the thumb must not be higher than the finger, or it comes down on the last log instead of beside it: at 75 mm that takes 11 degrees, and a claw can only tip its jaws that way when the logs lie across the arm's reach. Logs that point at the arm can't be taken like that, whatever the lean, and the hand says so. Measured in the simulator, anywhere on the desk: 13 pairs of 13 held, up to 66 mm from outside to outside (the jaws read 48; on the real desk, too); three logs 5 times of 5 up to 81 mm, and lost 6 times of 8 from 82 to 87, so they are refused from 80 mm on. Jaws that shut on 9 mm less than they should don't have all of them, and that counts as missed. `build` doesn't plan such grabs: they are for whoever writes a show.

A grip is data. The shape of a hold is the same for every block of a kind, so it is worked out once per kind, side and lean, and only moved.

### 1.11 `plan.room`: how much air is there

```python
CLEAR = -1
DESK = -2
class Room                                      # One hand against one desk, and against its own arm's foot and shoulder.
    def __init__(solids: Sequence[Solid], base: Base, *, pad: float = 1.0, pad_fixed: float = 4.0)
        # `pad` mm is added round every block, `pad_fixed` round what never moves.
    def below(P: Array, R: Array, open_mm: float) -> Array
        # Claws (k, 3), (k, 3, 3), open by `open_mm`, coming straight down to there from above everything: who is in the way?
    def gaps(q: Array, open_mm: Array | float, held: Held | None = None, *, far: float = 25.0) -> Array
        # Joints (n, 5) -> (n, things + 1) mm of air between the hand, the arm behind it and its load, and each thing in `names`; the last column is the desk.
    def off_itself(q: Array, open_mm: Array | float, held: Held | None = None) -> Array
        # (n,) yes or no: does the hand keep clear of its own foot and shoulder in these poses?
    def clear(q: Array, open_mm: Array | float, held: Held | None = None, *, least: float = 2.0) -> Array
        # (n,) yes or no: at least `least` mm to everything.
    @property def names() -> list[str]          # Names of the solids, in the order of the columns; last its own foot and shoulder.
def from_the_edge(P: Array, outline: Sequence[tuple[float, float]]) -> Array
    # Spots (..., 2) on the desk, x and z -> (...,) mm from each to the nearest edge of the desk; below 0 = over it.
class Arms                                      # Both arms against each other.
    def __init__(config: Config)
    def between(left: Array, right: Array, *, open_left: float = 20.0, open_right: float = 20.0) -> tuple[float, str, int, int]
        # Every pose (n, 5) of one against every pose (m, 5) of the other: the least room, mm, between what and what, and at which two poses.
    def too_near(left: Array, right: Array, *, least: float = 10.0, open_left: float = 20.0, open_right: float = 20.0) -> Array
        # (n, m) yes or no: is this pair of poses nearer than `least` mm?
```

An exact distance between two arms takes 3.2 ms a pair of poses. So balls round the exact shapes come first, and only what is near is measured.

`below` is new and is what makes section 9 possible. A claw that comes straight down needs no path: a point of it that ends up lower than a block's top, inside that block's outline, must have met it. One test of about 1060 points against 16 solids takes 22 microseconds.

An arm is in its own way, too. A block may lie so close in front of it (within about 105 mm of the pan axle) that the open thumb or the housing would be inside the arm's own shoulder when it takes it. So every Room also has the arm's foot and shoulder in it, as three boxes, of which two turn with the pan joint. `plan.claws` asks the same of every hold and every push, so `arrange` never plans one that the hand would refuse for that.

### 1.12 `plan.routes`: ways

```python
class Way                                       # A path that has been looked at.
    q: Array                                    # (m, 5) rad, evenly spread over the way, no clock in it yet
    hand: Array                                 # (m, 3) mm, the tool point on every row, arm's frame
    keep: tuple[int, int]
        # rows at each end that have to stay exactly as they are (the last centimetres round a thing)
    air: float                                  # mm, the least room anywhere in the middle part
    seconds: float                              # how long it will take at the arm's own speed
def route(q0: Array, to: Grip, arm: ArmConfig, room: Room, *, held: Held | None = None, open_mm: float | None = None, rise: float = 20.0, fall: float = 25.0) -> Way
    # From joints q0 to a grip, or with `held` to where its block is set down.
def home(q0: Array, arm: ArmConfig, room: Room, *, open_mm: float = 20.0) -> Way
    # The way back to the folded pose from ANY pose: up and back with the shoulder first, then fold.
def line(P: Array, lean: Array, roll: Array, arm: ArmConfig) -> Array
    # Tool points (n, 3) mm with lean and roll (n,) -> joints (n, 5).
def smooth(q: Array, ok: Callable[[Array], Array], speed: Array, *, keep: tuple[int, int]=(0, 0)) -> Array
    # Take out detours and round off corners wherever `ok` (rows -> yes or no) allows; of a handful of candidates the quickest.
```

**One way home.** Shoulder up and back first, then fold, with the same check as every other route. The short way once swept a block off the desk beside the other arm. It is the only way home in the package.

**Past something tall** (a lamp, a bottle of 20 cm and more in front of an arm) going higher is no help. Out of the fold the hand then turns first and unfolds afterwards; from anywhere else it is drawn in with the shoulder before it turns. Of 130 reaches past a bottle 25 cm high that found no way for 63 before, 21 are left, and for those there is none by way of the fold either.

**What a way may not do:** leave the range of a joint, other than to come in from where one hangs. `route` and `home` skip such a way as they skip one that touches something; the loop would refuse the ride, with the arm already out. `climb`, straight up, is where that used to begin. Within 13 cm of the pan axle the wrist comes to the end of its range a few cm over the desk; there the hand now moves out a little as it rises (11 mm in the median, 44 at the most), and only far out it is drawn in. Where it gets no further at all it ends, rather than leap to another way for the arm to stand there: a claw that hangs behind its own foot is such a case.

### 1.12b `plan.ends`: both ends of a carry

```python
def comes_down(g: Grip, arm: ArmConfig, others: Room) -> tuple[Beside | None, set[str]]
    # Where the claw that is to close like this comes down, with the most air; None = nowhere. And who bars the rest.
def set_downs(q0: Array, held: Held, where: Place, arm: ArmConfig, room: Room) -> Iterator[Down]
    # Every way for this arm to set down what it holds, from joints q0, the levelest first. Raises NoWay or OutOfReach when there is none at all.
def way_out(held: Held, aim: Grip, arm: ArmConfig, room: Room) -> tuple[Way, Array]
    # How the fingers get out from round the block there: with the jaws opening wide, or as little as does it.
def let_go(held: Held, where: Place, arm: ArmConfig, *, snug: bool = False) -> tuple[Way, Array]
    # The last half second of a set-down: (the finger's way back, how far the jaws are open on each row).
```

The hand flies what these find, and the plan's long look (`Moves.refused`) asks the same ones, so the two never disagree. And the quick look at thousands of claws (`plan.claws`) knows two things that only show when a block is let go of: the joints have to get 0.7 mm higher than where the block stands, and back off 3.5 mm from there; and a log on edge that the jaws have closed on at a slant lies flat against their pads since, so the claw that leaves it stands upright, however it leaned when it took it.

**High up a claw has to lean.** Upright, the hand lets go of a flat log as far out as 270 mm on the desk, 220 at 75 mm up and nowhere at 105: the arm is too short, or the wrist at its end. Leaning outward gets it farther, at 105 mm up 240 mm with 11 degrees, 270 with 17 and 300 with 26. When a place is out of reach the message says which joint it is, and how far out the hand gets at that height, leaning as it does and leaning the most (`routes.out_of_reach`). A log that points at the arm can be held by a claw that leans. One that lies across its reach can't, by more than 6 degrees: one of the fingers would pass over it. For that one there is `hand.slide_in`: set down nearer to the arm, where the claw still gets, and pushed the rest of the way with the closed claw, which may lean as it likes. In the simulator, the right hand, three places side by side on towers 210, 230 and 252 mm out: 75 mm up it filled the far one and the middle one on all three, 90 mm up on the first two, within 1.7 mm and 4 degrees, and moved the others by 0.5 mm at the most. Never the one nearest to the arm, because the log would have had to lie half off the tower first; and 105 mm up none at all. The planner doesn't know of it, so `build` still says that no hand gets there; and no second hand holds the tower meanwhile.

An arm whose blocks land 9 mm short is told to go 9 mm farther (`landing`). Its fingers are where the block lands all the same, so what has to keep clear is looked at there, and only the joints are told otherwise.

### 1.13 `plan.together`: two rides at once

```python
def gates(bad: Array, step: int, other: str, *, slip: float = 0.05) -> tuple[Gate, ...] | None
    # bad[i, j] = at row i*step of the first ride and row j*step of the second they are too near.
def who_first(bad: Array, step: int, seconds: tuple[float, float]) -> int
    # Which of the two should go first so that both are done soonest: 0 or 1.
```

Whenever both hands set off together, the one that could run into the other has gates, also where they would miss each other on time: in a pass (`Duo._kept_apart`), in two jobs at once (`turns`), and when one pushes a block out of a row and the other catches it (`plan.shot.gates`). For a tower where `jenga.drawing` puts it there are none.

### 1.14 `plan.handover`: where in the air

```python
class Handover                                  # Everything about one pass, worked out before anything moves.
    giver: str
    taker: str
    take: Hold                                  # how the giver picks the block up
    give: Grip                                  # the giver's claw in the air, its arm's frame
    receive: Grip                               # the taker's claw in the air, its arm's frame
    fetch: Way                                  # giver: from where it is to the block
    offer: Way                                  # giver: from there to the meeting place
    meet: Way                                   # taker: from where it is to the block in the air
    lay: Way                                    # taker: from there to where the block goes
    back: Way                                   # giver: off the block and home
    air: float                                  # mm between the two claws at their nearest
    seconds: float
def find(desk: Desk, thing: str, to: Place, config: Config, q0: dict[str, Array], *, giver: str | None = None, least: float = 5.0) -> Handover
    # The quickest pass that gets this block to `to`. giver None = whoever can fetch it.
def meeting_places(thing_length: float, arms: Arms, config: Config, *, least: float = 5.0, n: int = 2000) -> Array
    # (k, 7) places both hands can hold a block of this length with at least `least` mm between them: x, y, z of its middle, its yaw, each claw's lean, mm ...
def clear_of(rooms: dict[str, Room], h: Handover) -> list[str]
    # Names of what stands in the way of any part of this pass; [] = go.
```

The meeting place is looked for and not typed in. With the closed form and `room.Arms`, 2000 places take seconds, once, in `duo calibrate meet`.

### 1.15 `hand`: pick this up, put it there

```python
class Job                                       # Something one hand is about to do: its rides in order, ready to fly.
    what: str                                   # "pick", "place", "hook", "shove", "home"
    arm: str
    rides: tuple[Ride, ...]
    thing: str = ''
    hold: Hold | None = None
    ends: Array | None = None
        # (5,) where the arm will be afterwards: the next job can be planned from there while this one still flies
    seconds: float = 0.0
class Landing                                   # Where a block was let go of.
    thing: Thing                                # as believed, before anybody has looked
    seconds: float
class Hand                                      # The left or the right arm, with its jaws.
    def __init__(arm: ArmConfig, body: Body, config: Config)
    name: str
    desk: Desk                                  # what to keep clear of; the same for both hands
    held: Held | None                           # what is in the jaws now. Setting it forgets where the block before it lay
    @property def q() -> Array                  # (5,) where the arm is now, rad.
    @property def rest() -> Array               # (5,) where it means to stand: there its next ride begins. After a stop at speed it swings past it
    def pick(thing: Thing | Sequence[Thing], *, hold: Hold | None = None, to: Place | None = None) -> Held
        # to = where it goes afterwards: then it is held so that it can be set down there. Several that lie side by side: see 1.10.
        # Go there, come down round it, close, feel that it's there, lift it 20 mm.
    def place(where: Place) -> Landing
        # Carry what it holds to there and let go: down until it stands, ease the joints, thumb first, finger back, up.
    def slide_in(where: Place) -> Landing       # `place`, or as near as the hand gets and then pushed to its place from there.
    def hook(thing: Thing, mm: float) -> Thing  # Draw it `mm` toward the arm, one finger behind its far end.
    def shove(thing: Thing, to: Place) -> Thing  # Push it to there with the closed claw. Neither pushes anything over the edge: OutOfReach.
    def home()                                  # Fold up, by plan.routes.home.
    def jaws(mm: float, *, squeeze: float = 0.0) -> float  # Open or close.
    def plan_pick(thing: Thing, *, hold: Hold | None = None, desk: Desk | None = None, start: Array | None = None) -> Job
        # `desk` and `start` = how things will be by then (Moves.after, and Job.ends of the job before); None = as they are.
    def plan_place(where: Place, *, held: Held | None = None, desk: Desk | None = None, start: Array | None = None) -> Job
    def plan_home(*, desk: Desk | None = None, start: Array | None = None, past: Also | None = None) -> Job
    def fly(job: Job, *, gates: Sequence[Gate] = (), group: str = '') -> list[Ticket]
        # Start it and come back at once. ValueError when the loop would refuse any of its rides, Bumped when somebody has pushed the arm away since it was thought out: then none is flown.
    def refused(job: Job) -> str                # Why the loop wouldn't fly all of this; "" = it would. Two hands set off together, or neither.
    def done(job: Job, outcomes: Sequence[Outcome])
        # What came of it: updates `held`, raises Missed, Bumped or Dropped.
    def comes_to_rest()                         # Wait until it stands where it holds: after a touch an arm still swings, and one that was pushed holds somewhere else since.
    def follow(q: Array, jaws: float | None = None, *, squeeze: float = 0.0)
        # A short careful ride to put things right. Raises Bumped when it meets something: then the hand stays there and keeps what it holds.
    def shape(q: Array | None = None) -> tuple[Solid, ...]
        # This arm, and what it holds, as boxes to keep clear of, for the other one's Room.
    def room(*, desk: Desk | None = None, other: Hand | None = None, skip: Sequence[str] = ()) -> Room
        # The desk as this hand has to avoid it, the other arm where it stands now included.
```

Keep these, they were all paid for:

- Letting go starts from where the jaws *are*. Jaws that hold something stand 200 to 360 counts short of their goal, and a goal that is walked up from there opens nothing for the first 0.14 s. And the hand leaves as soon as the jaws have really opened, not after a fixed time.
- The thumb opens 4 mm before the finger moves at all. The jaws answer about 0.1 s late, and a finger that backs off too soon drags the block 3.7 mm along.
- The joints ease their push just before letting go, or the hand bobs when the block stops carrying it.
- The finger backs off with up to 2 degrees of tilt, so that no joint is asked for 120 to 190 counts in 0.16 s.
- Straight up off a block, not along the slant of the claw.
- After a bump with a block in the jaws: back the way it came, set it down where it came from, then tell. Only if the carry began right over that place; a block that was handed over or caught has no such place, and the hand goes on holding it. And only once: a hand that meets something again on its way back stays where it is, its jaws shut.

### 1.16 `duo`: both hands

```python
class Caught                                    # How a push-and-catch went.
    ok: bool
    thing: str
    moved: tuple[str, ...]                      # what else isn't where it was: nothing, if it was done well
    seconds: float
class Duo                                       # Two hands, one pair of eyes, one desk.
    left: Hand
    right: Hand
    eyes: Eyes
    body: guard.Lookout
    config: Config
    desk: Desk                                  # the desk as it was last seen, with everything done since then worked in
    @classmethod def open(config: Config | None = None, *, sim: Desk | bool = False) -> Duo
        # The real arms, or the simulator: sim=True with an empty desk, or a Desk to start from.
    def hand(name: str) -> Hand                 # "left" or "right".
    unseen: tuple[str, ...]                     # what an arm was in front of in the last look: in `desk` as it was believed to be, not seen
    doubts: tuple[str, ...]                     # what the last look was less good for than others, in words; told when it is new
    def ready(*, measured: bool = True)         # Before the first move of a job: guard.preflight, both arms awake, nothing unknown in the jaws.
                                                # measured False = a calibration, which finds the numbers that are missing.
    def look() -> Desk                          # Look, and remember it in `desk`.
    def pass_across(thing: Thing, to: Place, *, giver: str | None = None) -> Landing
        # One hand takes it, the other takes it over in the air and sets it down, on whichever side `to` wants.
    def push_and_catch(cue: Thing, star: Thing, *, by: float | None = None) -> Caught
        # One hand pushes `star` out of a row with `cue`, the other one catches it on the other side and holds it. by None = until it balances over what it ...
        # Raises Bumped when either arm was touched on any ride: both go off the row, carefully, and stay there with what they hold.
    def both(left: Callable[[Hand], None], right: Callable[[Hand], None])
        # Two jobs at once, kept apart by gates (plan.together).
    def home(*, fresh: bool = False, blind: bool = False)
        # Both arms folded up, motors off. What a hand still holds it puts down first: where there is room, else straight down.
        # fresh = look at the desk first; blind = without the camera.
    def close()                                 # Hold still and let go of everything else.
```

### 1.17 `calibrate`: measure, don't tune

**The order.** Somebody with two new arms has a `duo.toml` and nothing measured. `duo calibrate` says each time which one is next and what has to be on the desk for it, and each one asks only for what those before it have found:

| | What is done | What is known afterwards | Asks for |
|---|---|---|---|
| `limits` | a person moves the limp arm from stop to stop, and folds it up once | the stops; about where the zeros are (two real arms: up to 9 degrees off) | nothing. No camera and no server: it opens the port itself and talks in the person's own window |
| `camera` | one look at the desk as it is | the map from pixels to mm, the lens's height, each marker's turn | nothing |
| `hand` | touches, twelve carries of a block with a marker, three put-downs | zeros, where the arm stands, how blocks land | `limits` of both arms, `camera` |
| `touch` | touches alone | the height, and the wrist's zero when it is that alone | `hand` of both arms |
| `jaws` | closes on blocks of known width, and on nothing | width against count, what "empty" reads | the same |
| `lag` | a tour high over the desk | how each joint trails, its top speed, the reflex's room | the same |
| `meet` | worked out, nothing moves | where in the air both hands can hold a log | nothing |

Why `hand` comes before `touch` and `jaws`: an arm of which only the stops are known comes down one to three centimetres from where it should. Touches alone would take that for the height of the arm. And jaws that come down a centimetre beside a flat log tip it over and close on another side of it: in the simulator one table in nine was wrong like that and looked fine. `hand` can begin there because it fits its touches first, which leaves about a centimetre, and comes down with the jaws 26 mm wider than the block.

The stops don't say which way round a hand was screwed on, and with the roll half a turn off it grips nothing. So the person who folds the arm up turns its finger to the right, and holds it there for two seconds.

In the simulator (`--sim`) a calibration is a rehearsal: what it finds goes into `runs/sim/`, where no real arm looks. `limits` has no meaning there and is refused.

A calibration takes minutes, so before every touch, carry, closing of the jaws and round of the tour it looks whether somebody reaches in, waits for up to 60 s, and then ends with the arms holding still.

What else goes wrong in the middle of one: both arms go home, it looks again and goes on with the next spot. After three bumps it takes the desk for not bare enough and says what was in the way. What has been measured until then still counts, if it is enough.

**`calibrate`**

```python
ORDER = ("limits", "camera", "hand", "touch", "jaws", "lag", "meet")
class Measured                                  # One calibration's result.
    what: str
    values: Mapping[str, Any]                   # as they go into duo.measured.toml
    left_over: float                            # what the fit couldn't explain, mm unless `unit` says otherwise
    unit: str
    good: bool                                  # is that as good as it should be? False = nothing has been written
    words: str
def run(duo: Duo, what: str, *, arm: str | None = None, say: Callable[[str], None] = ...) -> list[Measured]
    # One of the names above but `limits`, for one arm or for both. Writes what is good. Raises NotSafe when one that comes first is missing.
def by_hand(config: Config, *, arm: str | None = None, say: Callable[[str], None] = print) -> list[Measured]
    # `limits`. Opens the servo port itself; `say` has to reach the person who moves the arm.
def stale(config: Config, today: float | None = None) -> list[str]  # What was never measured, and what is older than it should be.
def next_one(config: Config) -> str             # Which one is due, as it is typed, and what has to be on the desk for it.
```

**`calibrate.limits`**

```python
class Limits                                    # Raw counts, jaws last.
    low: Array                                  # (6,)
    high: Array                                 # (6,)
def sweep(bus: ServoBus, ids: tuple[int, ...], *, say: Callable[[str], None] = print, seconds: float = 180.0) -> Limits
    # Watch until every joint has been to both of its ends and back twice.
def fold(bus: ServoBus, ids: tuple[int, ...], swept: Limits, *, say: Callable[[str], None] = print, seconds: float = 120.0) -> float
    # The count at which the roll's model angle is 0, to within a few degrees: somebody holds the folded arm with its finger on the right.
def centre(bus: Servos, ids: tuple[int, ...], limits: Limits, *, say: Callable[[str], None] = print) -> Limits
    # Move each servo's own zero so that its range lies in the middle of 0..4095 and never wraps.
def measure(config: Config, arm: str, *, say: Callable[[str], None] = print) -> Measured
```

A servo adds an offset of its own to what it reads, and another program may change it. Zeros, stops and the jaws' table are only true together with that offset, so `limits` writes all of them anew when it has changed, whoever did it. It refuses a joint that turns by 8 degrees less than the URDF says, because it wasn't at one of its stops, and an arm whose stops lie 20 degrees elsewhere against its zeros than they did, because somebody has had it in pieces.

**`calibrate.camera`**

```python
def measure(duo: Duo) -> Measured               # From one look at the desk as it is, both arms folded.
def measured(frames: Sequence[Frame], config: Config, q: Mapping[str, Array], jaws: Mapping[str, float]) -> Measured
    # The same from pictures that have been taken already.
def fit(pixels: Array, mm: Array, heights: Array, *, weights: Array | None = None, size: tuple[int, int] = SHAPE) -> tuple[dict[str, Any], Array]
    # Pixels (n, 2) that lie at (n, 2) mm and (n,) mm high -> the numbers of a CameraMap, and how far each point is off, mm.
def height_from_sides(images: Sequence[Array], blocks: Sequence[Thing], config: Config) -> tuple[float, tuple[float, float]]
    # How high the lens hangs and the pixel straight below it, from how large blocks look and how much of each one's sides is seen.
```

**`calibrate.hand`**

```python
class FiveLooks                                 # One carry. Places are (x, z, yaw) by the camera; nan where the hand hid the marker.
    before: Array
    closed: Array
    lifted: Array
    down: Array
    after: Array
    q_closed: Array
    q_lifted: Array
    q_down: Array
    lift: float                                 # mm
    high: float                                 # of the block, mm
    flush: float                                # where the block's middle is across the claw when its side lies against the finger, mm
def five_looks(duo: Duo, arm: str, x: float, z: float, lean: float, *, side: int = 0) -> FiveLooks
    # Do it once. Raises NotSeen, Missed, Dropped, Bumped, NoWay, OutOfReach.
def fit(looks: Sequence[FiveLooks], touches: Sequence[Touch], *, start: Mapping[str, float], leave: Collection[str] = ()) -> tuple[dict[str, float], Array]
    # Four zeros, the arm's x, z and turn, how high and how crooked its foot stands, the camera's height and the landing map.
def measure(duo: Duo, arm: str) -> Measured
def learn(duo: Duo, arm: str) -> Measured
    # Nothing extra to do: fit the landing map to the put-downs of ordinary jobs, newest first, from the runs folder.
```

The five looks at one block tell apart what would else be one sum: the grip, the zeros, the camera's height, and letting go (doubt 1).

**What it can't tell is the roll's zero, to better than about 6 degrees.** A block that is carried turns as the claw turns, whatever the roll is called. Only as the jaws close is it turned flat against the finger, and friction spares it that for the last degrees: with the roll 3 to 12 degrees wrong, 3 to 6 were left in the simulator. Closing on a block that was turned to either side on purpose, and taking the middle, was tried and was no better (up to 5 degrees off). Logs then come down 1 to 3 degrees turned and still within 2 mm, so it is said with every result and not mended.

Three bumps and it stops, as `touch` does: with a cup beside the block every reach ends at the cup. A bump after the fit doesn't cost the numbers, and the result says when no put-down has tried them yet, and when an arm couldn't be folded up again.

**`calibrate.touch`**

```python
class Touch                                     # One of them.
    q: Array                                    # (5,) what the joints read when the desk began to hold the finger
    y: float                                    # how high those joints say the lowest fingertip is then, mm; the truth is 0
def touch(duo: Duo, arm: str, x: float, z: float, lean: float) -> Touch | None
    # Down at 25 mm/s with a soft feeler, stop, 60 mm up. Raises NoWay when something stands beside the way down, Bumped.
def measure(duo: Duo, arm: str, n: int = 18) -> Measured
    # `n` spots spread over where this arm works, at different leans, chosen from what the eyes say is bare desk right now.
```

It writes the height, and what `hand` has measured of the arm's place; never what a person has typed in. He may move the arm and type its place in anew.

**`calibrate.jaws`**

```python
def measure(duo: Duo, arm: str, widths: Sequence[float] = ()) -> Measured
    # Close on blocks of known width, as found on the desk (at least three different ones), three times each, and on nothing at full squeeze.
```

**`calibrate.lag`**

```python
class Toured                                    # What a tour has brought.
    ticks: Array
    push: Array                                 # (5,) rad/s^2: what every joint has kept up with
    broke_off: str = ''
def tour(duo: Duo, arm: str) -> Toured
    # Look, and fly a fixed round over the whole desk, high up, at 0.5, 1.0 and 1.4 of today's speeds.
def fit(ticks: Array) -> dict[str, Array]
    # `lag` (5, 8) weights, `speed` (5,) rad/s each joint really kept up with, `room` (5,) rad and `per_speed` (5,) s: what the reflex has to forgive, so ...
def measure(duo: Duo, arm: str) -> Measured
    # Tour and fit; or only the fit, for an arm that has been on a tour before and of which there are enough recent runs.
```

Only a tour says how fast an arm can go, and records in which a joint stood still say nothing about how it trails: then it flies one, however much there is on record.

**`calibrate.meet`**

```python
def measure(duo: Duo) -> Measured
    # plan.handover.meeting_places for every kind long enough for two hands, kept in the runs folder.
```

### 1.18 `sim`, `build`, `shows`, `cli`

`build` is described in section 9, the simulator in section 5.

**`build`**

```python
class Done                                      # One move that was made.
    move: Move
    ok: bool
    off: float | None                           # mm between where it was meant to go and where the eyes have it; None = they couldn't see it
    seconds: float
    why: str = ''
class Report                                    # How it went.
    finished: bool                              # every place filled, by the eyes' word and not by the hand's: both arms were out of the way
    moves: tuple[Done, ...]
    plans: int                                  # how many times it had to think anew
    seconds: float                              # wall clock, first look to last
    arm_seconds: float
    why: str = ''
def build(duo: Duo, goal: Sequence[Place], *, dry: bool = False, tries: int = 3, say: Callable[[str], None]=print, again: Callable[[Desk], Sequence[Place]] | None = None) -> Report
    # Until the desk looks like the drawing. dry=True: only say what would be done. again = draws it anew, round a log that won't come.
def drawn(draw: Callable[[Desk], list[Place]], seen: Desk, config: Config, *, stacks: bool = False) -> list[Place]
    # This drawing where there is room for it beside whatever stands there; or, when it stands there already or half of it does, that one.
def surprises(expected: Desk, seen: Desk, touched: Sequence[str]) -> list[Change]
    # What in `seen` the plan can't live with.
```

**`sim.arms`**

```python
class Truth                                     # How the simulated arms and blocks REALLY are, as against what the config believes.
    zero_off: dict[str, tuple[float, float, float, float, float]]  # arm -> how far off each joint's zero is, rad
    lag: tuple[float, ...] = (0.04, 0.03, 0.033, 0.041, 0.059, 0.03)  # seconds each joint trails, jaws last
    friction_wood: float = 0.3
    friction_desk: float = 0.12
    friction_pads: float = 0.18
    gap: float = 0.0                            # the chance of a tick that comes 20 ms late
def model_xml(config: Config, desk: Desk, truth: Truth) -> str
    # One MuJoCo model: both arms, every block on the desk, everything fixed.
def pads(jaw: str) -> Sequence[tuple[float, ...]]
    # The finger and the thumb cut into boxes along their length, so that they hold a block the way the real ones do: by the pad, leaning on the step above ...
```

**`sim.world`**

```python
class World                                     # Physics at 1 ms, servos at 10 ms.
    def __init__(config: Config, desk: Desk, truth: Truth | None = None, *, seed: int = 0)
    t: float                                    # seconds since the start
    def step(seconds: float)                    # Let time pass.
    def joints(arm: str) -> tuple[Array, float]  # ((5,) rad, mm between the pads), as they truly are.
    def desk() -> Desk                          # Where everything truly is, fallen over or not.
    def touching() -> list[tuple[str, str]]
        # Who touches whom right now: ("left finger", "log 3"), ("left forearm", "right hand").
    def every(seconds: float, call: Callable[[World], None])  # Watch something all through a run.
    def picture(width: int = 1920, height: int = 1080) -> Array
        # What the camera over the desk would see: for trying the eyes without a camera.
```

**`sim.bus`**

```python
class SimBus                                    # A bus.ServoBus over a World.
    def __init__(world: World, config: Config)
    ids: tuple[int, ...]
```

**`sim.eyes`**

```python
class SimEyes                                   # Same calls as eyes.look.Eyes.
    def __init__(world: World, config: Config, *, mm: float = 1.0, deg: float = 1.0, blind: float = 0.0, seed: int = 0)
        # Off by about `mm` and `deg` each time; misses a block altogether with the chance `blind`.
class SimCamera                                 # Same calls as eyes.camera.Camera.
    def __init__(world: World)
```

How the simulated servos follow their goals was fitted to real runs of both arms; it is off by 1 to 3 counts on runs it never saw.

| Show | Signatures |
|---|---|
| `tidy` | `drawing(desk, config, *, only=()) -> list[Place]`, `left_out(desk, config, *, only=()) -> dict[str, str]` (what has no place in it, and why), `aside(desk, config, *, keep_free) -> list[Place]` |
| `tower` | `drawing(desk, config, *, kinds=()) -> list[Place]`, `crosswise(desk, config, *, stories=None) -> list[Place]` |
| `house` | `drawing(desk, config, *, chimney=True) -> list[Place]` |
| `jenga` | `drawing(desk, config) -> list[Place]`, `turn(duo) -> Caught`, `perform(duo, *, turns=1, stacks=False) -> list[Caught]`: a turn that goes wrong is one that wasn't caught; the job is done when all were |
| `wheel` (not built yet) | `find(look, config) -> Wheel \| None`, `turn_to(duo, wheel, pocket, hand) -> Wheel`, `fetch(duo, kind, to)`, `back(duo, kind)`, `perform(duo, *, kinds=())` |
| `handshake` (not built yet) | `perform(duo, *, short=False)` |
| `dance` (not built yet) | `figures() -> dict[str, Figure]`, `perform(duo, *, bpm=116.0, beats=32, order=())` |
| `draw` (not built yet) | `read_svg(path) -> list[Line]`, `order_lines(lines) -> list[Line]`, `perform(duo, lines, *, size=100.0)` |

**`cli`**

```python
def parser() -> argparse.ArgumentParser         # All commands and options; the shows come from shows.SHOWS.
def main(argv: Sequence[str] | None = None) -> int  # What the `duo` command runs.
def serve(config_path: str | None = None) -> int
    # Keep one duo.duo.Duo and do what comes in over a local pipe, one job at a time.
def ask(job: dict, *, config_path: str | None = None, start: bool = True) -> int
    # Hand a job to the running server (start one if there is none), print what it says while it works, return how it ended.
```

**`--sim` touches nothing real.** It opens no port and no camera, and everything it writes goes into `runs/sim/`, with a `duo.measured.toml` of its own: what a calibration finds in there, the record of a tour that `calibrate lag` would read, the last look. Only the picture of the desk afterwards lies beside it, as `runs/sim.png`. The word after `--sim` is a desk when it is a file or ends in `.json`; else it is a kind of block, and `duo tower --sim log` is a tower of logs.

**From nothing.** Without a `duo.toml`, `--sim` takes the example's desk, and everything else says that `duo new` writes one. That command puts the number of the servo board in by itself when only one is plugged in (it lists them and opens none) and says what else has to be typed. `duo look` works before the camera has been measured: it saves the plain picture, to read `camera.search` off. Then `duo calibrate` leads on (1.17). `duo home` is refused for arms whose stops nobody has measured: where they stand would be a guess.

---

## 2. Every number that belongs to one desk

Who finds it: **typed** = a person writes it into `duo.toml`. **measured** = `duo calibrate` finds it. The values are those of one real desk, to show what such a number looks like; joints in the order pan, lift, elbow, wrist, roll.

| What it means | Where it stands | On that desk | Who finds it |
|---|---|---|---|
| which USB board | `board.serial` | one number | typed; `duo new` puts it in when there is only one |
| servo numbers | `arms.*.ids` | 1-6 left, 7-12 right | typed |
| how far an arm may turn, so that it doesn't reach behind itself | `arms.*.pan` | -87 to 83 degrees | typed |
| stiffness and damping, moving and at rest | `arms.*.gains` | P 64 96 96 64 48, D 32 96 96 32 32; at rest P 16 32 32 16 16, D 32 | in the code for an SO-101, can be typed over |
| ends of each joint | `arms.*.stops` | left 675-3382, 901-3211, 867-3092, 833-3125, 1091-4095 counts; right 672-3384, 883-3229, 871-3087, 827-3168, 108-3988 | measured, `limits` |
| where the joint angles are 0 | `arms.*.zero` | left 1995 1999.2 2048 2021 922 counts; right 1995 2054.2 2079 2021 -39 | measured, `hand`; about, by `limits` |
| what each servo adds to its own reading | `arms.*.offsets` | read at the first start, compared at every later one | measured |
| where an arm stands | `arms.*.base` | right arm: 288.5 mm beside the left one. Both base planes 2.4 mm over the desk top | typed as a start, measured by `hand`, the height also by `touch` |
| where a block ends up against where it was put down | `arms.*.landing` | left (-0.3, -1.3, +2.1, +0.8) mm, from 179 landings | measured, `hand` |
| width against count of the jaws; what they read on nothing. Past the widest thing it was measured with, the table goes on in the shape of an SO-101's jaws (`config.JAWS_OPEN`), and `duo config` says for which blocks that is | `arms.*.jaws` | left 0 15 25 30 40 51 mm: 1624 1699 1785 1842 1937 2040; right 15 25 30 mm: 1724 1819 1857. On nothing 1630, and 1685 to 1699 | measured, `jaws` |
| fastest and hardest that each joint follows | `arms.*.speed`, `push` | held for 0.15 s: left 1884 1876 2114 2069 2392 counts/s, right 1706 1862 1870 1994 2184 | measured, `lag` |
| how each joint trails | `arms.*.lag` | 5 x 8 weights | measured, `lag` |
| room before the reflex acts | `arms.*.feel` | 1.1 1.2 1.6 1.8 1.3 degrees, and 2 to 9 ms of speed | measured, `lag` |
| how hard the jaws squeeze | `jaws.full_squeeze` | 450 counts past the block's width | typed |
| the camera's address; the part of the picture that is searched | `camera.source`, `search` | 690, 180 to 1720, 910 pixels | typed |
| where a pixel lies on the desk, how high the lens hangs, the point below it | `camera.h`, `height`, `below` | 0.9028 mm a pixel, turned by -1.83 degrees, 1206.9 mm, (939.5, 525.0) | measured, `camera` |
| too dark to see a hand | `camera.dark` | mean below 40 of 255 | typed |
| where the lamps throw a shadow | `camera.lamps` | (-0.36, 1.6), (2.3, 0.6) mm for every mm of height | typed |
| size, marker and weight of every kind of block | `kinds.*` | five kinds and the logs | typed |
| how crooked each marker is glued on its block | `kinds.*.tag_turn` | -1.35 to +27.28 degrees | measured, `camera` |
| the desk's outline; what never moves on it, or is not to be touched; where things belong | `desk`, `places` | | typed |
| the turning holder: its size | `desk.wheel` | radius 102.5 mm, pockets at 67, 13 high, pocket walls 29.8 | typed; where it stands is read from its marker |

What belongs to the SO-101 or to the method is a named constant beside the code that uses it: 35 counts of margin at every stop, the folded pose, how fast a hand may be near a block (35 mm/s and 7 more for every mm away), when time slows down for a joint that trails (4 degrees) and when it stops (11), fingertips never under 4 mm over the desk.

**Numbers that are not there, and should not come back.** The old program had about twenty that made up for a fault somewhere else, and each was found by trial, for one job: the right hand always sent 8 mm farther out; its aim at a catch moved by (-12, +7.5) mm and at a tower by (-10, -8); four thresholds for "something is in the jaws"; speed limits multiplied by 1.4 to 2.4, and then the reflex's room, because no joint could follow that; "believe the hand when the eyes see nothing". Most of them had one cause (doubt 1). Whoever finds himself adding such a number has found a calibration that is missing.

---

## 3. One job from start to finish

The job: a log lies flat on top of a tower on the right side of the desk; it has to stand on edge on the left. The right hand takes it, the left hand takes it over in the air, turned a quarter round its length, and sets it down. The old program took 8.1 s for it, and it uses every module.

### 3.1 What is worked out, and when

| Step | What | Who | Takes |
|---|---|---|---|
| before | the server runs: port open, compiled code warm, both arms folded, motors off | `cli.serve`, `driver` | |
| 1 | both arms wake up while three pictures are taken | `duo.ready`, `eyes.look` | 0.3 s |
| 2 | the same pictures are compared: no hand, enough light | `guard` | 0 |
| 3 | which log goes where: a `Move` of the kind "across" | `plan.order` | 1 s at most; 0 when it was thought out during the move before |
| 4 | how the giver holds it (near one end), where they meet, how the taker holds it (near the other end, a quarter turn round) | `plan.handover.find`, starting from the places `calibrate.meet` has stored | 0.3 s with step 5 |
| 5 | five ways: fetch, offer, meet, lay, back. Each is checked against the desk, the giver's against the taker's; where they can't share the air the second one gets a gate | `plan.routes`, `plan.room`, `plan.together` | |
| 6 | the ways get their clock; the jaws' widths are laid along them | `motion.pace` | under 0.05 s |
| 7 | the rides are handed over, all at once | `driver` | 0.01 s |
| 8 | they fly; the loop keeps the gates, feels for bumps, and ends the closing of the jaws when they hold something | `motion.Loop` | see 3.2 |
| 9 | as soon as the taker's fingers are off the log, a picture, with both arms' shapes left out of it | `eyes.look` | 0.2 s, during the way home |
| 10 | is the log where it was meant to be, and everything else where it was? | `build.surprises` | |

Steps 3 to 6 of the next move run during step 8 of this one, on the desk as it should be afterwards. If step 10 finds something else, they are done again.

### 3.2 What can overlap

Read from the joint log of the run that took 8.1 s, in steps of a quarter second. `=` moving, `.` standing still, `c` closing, `o` opening:

```
  seconds     0         1         2         3         4         5         6         7         8
  old  right  =======================ccccc============.......ooooo===....==========================
       left   ..=============...................======.....cccc........==================oooooo|  8.1: it stands
```

The right hand reaches, closes, offers, waits, opens, backs off, flies home. The left one comes near, waits, comes in, settles, closes, waits, lays the log down, lets go. Now the same legs at the same speeds, with gates instead of waits. This is worked out from the leg times below, not flown:

```
  new  right  ========================cccc===============....ooo==========================
       left                         ======================ccc...====================oooo|  7.4: it stands
```

| Leg (seconds, at 1.5 times the old limits) | One by one | Flown as one |
|---|---|---|
| right: reach, close in | 2.25 + 0.39 | 2.40 |
| right: offer | 1.54 | |
| left: come near, in, to it | 1.57 + 0.75 + 0.44 | 2.15 |
| right: off, back, fold | 0.50 + 1.02 + 1.77 | 2.63 |
| left: lay down | 1.99 | |

What the gates allow:

- The left hand comes near while the right one still fetches. It is timed to arrive when the right one does, instead of standing still for 1.9 s.
- The left jaws start to close during the last centimetre; the right ones open in the tick in which the left ones report "held" (`Gate(held=True)`), not after the left hand has settled. If the left ones closed on nothing, the right ones stay shut.
- The left hand leaves with the log when the right finger and thumb are 4 mm off it, not when the right hand is gone. Today it stands still for 0.5 to 0.8 s here.
- The right hand flies home while the left one lays the log down.

The ways themselves get shorter too. On the speed study's benchmark `flow` takes 24 % off a reach, 17 % off a carry and 55 % off a carry that starts at a hand-over (that one had the wrist's spin in it), and `letgo` 0.14 s off every letting go. Put into the line above, that makes 6.3 s. **The target is 6.5 s of flight and 1 s of thinking,** against 8.1 s and 10.6 s.

### 3.3 When something goes wrong on the way

| What | How it is noticed | What happens |
|---|---|---|
| the giver's jaws close on nothing | they close past `jaws.empty` | open, 20 mm up, look, think again |
| the taker's jaws close on nothing | same | open, back out the way it came; the giver still holds the log and offers it once more from what the picture shows; the second time it puts it back |
| the log is lost in the air | the jaws close to less than its width (`Until("lost")`) | both hold, look, think again |
| an arm bumps into something | the reflex | both hands of the group hold; the one with the log takes it back where it came from, the other one goes home; then `Bumped`, whatever else went wrong |
| the giver bumps into something after it has let go | the reflex | both hold; the giver goes on home, carefully; the taker stands there with the log; then `Bumped` |
| an arm bumps into something again while it puts things right | the reflex | it stays where it is and keeps what it holds, and nobody goes on; then `Bumped` |
| the log lands crooked or falls over | the look afterwards | think again: it is now simply a log that lies somewhere else |
| somebody reaches in | the stop flag (`duo stop`), or the check before the next start | both hold |

---

## 4. Both arms, one wire, one owner

### 4.1 Why the loop has its own process

The first idea was a thread: simpler, and both hands in one program. Measured with a stand-in for the loop (1.5 ms of waiting for the wire, a little numpy, 100 times a second) next to the kinds of work a planner and a pair of eyes do, 4 s each, normal priority:

| Beside the loop, in the same process | Time between two ticks, median | Worst | Ticks more than 3 ms late |
|---|---|---|---|
| nothing | 10.0 ms | 21 to 44 | 0.2 to 3.6 % |
| compiled code that lets go of Python's lock (`nogil`) | 10.0 | 10 to 23 | 0 to 0.2 % |
| plain Python | 17.7; 10.0 with a switch interval of 0.5 ms | 21 to 27 | 99 %; 0.3 % |
| OpenCV looking for markers | 10.0 | 21 to 30 | 0.2 to 2.9 % |
| compiled code that keeps the lock | 100; with the short switch interval 3 ticks in 4 s | | 100 % |
| reading a large JSON file | 139 to 650 | 240 to 1010 | 100 % |

So a thread would work as long as nobody ever calls anything that keeps the lock: one library call, one import in the wrong moment, and two arms fly blind for a second with a reflex that doesn't look. That can't be promised, so the loop gets a process of its own and does nothing else. At 45 ms an arm has already flinched at nothing because other threads were busy.

What it costs: rides are data and go through a pipe (a thousand rows are 40 kB), and conditions to end a ride early have to be plain data (`Until`, `Gate`), not functions.

### 4.2 One tick

At 1 Mbaud a byte takes 10 microseconds.

| | Bytes | Time |
|---|---|---|
| ask twelve servos for their positions | 20 | 0.2 ms |
| twelve answers | 96 | 1.0 ms |
| work: lag, reflex, gates, for two arms | | about 0.5 ms |
| twelve goals in one message | 44 | 0.4 ms |
| one servo's load, voltage, temperature (every sixth tick) | | 0.5 ms |
| USB there and back | | 1 to 2 ms |
| together | | **about 3.5 of 10 ms** |

Each servo that still has the factory's answer delay of 0.5 ms adds that much, so that is set to 0 at the first start. Two threads that share the wire under a lock came more than 3 ms late in 1.1 to 4.2 % of one arm's ticks; one arm alone in 0.1 to 0.4 %.

### 4.3 Who owns the port

- The driver process, and nobody else, but for one moment: `duo calibrate limits`, which moves nothing, ends the server and opens the port itself, under the same lock. `duo serve` starts the driver; every other command talks to the server over a local pipe (`multiprocessing.connection`: a named pipe on Windows, a socket file elsewhere). No network port is opened. The pipe is named after the folder of `duo.toml`, and its key lies in the person's own folder (`~/.config/duo`), so that the runs folder can be deleted while a server runs.
- A command that finds no server starts one. Two at once: the second one gets `PortTaken` with the first one's process number.
- The lock file holds the process number and its start time. If that process is gone, the lock is taken over. The serial port itself is exclusive on Windows; while any other program has it, opening it fails, and the message says so.
- At the start the driver reads before it writes: positions, goals, torque. Then it writes the settings that differ, all twelve servos.

### 4.4 Stop

`duo stop`, Ctrl-C in any `duo` command, and anything that creates the stop file do the same:

1. The flag goes up. The loop looks at it every fifth tick and holds both arms: goal = where each joint is, plus what it hangs by. Jaws that hold something keep their goal, so a stop drops nothing; all others, closing ones above all, stop at the width they have. At full speed the hand still travels about 2 to 5 cm.
2. If the loop hasn't written "holding" within 0.3 s, the driver process is ended. The servos finish the last goal they have, which is at most 60 ms ahead, and hold it.
3. The command says how things stand, from a state file that the driver writes ten times a second: folded or out over the desk, and what is in which jaws.

Nothing in the package turns motors off while an arm is out over the desk. `duo home` is what comes after a stop: it looks at the desk as it is now, sets down what is held, then brings both arms home, one after the other if they might meet.

**What a hand holds after a stop** nobody has noted, because that is done when a job is over (`Hand.flown` is the job that isn't). `duo home` makes it up: the hand holds what its jaws squeeze; what has come to the place where it was to go stands there and is only let go of; what was still to be lifted lies where it lay. Two hands at one block first leave each other: the one that the block isn't in, or not for sure, opens and goes back along the way that was looked up for it, and a cue comes out of the tower the way it went in. Only then is anything put down, on a spot that is free by a fresh look, and when there is none, straight down where the hand is.

**There is a way home from any pose.** First the usual ones (up, back with the shoulder, into the fold). When none of them is clear, the other arm counts with its exact shape and not as boxes, and every pose on the way is looked at, 0.3 rad apart; that takes about a second. Only when there is none that way either may the hand scrape along its own foot and shoulder: to stay out would be no better. A thing that the hand itself stands in, by what the eyes say, isn't there: the arm hides it, and it has been moved.

**A stop belongs to whoever said it.** The flag stays up whatever else happens: the job ends, the server ends, a new one starts. Only `duo home` takes it down, and only one that a person typed after that stop. So every command notes which stop was in force when it was typed (`StopFlag.which`), and whatever was asked for before a stop, `duo home` included, isn't done after it: it has waited in the queue, or its server was still starting, or that one was just opening the arms (2 to 3 s). The flag is taken down by that number, so no stop can fall between the question which one it is and its end. A way home that is refused lifts nothing. And a server that finds an arm out over the desk, or something in its jaws, when it opens the arms, puts the flag up itself: it can't know what that hand was doing. A job whose window was closed while it waited isn't begun; one that flies is finished.

When a person's hand is caught in the claw: pull the arms' power plug. No program can do that, so it has to stand in the README.

### 4.5 When something dies

| What dies | What the arms do | What the next start does |
|---|---|---|
| a `duo` command | nothing changes, the server finishes the job (Ctrl-C stops it) | |
| the server | the driver sees the pipe close, holds, writes how it left the arms, ends; motors stay on | finds them by reading. An arm that is out, or holds something: only `duo home` may move it |
| the driver, or it hangs | the servos finish their last goal and hold; the server raises `DriverGone` (it knows a driver that hangs by its silence: no new reading for 0.25 s, no answer for 2 s) and starts nothing by itself | same |
| the camera, or its plug is out, or it goes on sending its last picture | what flies goes on; nothing starts any more | it is opened anew every 2 s and comes back by itself; until then there is `duo home --blind` |
| the wire | three silent ticks running (0.2 s) are sat out and nobody is told anything new, because a USB port that hiccups is back by then. Longer than that it is a plug or a cable: the driver notes which and ends, the servos hold | same |
| the computer | the servos hold their last goal for as long as they have power | same |
| the arms' power | both arms fall. What they hold, falls | limp arms: nothing is assumed about the jaws |
| one servo (overload) | that joint goes limp and the arm comes down on it; the others hold. Every position comes with the servo's complaints: after five ticks of them both arms stop and the stop flag goes up with that servo's name. A standing arm also notices a joint that has left its place without a word. The joint's goal goes down with it, so nothing is thrown back up when the servo returns | nothing moves until a person has taken the flag down; `preflight` refuses while the servo still complains |

**Something in the jaws after a crash.** The jaw servo still has its goal, set past the block's width, so it goes on squeezing. The new start must not lose that: `wake` reads the servo's goal and, when it lies well below the reading, keeps it. Before a hand is believed to hold something, `calibrate.jaws`'s number for "empty" decides.

### 4.6 What keeps everything whole

| What | Where |
|---|---|
| stops on touch: a joint off its plan by more than honest motion explains, three ticks running, holds right there | `motion.Loop` |
| gives more room for a moment after a gap between ticks, instead of flinching at nothing | `motion.Loop`; never more than a joint can have travelled in that time, and the reflex is never off |
| a wrist that doesn't move at all is a sleeping servo, not a touch | `motion.Loop`, unless its servo says that it pushes: then somebody holds it |
| slows time down when a joint falls behind, stops it when it is far behind | `motion.Loop` |
| wakes a stuck joint after 1.2 s, gives up after 25 s | `motion.Loop` |
| no goal outside the joints' ranges and the jaws' | `motion.Loop`, per arm |
| the first goal after a start is the present position: nothing jumps | `motion.Loop`, jaws excepted |
| motors off only when folded | `Body.limp` refuses |
| swinging hand = look at the screws | `motion.shaking`, asked after every job by `server.run`. What rings for 2 s after a touch or a stop doesn't count |
| holds still when stopped, motors on | `guard.stop` |
| no start before both arms are folded | `server.Keeper`: folded, or a state the server itself knows; else only `duo home` |
| motors off at the end only if both are folded | `duo.home` |
| refuses while something moves over the desk | `guard.Lookout`, before every start: see 4.7 |
| refuses in the dark | the same, and in every look |
| fixed spots only when the desk there is bare | `calibrate.touch` picks bare spots |
| every pose of one arm against every pose of the other | `plan.room.Arms`, `plan.together` |
| one conversation on the wire at a time | one loop, so no lock is needed |
| fingertips never closer to the desk than 4 mm, 6.4 where there is a choice | `grip.low_for` |
| jaws closed on nothing: open, back off | `hand.pick` |
| a lost block is noticed on the way | `Until("lost")` |
| bumped with a block in the jaws: take it back | `hand.place` |
| a servo message is tried three times | `bus.Bus` |
| motors off for all, even when one servo answers with a fault | `bus.Bus.torque` |

### 4.7 Three rules for everything that moves

- Hands over the desk are looked for before every motion that starts from standing still, in every job, with the arms' own shapes left out. This is one place and not a habit: `Duo` and its hands move the arms only through `guard.Lookout`, which asks the camera before every ride, move of the jaws or waking that comes when nothing has flown for half a second, and before the first one after a stop or after a move of `build` in any case. The desk has to be at rest for 0.6 s, and light enough to see a hand. A start waits for up to 60 s. In the dark, or without a picture, it is refused; and when the arm has just met something and was to get off it, the refusal says that, too. `duo home` is no exception; when the camera is broken, a person who has looked himself types `duo home --blind`. What no camera sees by movement is a hand that holds quite still.
- The reflex is on for both arms on every leg. Pushing straight outward slowly is not felt at all (0 of 16 tries), so a push of `shove` or `push_and_catch` ends at a place, never "when it is felt", and is looked at afterwards.
- The state file says what is in the jaws, for both arms.
- A camera or a desk that somebody has pushed makes every hand come down beside the blocks. Every look with both arms at home holds its picture against the first one of these eyes, every ten seconds at most (`camera.moved_since`). From 4 mm on nobody goes on, when the last picture that was still like the first says so as well. One comparison alone may be wrong, with many blocks moved at once or in another light: then it is said, and no more. What a look is less good for than the one before it, `Duo.look` tells once. Every look's picture goes into the job's record.

---

## 5. Without the arms

**MuJoCo**, for three reasons. Friction, jaws and delays had been fitted to real runs with it already. Its models of the SO-101 come from the makers of the arm. And it runs without a window on any machine, faster than real time: two blocks moved, 9.9 s of arm time, in 1.2 s including the planning (measured).

What is swapped is as little as possible: `sim.bus.SimBus` for `bus.Bus`, `sim.eyes` for the camera, `motion.LocalBody` for `driver.Driver`. Planner, grip, hands, shows and the loop itself are the same code. Time passes only inside `SimBus.nap`, so a run is the same every time, as long as `arrange` gets its thinking done: it stops after a number of desks, and on a slow or busy computer by the clock before that.

`sim.arms.Truth` lets a test make the simulated arm different from what the config believes: joints with wrong zeros, other lags, slippery blocks, late ticks. A test that only ever runs a perfect arm proves little.

| The tests can prove | How |
|---|---|
| closed-form kinematics agree with the URDF | 20 000 random poses |
| no ride leaves a joint's range, speed or push | every ride of every show, tick by tick |
| no hand touches anything it shouldn't, and the arms never touch | `World.touching` at every step |
| every show runs to its end from a hundred random desks | pass rate, seconds, mm off |
| `arrange` solves the cases of section 9 and never makes an impossible plan | labelled real desks; random piles |
| a stop holds within 60 ms; a dead server or driver leaves the arms holding; a restart keeps the squeeze | real processes, simulated bus |
| the eyes find every log on the labelled pictures, with no hint | `tests/data/wood`, half of it held back |
| the calibration finds an error that was put in on purpose | `Truth(zero_off=...)`: after `calibrate hand`, landings within 2 mm |

| Only the real arms can prove | Why |
|---|---|
| twelve servos at 100 Hz on one wire | USB and the servos' own answer times |
| lag weights, top speeds, reflex room, jaw tables | they are properties of these servos at this voltage |
| that a thin slick block stays in the jaws | the physics never showed it shooting out; the real one did 7 times of 7 at full squeeze |
| that the let-go doesn't drag a block | needs the jaws' real 0.1 s of delay; the physics only shows it since somebody put the delay in |
| what wood on wood does when it is nudged | one end held, the other swung, where the physics slid both evenly |
| ringing after a screw came loose | not modelled |
| that an arm stands where the config says | that is what `calibrate` is for |
| that the eyes work in the evening under one lamp | pictures help, more pictures help more |

Real-arm tests carry the marker `real` and never run by default.

---

## 6. What has to be shown

| Part | It is good enough when |
|---|---|
| body and simulator | every row of the tables in 4.5 and 4.6 has a test; twelve simulated servos fly two rides with gates at 100 Hz |
| eyes | on the pictures marked `held`: 95 % of the logs that are wholly visible found within 3 mm and 3 degrees, none invented, no hint given; one look under 0.3 s |
| hands | 200 random picks and places in the simulator: nothing dropped, 2 mm off at most with true zeros; a pass from any reachable place to any other, 10 of 10; nobody touches anything |
| calibrations | an arm of which only the stops are known, 3 to 9 degrees off, comes out of the whole order within half a degree, and blocks land within 2 mm |
| building | the cases in 9.5 and 200 random piles: a plan within 2 s; `build` finishes them in the simulator with errors of 3 mm put in |

The tests lie in `tests/body`, `tests/eyes`, `tests/hands` and `tests/arrange`; what needs the arms goes into `tests/real`, carries the marker `real` and never runs by default.

**The order on a real desk**, when something deep down was changed:

1. `duo config`, `duo ports`. Nothing moves.
2. One arm, empty desk: wake, home, stop, kill. Then the other. Then both.
3. The calibrations, in the order that `duo calibrate` gives (1.17).
4. Tidy with one hand, then the pass, then the house, then jenga.
5. Each job against the clock in section 11.

---

## 7. What is left out, and why

| Left out | Why |
|---|---|
| racks, funnels, slots to press things into | they don't stand on the desk any more. If they come back they are a fixture with slots, like the wheel |
| bricks, cups, pouring, throwing | single tricks for things that are gone |
| taking several logs at once, planned by `arrange` | the hand can (1.10), the planner doesn't think of it: a pile hardly ever has them lying side by side, and one drawing would have to know layers |
| watch pages, captions, films | another program's job. `record` keeps enough to make them from |
| triggers from chat rooms and lights | belong to whoever calls `duo` |
| switches back to an older behaviour | the log and the tests are for that |
| boxes round the arms that one claims and the other waits for | gates do the job with exact shapes |

Pictures that go into `tests/data` or `docs/media` have to be looked at one by one: no people, no hands, no screens, no paper that can be read.

---

## 8. Third-party pieces

| Piece | Where it is used | Licence | What we have to do |
|---|---|---|---|
| SO-101 URDF, MJCF and STL files, from TheRobotStudio's SO-ARM100 repository | `models/so101/`: kinematic constants, finger shapes, simulator | Apache-2.0 (the licence file names no copyright holder) | keep the licence text beside the files, say where they come from and what was changed (padded jaws, two arms) |
| its motor parameters are, by its own README, adapted from the Open Duck Mini project | the same files | Apache-2.0 | name it in NOTICE |
| the URDF was generated with onshape-to-robot | nothing of it is shipped | MIT | nothing |
| LeRobot (Hugging Face) | servo register addresses, sign bits and settings in `bus` were copied from version 0.4.4 | Apache-2.0, "Copyright 2024 The Hugging Face team" | a line in `bus.py` and in NOTICE |
| Feetech's servo protocol | `bus` speaks it; written from the published register table, no Feetech code | protocol, no licence needed | nothing. Don't copy from their SDK: its packages carry different licences in different places |
| MuJoCo | `plan.room`, `sim` | Apache-2.0 | dependency |
| OpenCV, with its ArUco markers | `eyes` | Apache-2.0; the pip package's own scripts MIT; its wheels bring FFmpeg under LGPL-2.1 | dependency, not shipped by us |
| numpy, scipy, numba, pyserial | everywhere | BSD | dependencies |
| pytest, hatchling | development | MIT | nothing |

**Suggested licence for this package: Apache-2.0.** The model files and the copied table are under it, so one licence covers the whole repository. NOTICE then has three entries: TheRobotStudio, Open Duck Mini, LeRobot.

Not settled: the printed markers, the wheel and the blocks are the owner's own designs; whether their print files go into the repository is the owner's decision.

---

## 9. `arrange`: every building job is a drawing

### 9.1 Why

A tower had fallen over. Taking the pile apart with the old program took 15.7 minutes on the clock: eight runs, in which the arm moved for 61 seconds. The rest was a person's work done by hand: look at the picture, type a pixel, an angle and "edge", guess which log could come out first, be told "my claw meets the one beside it", try the next one. Nothing in that needs judgement. It needs a search.

So: **a goal is data, the desk is data, and one engine gets from one to the other.** A tower, a house, a tidy desk, "everything to the side" are lists of places and nothing else.

### 9.2 The desk, the goal, the moves

**The desk** is `world.Desk`, as the eyes have it. **The goal** is a list of `world.Place`: x, z, yaw, foot, which side up, and the names of the places it stands on. Any log may fill any place that wants a log. A log on the wrong side may fill it too, at the price of a pass.

| Move | Possible when | What it costs | How sure is the outcome |
|---|---|---|---|
| **carry**: take it, set it down in its place. Held at its middle or 16 mm toward either end, finger on either side, claw leaning 0 to 17 degrees; a flat log also by its two ends, when no finger fits beside it | nothing stands or leans on it; the open claw can come straight down round it; the **same** hold and lean work where it goes | 4.7 s (median of 98 real ones) | 1.9 mm off, 9 of 10 under 4.8 |
| **hook**: one finger behind its far end, the thumb up out of the way, drawn 30, 45 or 60 mm toward the arm along its length. With the tip at 14 mm it passes over the wheel's disc | room for one finger (15 mm) behind its far end; nothing in its way along its own line | 5 s | a few mm; look |
| **shove**: the closed claw (33 by 14 mm) comes down beside it and pushes it 30 or 50 mm over the desk. By its end along its length; by its side; or along the slant of a neighbour it touches | the closed claw fits beside it; its outline, pushed along, runs into nobody | 4.5 s assumed | it may turn up to 30 degrees when pushed near its end; look |
| **park**: carry it out of the way, onto open desk or flat on top of another flat one | as carry, and the spot is in nobody's way later (9.4) | 5 s | as carry |
| **across**: hand to hand in the air; also turns it from flat to edge or back | both hands reach, and it is 56 mm long or more; see `plan.handover` | 8.6 s | as carry |

**The edge of the desk is in the way like anything that never moves.** Nothing is set down, parked or passed to a place where any of its outline would be over it, and nothing is pushed to within 10 mm of it unless it lies nearer already: nobody can say exactly where a push ends. `check` says so about a drawing, and `handover.find` and `Hand.plan_place` refuse it with OutOfReach.

Two rules about things that touch:

- **Push along, never into.** A log that lies against the side of another one is pushed along that side, in the direction the other one slants as seen from above. That is how the real pile was opened: a flat log was pushed by its side, 13 mm off its middle, straight away from the arm for 44 mm. It turned by 30 degrees on the way, and the one on edge that had been pinned against it could be taken.
- **What is being leaned on goes last, and only the way the other one tips.** A log on edge that has started to fall over and rests on its neighbour (`Thing.tilt`) is held up by everything in the row behind that neighbour. None of those may be taken, hooked or pushed, except the outermost one, in the direction of the tilt. Afterwards: look, because nobody knows how the rest comes down.

**`plan.moves`**

```python
class Move                                      # One thing one hand does (or both, for "across").
    kind: Literal['carry', 'hook', 'shove', 'park', 'across']
    thing: str
    hand: str                                   # "left" or "right"; for "across" the one that takes it up
    to: Place                                   # where it will be afterwards
    hold: Hold | None                           # None for hook and shove
    seconds: float
    look: bool = False
        # nobody can say exactly where it ends up (a shove, something that was leaning): plan no further than this, look first
    why: str = ''                               # "its place", "frees log 4", "out of the way"
class Holds                                     # Every way one hand can take (or leave) one block where it is.
    ways: tuple[Hold, ...]
    blockers: frozenset[str]                    # who is in the way of the others; empty and no ways = out of reach
class Moves                                     # All the questions about one desk.
    def __init__(desk: Desk, config: Config)
    def holds(thing: str | Thing, hand: str, *, leaving: bool = False) -> Holds
        # How could this hand take it? leaving=True: how could it let go of it there and get its fingers out again?
    def carry(thing: str, to: Place) -> Move | None
        # The best hand and the best hold that work at both ends, or None.
    def across(thing: str, to: Place) -> Move | None
        # Hand to hand: for a place only the other arm reaches, or one that wants it on another side.
    def hooks(thing: str) -> list[Move]         # Drawn 30, 45 or 60 mm toward the arm.
    def shoves(thing: str) -> list[Move]
        # Pushed 30 or 50 mm, only where the block's whole outline passes its neighbours without running into one.
    def parks(thing: str, keep: Keep, n: int = 2, *, up: str | None = None, then: Place | None = None) -> list[Move]
        # The nearest `n` spots where it is in nobody's way. then = where it is to go right afterwards: only spots count from which it gets there.
    def blockers(thing: str, to: Place | None = None) -> frozenset[str]
        # Who has to go before this one can be taken (and, with `to`, set down there).
    def after(move: Move) -> Moves              # The desk once this has been done.
    def route_ok(move: Move) -> bool            # The whole flight, not only its two ends, as the hand will look it up: there, 20 mm up with the block, and on.
    def refused(move: Move) -> Move | None
        # The same long look: None = it can be flown. Else what can't, for `wary`: this move; or a move to where the block lies, when the hand doesn't even get to it.
class Keep
    # Room that must stay free: where a hand will have to come down for every grab and every set-down that is still to come, and every place in the drawing ...
    def __init__(desk: Desk, todo: Sequence[tuple[str, Place]], config: Config)
    def free(thing: Thing) -> bool              # Would it be out of everybody's way there?
```

### 9.3 The search

**`plan.order`**

```python
class Plan                                      # What to do, in order.
    moves: tuple[Move, ...]
    fills: dict[str, str]                       # place -> the block that will stand there
    whole: bool                                 # False: it leads closer to the drawing but not all the way; `stuck` says why
    seconds: float                              # of arm time
    thought: float                              # seconds it took to find
    stuck: str = ''
def arrange(desk: Desk, goal: Sequence[Place], config: Config, *, think: float = 2.0, wary: Sequence[Move] = ()) -> Plan
    # The quickest way it finds within `think` seconds. wary = what went wrong; one that takes `inf` seconds can't be done at all, and without a hold not from anywhere.
def match(desk: Desk, goal: Sequence[Place], config: Config) -> dict[str, str]
    # A first guess of who goes where (place -> block), the nearest and the right way up first.
def check(goal: Sequence[Place], config: Config) -> list[str]
    # What is wrong with a drawing by itself, as sentences; [] = it can stand.
```

```
best = heap of (seconds so far + 1.3 x seconds still needed at least, desk, moves so far)
while there is time:
    take the best desk; skip it if it has been seen
    every place filled?                                          -> done
    open   = places that are empty and whose supports are there
    spare  = blocks that don't stand in a place already

    for every spare block:
        something on top of it, or no hold at all?               -> note who is in the way
        else for every open place it suits:  carry, or across if it lies on the wrong side
             no hold that works at both ends?                    -> note who is in the way there
    for everybody who was noted (and doesn't stand in its place): park, hook, shove
    put every new desk on the heap
```

"Seconds still needed at least" is 4.7 s for each empty place, plus the price of a pass for each block that has to be turned, plus 2.5 s for each place that has no block anybody can get hold of yet, plus a little for every block that is stuck. That third part matters: without it a shove costs 4.5 s and seems to bring nothing, and the search tries everything else first. With it, freeing a block counts as progress.

It has an answer as soon as it comes upon the first whole plan, and looks for a quicker one until its time is up. If it finds none, it gives back the moves that got closest and says what it is stuck on.

### 9.4 Parking without regret

The mistake made by hand was to put a log where a later grab needed the room. `moves.Keep` holds two lists for the jobs still to come: where the open claw will stand for every grab and every set-down, and the outline of every place that is still empty. A parking spot has to stay out of all of them by 2 to 3 mm. Of those that do, the nearest two are tried.

### 9.5 What a prototype did

Before any of this was written: one core, plain Python around one compiled function. Geometry only: no whole ways, no second arm, nothing moved.

| Desk | Plan | Arm time | Found in |
|---|---|---|---|
| **the real pile** at 18:28, from the labelled picture `1231_182841.jpg` (10 logs on that side, 2 of them out of reach), to the six-log jenga tower | 6 moves, two of them passes that turn a flat log on edge | 38 s | 0.9 s; 18 desks looked at |
| the same pile at 18:44, as left by hand | 6 moves, one pass | 33 s | 1.8 s |
| on edge, pinned between a flat one and a wall | pushes the pinned one out by its end, then three carries | 20 s | 0.5 s |
| two on edge side by side, 8 mm apart | pushes one out by its end, then two carries, both held 16 mm off the middle | 15 s | 0.2 s |
| four on edge side by side, 4 mm apart | two pushes, four carries | 29 s | 1.5 s |
| one on edge beside the wheel, no room for a finger between them | pushes it toward the arm by its far end (the hook does the same, at 0.5 s more), one carry | 9 s | 0.07 s |
| one on top of another, to be rebuilt crosswise elsewhere | parks the top one clear of both grabs, then two carries | 15 s | 0.7 s |

These seven are tests now. An eighth is open: a wall that is *tipping* onto the pinned log, with the flat one holding both. By the second rule only the flat one may go, away from the wall, and the closed claw doesn't fit between it and its neighbour to push it there. The prototype answers "nobody can be moved", which is honest and not good enough. Two ideas: push it by its end at a slant, or drag it from above with both tips pressed on its top.

### 9.6 Why a check takes milliseconds and not a second

One candidate used to take a second, in a new process. Kept warm, the same planner needed 40 ms (median), 497 at worst when a place was out of reach. So most of that second was Python starting up. The prototype answered "all 24 ways to take this log where it lies" in 4.2 ms (median), 9.5 at worst. In the order of what it brought:

1. **A process that stays.** Loaded, compiled, warm.
2. **Closed-form joints.** 20 microseconds a pose instead of 5 ms.
3. **Straight down is one test.** A claw that comes down vertically meets a thing exactly when a point of it ends up below that thing's top, inside its outline. 1060 points against 16 solids: 22 microseconds. No path, no steps.
4. **Remember with the neighbourhood.** What hold a log offers depends on the log and on what lies within 105 mm of it. In a search nearly everything stays where it is: 75 % of all questions on the real pile were answered from memory.
5. **The long check last.** A whole way with the forearm, the load and the other arm takes about 30 ms; it is done for a move that is about to be used, not for every move that is thought of. `build` asks `Moves.refused` before a hand sets out, and when the answer is no, for the same move with every other hold.
6. **Without Python's lock,** so the next plan is made while the arms fly.

Compiling the loop over the holds as well should bring 4 ms down to well under 1.

### 9.7 What it needs from the others

**From the eyes:** every block in reach, with place and turn to 2 mm and 2 degrees, the right side up, and the right foot when it lies on another one. A block they are not sure of has to be in the list with `sure` below 0.5: it is gone round, never grabbed, never forgotten. How sure the height is comes along as `foot_sure`; `trust` leaves alone what is a guess and looks like the top of a tower, because a second look by the same eyes repeats the first one's mistake. A tipped one needs `tilt` and `tilt_to`. A log that isn't there is worse than one that is missed: the jaws close on nothing and the plan is made again.

**From the hands:** `grip.fingers` and `Room.below` for the checks; how long a way takes (`routes.Way.seconds`), so that prices are true; and honest exceptions: `NoWay` with the names of who was in the way, `Missed`, `Dropped`, `Bumped`.

### 9.8 `build`: one move, a look, think again

```
desk = look;  plan = arrange(desk, drawing)
until every place is filled, by the eyes' word:
    a hand over the desk?             wait until it is gone. Then, and when the last picture is older than 1.5 s, look again:
                                      somebody may have put something down, a block or a thing without a name. If so, arrange again
    no clear way for the next move?   the same with another hold; where there is none, arrange again without it
    is it only carried out of the way, to go to its place from there?   no clear way on from there counts like no clear way to there
    fly the next move;  meanwhile think out the one after it, on the desk as it should be then
    look, as soon as the fingers are off the block
    as expected, give or take 6 mm?   go on. The next hold is aimed at where the block really is
    anything else?                    arrange again from what is there (0.1 to 2 s)
    a move marked `look`?             always arrange again
both arms home, and look once more:   the claw was over the last block when its picture was taken. Not as it should be? Go on
```

What counts as a surprise: a block that isn't where it was put by more than 6 mm or 8 degrees; one that moved and wasn't touched; one that is gone or new. The same move failing three times, or twelve plans in a row that begin with a move no hand can fly, ends the job, arms home, with the reason as the last line. In a tidy it is only that one log that is left where it is, and the rows are drawn anew round it. A push after which the block lies where it lay has failed as well. And a block that no hand could fly to its place from three different spots doesn't go to that place any more until another one is filled: else it would be carried to and fro for ever, each time to one more spot from which it might go.

A building that somebody has pushed along, and that stands as it stood, is finished where it is now: the drawing goes with it. Only when no hand can finish it there is it taken down and built where it was to be.

What an arm was in front of (`Duo.unseen`) is taken over from before, and for a block just set down that is the hand's own word. So nothing is laid on such a one before somebody has seen it: the next hand looks when it has its block and is about to carry it there. And an arm that is touched on its way home tries once more; if it can't come home, the report says so.

Later, when this works: both hands at once. Two carries that don't need the same air can fly together; `Job.ends`, `Gate` and `together.gates` are there for it. The search then counts the time when the last hand is done instead of the sum.

---

## 10. Doubts

Ordered by how much they can hurt.

**1. Why did the right hand come down short? Probably three zeros, two degrees each.**
On the desk all of this was measured on, the right hand put everything down about a centimetre too near, and five programs made up for it with five different numbers. This is the reason why `calibrate.hand` looks five times at one block.

- Only the right arm did it: 25 landings ended 10.8 mm short (scatter 1.5); 75 of the left arm's, with the same code, the same camera and the same kind of fingers, ended 1.5 mm too far out (scatter 1.7).
- The only calibration the right arm had had were six touches of the desk. They fix the height and nothing else. Adding -26, +28 and +22 counts to what its lift, elbow and wrist read, about 2 degrees each, still satisfies all six touches to 1.7 mm, and it explains the 25 landings to 1.5 mm. The same change predicts 10 mm short in the air, 9 at a catch and 10 at the top of a tower, which is what the other numbers had been made for.
- It also puts the right elbow's stops where the left one's are: -100.6 and 88.0 degrees against -100.7 and 88.7, as it should be with the same printed parts.
- A single set of numbers reproduces all five within 3 mm: 8 mm too short, turned by 2.5 degrees, the foot 3 mm from where it was typed in. That is four unknowns for six numbers, two of the three spots read off a picture by eye, so it is a strong hint and no proof.

**2. The camera may hang crooked, and its height is in dispute.**
On the map of that desk the far and near edges are 0.5 degrees out of parallel, and the corners are off square by 0.2 to 0.7 degrees. A camera looking straight down can't do that; one that hangs about a degree crooked can. At the right-hand end of the desk that may be 2 to 3 mm. The lens itself draws straight lines straight, to about 1 pixel in 900. As to height: a marker on the claw gave 1207 mm, the visible sides of 47 resting blocks gave 1211, and fitting a drawn arm over the picture about 1376. The first two don't depend on each other and agree, so 1207 is most likely right. It matters for what stands high: 170 mm of error moves something 108 mm up by 4 to 5 mm at the edge of the picture. *A tape measure from the lens to the desk settles it in a minute.*

**3. Slow pushes straight outward aren't felt,** at any setting of the reflex. And with the reflex on for both arms on every leg there may be false alarms, mostly at speeds the joints can't follow; with measured speeds those should go.

**4. An elbow that can't get home.** Folded up means 87.2 degrees at the elbow, and one arm's stop came 1.7 degrees before that. Its motor pushed against it at every fold. So each arm's home is brought inside its own range.

**5. "Caught" has been said twice when it wasn't so.** With a 15 mm log one pair of jaws reads about 1696 and on nothing 1630; the other one about 1724 and 1685 to 1699. There only 25 counts (about 4 mm of width) lie between something and nothing, so `calibrate jaws` measures "empty" at the squeeze that is really used, for each arm.

**6. Could one arm turn a log from flat to edge by itself?** Today only the pass does it. By geometry, checked with the full shape of the hand and the left arm's joint ranges (the right arm's are much the same, with more roll):

- *By standing it on its end, yes.* Gripped near its end and the claw brought level, a log stands up; gripped again from a quarter round and laid down, it lies on its other side. Needs a free strip of desk 265 to 330 mm from the arm, two grips, perhaps 12 to 16 s. Standing up has been done for real, several times, with the 30 x 30 x 60 mm block (8 s for the turn, 24 to 29 with looks). A log on its end is 15 mm deep and 75 high: it falls over at 11 degrees, that block at 27.
- *Straight over, only onto something 35 to 40 mm high.* With the claw level one jaw is under the log, and the thumb, opened to let go, hangs 31 mm below it. The finger is thinner, but having it underneath is out of reach by 12 to 15 degrees of roll on both arms.
- *From edge to flat* it may be enough to set it down leaning 35 degrees or more and let go. Not tried.

Until somebody has shown it in the simulator the pass stays the only way, and a log in a corner that only one hand reaches can't be turned.

**7. The physics is too kind.** It never showed the thin block shooting out of the jaws, it slid a log evenly where the real one pivoted, and it knew nothing of a loose screw. A show that passes in the simulator is ready to be tried, not ready.

**8. The eyes for wood are the weakest part.** In a dim corner they see two edges of four. Everything in section 9 stands on them.

---

## 11. By the clock

| Job | Old | Of that, arm moving | Aim |
|---|---|---|---|
| one log or block from here to there | 10.0 s from log to log | 4.7 s median, 4.2 best | 5.5 s from log to log |
| log off a tower, across, standing | 8.1 and 8.3 s, and 10.6 s of thinking before | | 6.5 s and 1 s |
| pass from the desk | 9.2 s | | 7 s |
| house of seven logs | 70 to 72 s | | 45 s |
| jenga: "I have it" after the push | 9 s, and 9 s of thinking before; 18 s until both are home | | 6 s and 1 s |
| putting the jenga tower back | 36 s | | 22 s |
| six blocks out of the wheel and home | 331 s | | 150 s |
| a fallen tower taken apart | 15.7 min | 61 s | 60 s |
| handshake, fist bump, dance | 17, 9, 25 s | | no slower |
| landing | 1.6 to 1.9 mm typical, 9 of 10 under 4.8 | | the same with either hand |

Old numbers from logs of real runs. Count from the command to the last move, not only the time the arm moves: that is what somebody watching sees.
