# so101-duo

Two small SO-101 robot arms and one camera over the desk build with wooden blocks by themselves: they tidy up, stand a tower or a log cabin, pass a log from one hand to the other in the air, and push a log out of a tower while the other hand catches it. No job wants a pixel, an angle or a coordinate from you.

![One hand pushes a log out of a tower, the other one catches it](docs/media/jenga.gif)

*Two real arms. This film was flown by the older program that this one replaces, not by this one.*

**How far it is.** It is new. Whole jobs run in the simulator, physics included, and that is where nearly everything below has been shown. The real arms have flown single rides and touches with it, and not yet all of the jobs. Measure your desk, begin with an empty one, and stay beside it.

> **When a hand is caught in a claw, pull the arms' power plug.** No program can do that for you. `duo stop` or Ctrl-C makes both arms hold still where they are, with the motors on. They don't let go, because an arm that lets go falls.

## Try it without any arms

```
git clone https://github.com/Wentinkjason/so101-duo
cd so101-duo
pip install -e .
duo tower --sim
```

The first start compiles a few things and takes a minute. What the desk looks like afterwards is in `runs/sim.png`. `duo tidy --sim`, `duo house --sim`, `duo pass --sim` and `duo jenga --sim` work the same way. `--sim` opens no port and no camera, and it never touches a number of your real arms: all it writes goes into `runs/sim`.

## From two new arms to the first tower

You need two SO-101 arms on one servo board (servo numbers 1 to 6 for the left one, 7 to 12 for the right one, as seen from behind them), a camera that looks straight down on the desk, and some blocks. The example has logs of 75 x 25 x 15 mm and a few cubes with printed markers (ArUco 4x4). `hand` needs one small cube with a marker on top.

1. `duo new` writes a `duo.toml` and says what to put into it: camera, desk, blocks. A tape measure is good enough. `duo look` shows what the camera sees.
2. `duo calibrate` says which measurement is next and what has to be on the desk for it. Do that, and ask again, until it says nothing more:

   | | What happens | How often |
   |---|---|---|
   | `duo calibrate limits` | you move each arm by hand, limp, from stop to stop, and fold it up. No camera needed | once an arm |
   | `duo calibrate camera` | one look at a dozen blocks | when the camera or the desk was moved |
   | `duo calibrate hand` | an arm carries a small cube about, and the camera checks where it really is | when a screw came loose, and weekly |
   | `duo calibrate touch` | only soft touches on the desk: is the height still right? | when in doubt |
   | `duo calibrate jaws` | the jaws close on blocks of known width | once an arm |
   | `duo calibrate lag` | a tour high over the desk: how fast can this arm really go? | when something got stiffer |
   | `duo calibrate meet` | nothing moves; it works out where both hands can hold a log | when an arm was moved |

3. `duo tower --dry` says what would be done and draws it, and nothing moves. `duo tower` does it.

What you typed stays in `duo.toml`, what was measured goes into `duo.measured.toml` beside it. `duo config` prints every number, where it came from and how old it is.

## Commands

| | |
|---|---|
| `duo look` | what is on the desk, with a picture of it |
| `duo tidy`, `tower`, `house` | build it |
| `duo jenga` | push a log out, catch it, put it back |
| `duo pass` | a log from one hand to the other |
| `duo home` | fold both arms up, from wherever they are. `--blind` when the camera is broken and you have seen for yourself that nobody reaches in |
| `duo stop` | stop now; both arms hold still |
| `duo calibrate`, `config`, `ports`, `runs`, `serve` | `duo --help` has the rest |

A command ends with 0 when the job is done, 1 when it isn't (the last line says why), 2 when it didn't start, 3 when it was stopped.

## How it works

It looks, makes a plan for the whole desk, does one move, looks again, and thinks anew when something isn't as it should be. A tower or a house is only a list of places. Ways are checked against every block, the desk and the other arm before anything moves, and a joint that is held back stops both arms.

It is geometry and search, and there is no neural network in it. But it isn't free of training: the weights by which the eyes tell a wooden log from its shadow were fitted to labelled pictures of one desk, with its light and its wood. On dark wood or under other lamps they may see less.

What it doesn't see or can't do: a log that stands on its end isn't found. What it has no name for, a cup or a telephone, it goes round, but it guesses how high that is, and something thin like a cable it doesn't see: so better leave none within reach. A hand over the desk is noticed when it moves. One that lies still is most likely gone round like a cup when there is good light, and may be missed under one dim lamp. The arms are light and mostly plastic, but they do bump.

[docs/DESIGN.md](docs/DESIGN.md) has every module, what it promises and what was measured for it.

## Tests

```
pip install -e .[dev]
pytest tests/body tests/arrange
pytest tests/eyes tests/hands
```

None of them needs an arm or a camera, and none opens a port.

## Licence

Apache-2.0. The model of the arm is by TheRobotStudio, the servo registers are from LeRobot: see [NOTICE](NOTICE).
