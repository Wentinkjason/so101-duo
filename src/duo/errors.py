"""What can go wrong, by name. Every exception carries one sentence a person can read, and says what the arms are doing now."""
from __future__ import annotations


class DuoError(Exception):
    """Anything this package refuses to do or fails at."""


class ConfigError(DuoError):
    """duo.toml lacks a number or says something impossible."""


class PortTaken(DuoError):
    """Another program has the servo board. `pid` is its process number when that is known."""

    def __init__(self, message: str, pid: int | None = None) -> None:
        super().__init__(message)
        self.pid = pid


class ServoError(DuoError):
    """A servo did not answer, or reports a fault."""


class DriverGone(DuoError):
    """The process that flies the arms has ended. The servos hold the last goal they were sent."""


class Stopped(DuoError):
    """Somebody asked for a stop. Both arms hold still, motors on, jaws as they were."""


class NotSafe(DuoError):
    """Nothing has moved: a hand over the desk, no light, or an arm that is not where it has to start from."""


class NotClear(NotSafe):
    """Somebody has a hand over the desk, or nobody could see one: arms that stand still stay where they are."""


class OutOfReach(DuoError):
    """No pose inside the joints' ranges puts the claw there. `short` is how many mm are missing."""

    def __init__(self, message: str, short: float = 0.0) -> None:
        super().__init__(message)
        self.short = short


class NoWay(DuoError):
    """The place can be reached, but not without touching something. `blockers` are the names of what is in the way."""

    def __init__(self, message: str, blockers: frozenset[str] = frozenset()) -> None:
        super().__init__(message)
        self.blockers = blockers


class Bumped(DuoError):
    """An arm met something and stopped there. `arm` and `joint` say which."""

    def __init__(self, message: str, arm: str = "", joint: str = "") -> None:
        super().__init__(message)
        self.arm, self.joint = arm, joint


class Missed(DuoError):
    """The jaws closed on nothing. `in_the_air`: those of the hand that was to take it over; so the other one had it, and it is where it was."""

    def __init__(self, message: str, *, in_the_air: bool = False) -> None:
        super().__init__(message)
        self.in_the_air = in_the_air


class Dropped(DuoError):
    """The jaws held it and then did not any more."""


class NotSeen(DuoError):
    """The camera does not show what was asked for."""
