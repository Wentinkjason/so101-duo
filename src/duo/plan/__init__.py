"""Thinking, no moving: nothing in this folder touches a servo or a camera. The same question gets the same answer, unless the
computer is so busy that `arrange` runs out of time before it has looked at as many desks as it wants to.

    room        how much air is there between a hand and the desk, or between the two arms
    routes      from one pose to another without touching anything
    ends        how a claw comes down round a block, and how the fingers get out from round it again
    together    two rides at once: which may go when
    handover    where in the air a block changes hands
    moves       the things a hand can do to a block: carry, hook, shove, park, pass across
    order       which of them, one after the other, until the desk looks like the drawing

`from duo.plan import arrange, route` is all that most callers need.
"""
from __future__ import annotations

from duo.plan.moves import Move
from duo.plan.order import Plan, arrange
from duo.plan.routes import Way, route

__all__ = ["Move", "Plan", "Way", "arrange", "route"]
