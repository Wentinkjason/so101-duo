"""duo: two small SO-101 arms, one camera over the desk, and no neural network in the loop.

Everything is measured in millimetres, radians and seconds. One frame is used everywhere (docs/DESIGN.md draws it):

    x   to the right, as the arms look out over the desk
    y   up, 0 on the desk top
    z   toward the arms; farther away is more negative
    yaw turns from +x toward +z: clockwise, seen from above

Start with `duo.duo.Duo` (both hands), `duo.hand.Hand` (one hand) and `duo.build.build` (any drawing, built by itself).
"""

__version__ = "0.1.0.dev0"
