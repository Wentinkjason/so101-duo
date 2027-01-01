"""The same code without the arms: both of them, the desk and the blocks in MuJoCo, on a clock that only moves when asked.

Everything above the bus runs unchanged. What is swapped: bus.Bus for sim.bus.SimBus, the camera for sim.eyes, and the loop is
ticked by whoever waits instead of by its own process. The same desk, the same calls and the same seed give the same run, to the
last digit.
"""
