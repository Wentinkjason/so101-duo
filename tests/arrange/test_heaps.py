"""Two hundred random heaps: for every one a plan in time, or an honest "can't, because". Each plan is then done on paper by somebody who
doesn't know how it was made (replay.py)."""
from __future__ import annotations

import multiprocessing
import tempfile
import time
from pathlib import Path

from duo.errors import NoWay
from duo.plan import order
from duo.plan.order import arrange
from duo.shows import house, jenga, tower

from .conftest import read_config
from .desks import heaps, row, shelf
from .replay import NotPossible, replay

WORKERS = 4
THINK, DESKS = 2.0, 75
"""seconds for each at the most; and how many desks it looks at, which takes about 0.4 s on a computer that has nothing else to do. Without
that limit the number of heaps it solves would say more about how busy the computer is than about the planner"""


def solve(part: int) -> list[dict]:
    """Every fourth heap, in a process of its own."""
    config = read_config(Path(tempfile.mkdtemp()))
    order.DESKS_A_SECOND = DESKS / THINK
    arrange(row(2, 8), shelf(2), config)          # whatever has to be compiled is compiled before the clock runs
    found = []
    for seed, how, desk in heaps()[part::WORKERS]:
        few = len(desk.things) < 7                # a house and a jenga tower take seven
        draw = tower.crosswise if few else (jenga.drawing, house.drawing, tower.crosswise)[seed % 3]
        result = {"seed": seed, "how": how, "logs": len(desk.things), "wrong": ""}
        try:
            goal = draw(desk, config)
        except NoWay as no:
            found.append({**result, "plan": None, "why": str(no), "took": 0.0})
            continue
        began = time.perf_counter()
        plan = arrange(desk, goal, config, think=THINK)
        result.update(plan=plan.whole, why=plan.stuck, took=time.perf_counter() - began, moves=len(plan.moves), seconds=plan.seconds)
        try:
            result["checked"] = replay(desk, plan.moves, config)[1]
        except NotPossible as wrong:
            result["wrong"] = str(wrong)
        found.append(result)
    return found


def test_two_hundred_heaps():
    with multiprocessing.get_context("spawn").Pool(WORKERS) as pool:
        found = [r for part in pool.map(solve, range(WORKERS)) for r in part]
    assert len(found) == 200
    wrong = [f"heap {r['seed']}: {r['wrong']}" for r in found if r["wrong"]]
    assert not wrong, "\n".join(wrong)
    late = [r["seed"] for r in found if r["took"] > THINK + 0.3]
    assert not late, f"these took longer than 2 s: {late}"
    assert all(r["plan"] or r["why"] for r in found), "a heap it can't solve, and it doesn't say why"
    solved = [r for r in found if r["plan"]]
    lacking = [r for r in found if r["plan"] is None or not r["plan"] and r["why"].startswith("nobody can fill")]
    print(f"\n{len(solved)} solved, {len(lacking)} without enough logs in reach, {200 - len(solved) - len(lacking)} knots it can't undo; "
          f"on average {sum(r['took'] for r in found) / 200:.2f} s of thinking, {sum(r['moves'] for r in solved) / len(solved):.1f} moves, "
          f"{sum(r['seconds'] for r in solved) / len(solved):.0f} s of arm time")
    assert len(solved) >= 0.7 * (200 - len(lacking))
