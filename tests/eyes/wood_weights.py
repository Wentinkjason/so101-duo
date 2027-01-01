"""Sets the weights in duo/eyes/_wood_choose.py from the labelled pictures marked "tune", and prints them ready to be pasted in.

    python tests/eyes/wood_weights.py           set them, and say how good they are on the pictures they were set on
    python tests/eyes/wood_weights.py folds     the same, and how good they are on pictures they have not seen: four times with
                                                another quarter of them kept back

It is a weighted sum and nothing more: what each measurement is worth, found by logistic regression. A weight may only pull the
way it should (`GOOD`, `BAD`), which keeps chance out of it. Only needed again when a measurement or the pictures change.
"""
from __future__ import annotations

import copy
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path[:0] = [str(Path(__file__).parents[2] / "src"), str(Path(__file__).parent)]

from wood_labels import Picture, match, pictures  # noqa: E402

from duo.eyes import wood  # noqa: E402
from duo.eyes._wood_choose import WEIGHTS, Guesses, choose  # noqa: E402

GOOD = {"sides", "weaker side", "ends", "weaker end", "sides as one line", "weaker side as one line", "ends as one line",
        "weaker end as one line", "search", "brighter inside", "wood", "yellow", "yellower", "ends stop at the weaker side",
        "sides stop at the weaker end"}
BAD = {"sides run on", "line across", "uneven", "in shade", "dark all round", "hidden", "spoken for"}
"""measurements that may only speak for a log, and only against one; the others either way"""
START = {"brighter inside": 1, "hidden": -2, "search": 1, "uneven": -1, "line across": -2.5, "wood": 6, "sides": 6, "weaker side": 6, "ends": 6}
MISS = 3.0
"""missing a log is this much worse than inventing one"""
CALM = 0.1
"""the smaller, the less the weights may run away"""
LEVELS = (-2.0, -1.5, -1.0, -0.5, 0.0)


@dataclass
class Case:
    """One picture with its guesses."""

    picture: Picture
    guesses: Guesses
    """untouched: copy before use"""
    log: np.ndarray
    """(n,) the label this guess is right about; -1 = it is wrong; -2 = nearly right, not used"""


def case(picture: Picture) -> Case:
    guesses = wood.measured(picture.image, picture.where)[0]
    log = np.full(len(guesses.boxes), -1)
    for i, (u, v, turn) in enumerate(guesses.boxes):
        for j, label in enumerate(picture.labels):
            off, deg = np.hypot(u - label.u, v - label.v), np.degrees(abs((turn - label.turn + np.pi / 2) % np.pi - np.pi / 2))
            if label.thing.up == ("edge" if guesses.faces[i] < 20 else "flat") and label.thing.up != "end":
                if off < 6 and deg < 7:
                    log[i] = j
                elif off < 12 and deg < 14 and log[i] == -1:
                    log[i] = -2
    return Case(picture, guesses, log)


def examples(cases: Sequence[Case], table: np.ndarray, *, worst: int = 6) -> list[tuple[np.ndarray, np.ndarray]]:
    """Play the choosing through with the right answers, and at every step note the log that is taken next and the wrong guesses
    that would have come nearest to being taken. -> (measurements, 1 or 0) for logs that lie open, and for those under others."""
    rows: list[tuple[int, float, np.ndarray]] = []
    for c in cases:
        g, full, used = copy.deepcopy(c.guesses), [label.full for label in c.picture.labels], set()
        while True:
            score = g.scores(table)
            wrong = np.nonzero((c.log == -1) & (score > -98))[0]
            wrong = wrong[np.argsort(-score[wrong])]
            for under in (False, True):
                rows += [(under, 0.0, g.values[i].copy()) for i in wrong[g.under[wrong] == under][:worst]]
            right = (c.log >= 0) & g.alive & ~np.isin(c.log, list(used))
            if not right.any():
                break
            m = int(np.where(right, score, -999).argmax())
            if full[c.log[m]] or g.under[m]:
                rows.append((g.under[m], 1.0, g.values[m].copy()))
            used.add(int(c.log[m]))
            g.take(m)
    return [(np.array([x for u, _, x in rows if u == under]), np.array([y for u, y, _ in rows if u == under])) for under in (False, True)]


def regress(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """-> one weight a measurement, and what has to be reached."""
    mean, spread, n = x.mean(0), x.std(0) + 1e-6, x.shape[1]
    z, share = (x - mean) / spread, np.where(y > 0, MISS, 1.0)
    bounds = [(0, None) if k in GOOD else (None, 0) if k in BAD else (None, None) for k in WEIGHTS] + [(None, None)]

    def loss(t: np.ndarray) -> tuple[float, np.ndarray]:
        m = z @ t[:n] + t[n]
        miss = share * (1 / (1 + np.exp(-np.clip(m, -40, 40))) - y)
        return (share * (np.logaddexp(0, m) - y * m)).sum() + 0.5 / CALM * (t[:n] ** 2).sum(), np.append(z.T @ miss + t[:n] / CALM, miss.sum())

    t = minimize(loss, np.zeros(n + 1), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500}).x
    w = t[:n] / spread
    return np.append(w, (w * mean).sum() - t[n])


def train(cases: Sequence[Case], rounds: int = 3) -> np.ndarray:
    table = np.array([[*(START.get(k, 0) for k in WEIGHTS), 9.0]] * 2)
    for _ in range(rounds):
        table = np.array([regress(x, y) for x, y in examples(cases, table)])
    return table


def marks(cases: Sequence[Case], table: np.ndarray, levels: Sequence[float] = LEVELS) -> np.ndarray:
    """(levels, 5): fully visible logs found, how many there are, found with the wrong side up, invented, partly hidden ones found."""
    out = np.zeros((len(levels), 5))
    for c in cases:
        g, labels = copy.deepcopy(c.guesses), c.picture.labels
        taken, scores = choose(g, min(levels), table=table)
        places = [(*g.boxes[m], "edge" if g.faces[m] < 20 else "flat") for m in taken]
        for k, level in enumerate(levels):
            n = next((i for i, s in enumerate(scores) if s < level), len(scores))
            pairs = match(places[:n], labels)
            full = [j for j in pairs if labels[j].full]
            out[k] += (len(full), sum(label.full for label in labels), sum(places[pairs[j]][3] != labels[j].thing.up for j in full),
                       n - len(pairs), len(pairs) - len(full))
    return out


def folds(cases: Sequence[Case], parts: int = 4, *, mixed: bool = True) -> np.ndarray:
    """`mixed`: every fourth picture kept back, else a quarter of the evenings in one piece."""
    part = np.arange(len(cases)) % parts if mixed else np.arange(len(cases)) * parts // len(cases)
    return sum(marks([c for c, p in zip(cases, part, strict=True) if p == k], train([c for c, p in zip(cases, part, strict=True) if p != k]))
               for k in range(parts))


def show(title: str, result: np.ndarray, pictures_: int) -> None:
    print(title)
    for level, (found, full, face, invented, partly) in zip(LEVELS, result, strict=True):
        print(f"   from {level:4.1f} up: found {found:.0f} of {full:.0f} ({100 * found / full:.1f} %), wrong side up {face:.0f}, "
              f"invented {invented:.0f} ({invented / pictures_:.2f} a picture), partly hidden ones found {partly:.0f}")


def main() -> None:
    cases = [case(p) for p in pictures("tune")]
    table = train(cases)
    for k, (a, b) in zip(WEIGHTS, table[:, :-1].T, strict=True):
        print(f'    "{k}": ({a:.2f}, {b:.2f}),')
    print(f"NEEDED = ({table[0, -1]:.2f}, {table[1, -1]:.2f})")
    show("on the pictures they were set on", marks(cases, table), len(cases))
    if "folds" in sys.argv:
        show("every fourth picture kept back", folds(cases), len(cases))
        show("a quarter of the evenings kept back", folds(cases, mixed=False), len(cases))


if __name__ == "__main__":
    main()
