"""The eyes for bare logs, on real pictures somebody has labelled by eye."""
from __future__ import annotations

import json
from dataclasses import replace
from math import degrees, hypot
from pathlib import Path

import cv2
import numpy as np
import pytest

from duo.eyes import _wood_look, wood
from duo.eyes.camera import CameraMap
from duo.world import Thing

from .wood_labels import LAMPS, LOG, Marks, Picture, apart, in_picture, match, pictures

OPEN_DESK = "1231_171353.jpg"
PILE = "1231_162057.jpg"


@pytest.fixture(scope="module")
def tuning() -> dict[str, Picture]:
    return {p.file: p for p in pictures("tune")}


@pytest.mark.parametrize("half", ["tune", "held"])
def test_it_finds_the_logs_of_real_pictures_without_a_hint(half: str) -> None:
    """The limits are a little below what it reached when this was written: 98.2 % of the fully visible logs found and 0.18 invented a
    picture on the half its numbers were set on, 95.1 % and 0.17 on the other. Whoever comes out lower has made it worse.

    Heights: 80 and 79 % right; 4.7 and 5.8 % told lower than they are, and most of those lean against others, so that one end lies as
    high as they are told to. Too high is a way round, too low is a collision, so the limit for that is the strict one."""
    marks = Marks()
    for p in pictures(half):
        marks.add(p, wood.find(p.image, p.where, lamps=LAMPS))
    print(marks)
    assert marks.found >= 0.93 * marks.full
    assert marks.wrong_face <= 0.02 * marks.found
    assert len(marks.invented) <= 0.4 * marks.pictures
    assert np.median(marks.off_flat) < 1.0 and np.median(marks.turned) < 1.0
    assert np.percentile(marks.off_flat, 95) < 4 and np.percentile(marks.turned, 95) < 4
    higher = np.array([told - true for told, true, sure in marks.feet if sure])
    assert (higher < -8).mean() < 0.07 and (np.abs(higher) <= 8).mean() > 0.75


def test_a_tower_is_told_on_the_high_side_and_how_far(tuning: dict[str, Picture]) -> None:
    """What is said to lie 40 mm up or more is told 14 to 19 mm too high, a layer or two, on purpose: no hand runs into it. Where it lies most likely is
    told as well, and that is right twice as often and off to neither side; and it lies lower than the least in one of ten at the most."""
    off, likely, under = [], [], 0
    for p in (*tuning.values(), *pictures("held")):
        seen = [s for s in wood.seen(p.image, p.where, lamps=LAMPS) if s.between]
        pairs = match([in_picture(p.where, s.thing) for s in seen], p.labels)
        for s, true in ((seen[i], p.labels[j].thing.foot) for j, i in pairs.items() if p.labels[j].full and p.labels[j].foot_sure):
            if s.thing.foot >= 40:
                off.append(s.thing.foot - true)
                likely.append(s.between[0] - true)
                under += true < s.between[1] - 1
    off, likely = np.array(off), np.array(likely)
    assert len(off) > 60 and np.mean(off) > 12 and off.min() > -8
    assert abs(np.mean(likely)) < 4 and (np.abs(likely) < 8).mean() > 1.5 * (np.abs(off) < 8).mean()
    assert under <= 0.12 * len(off)


def test_the_same_picture_gives_the_same_answer(tuning: dict[str, Picture]) -> None:
    p, other = tuning[PILE], tuning[OPEN_DESK]
    first = wood.seen(p.image, p.where)
    wood.seen(other.image, other.where)
    assert wood.seen(p.image, p.where) == first


@pytest.mark.parametrize("times", [0.7, 1.5])
def test_a_picture_of_another_size_gives_the_same_logs(tuning: dict[str, Picture], times: float) -> None:
    """The same places in the picture. How high a far tower is, and with it where it stands, can come out one layer different."""
    p = tuning[OPEN_DESK]
    large = cv2.resize(p.image, None, fx=times, fy=times, interpolation=cv2.INTER_CUBIC)
    back = np.array([[1 / times, 0, 0.5 / times - 0.5], [0, 1 / times, 0.5 / times - 0.5], [0, 0, 1]])
    h = (p.where._down @ back).ravel()
    where = CameraMap({"h": h[:8] / h[8], "height": p.where.height, "below": (p.where.below + 0.5) * times - 0.5})
    firm = [in_picture(p.where, t) for t in wood.find(p.image, p.where) if t.sure > 0.9]
    other = [in_picture(p.where, t) for t in wood.find(large, where)]
    assert len(firm) > 5
    assert all(any(hypot(a[0] - b[0], a[1] - b[1]) < 2 and degrees(apart(a[2], b[2])) < 2.5 and a[3] == b[3] for b in other) for a in firm)


def test_only_the_searched_part_is_looked_at(tuning: dict[str, Picture]) -> None:
    p = tuning[OPEN_DESK]
    right = (500, 0, p.image.shape[1], p.image.shape[0])
    found = wood.find(p.image, p.where, search=right)
    assert found and all(in_picture(p.where, t)[0] > 490 for t in found)
    whole = [in_picture(p.where, t) for t in wood.find(p.image, p.where) if in_picture(p.where, t)[0] > 600 and t.sure > 0.9]
    assert whole and all(any(hypot(a[0] - b[0], a[1] - b[1]) < 1 for b in [in_picture(p.where, t) for t in found]) for a in whole)


def test_nothing_is_found_behind_an_arm(tuning: dict[str, Picture]) -> None:
    p = tuning[OPEN_DESK]
    arm = np.zeros(p.image.shape[:2], bool)
    arm[:, :400] = True
    found = wood.find(p.image, p.where, hidden=arm)
    assert found and all(in_picture(p.where, t)[0] > 400 - 15 for t in found)


def test_one_log_whose_place_is_roughly_known_is_found_without_a_search(tuning: dict[str, Picture]) -> None:
    p = tuning[OPEN_DESK]
    logs = [label.thing for label in p.labels if label.full and label.thing.foot == 0]
    for log in logs:
        found, edges = wood.refine(p.image, p.where, replace(log, x=log.x + 4, z=log.z - 3, yaw=log.yaw + 0.07), LOG)
        assert hypot(found.x - log.x, found.z - log.z) < 2.5 and np.degrees(apart(found.yaw, log.yaw)) < 2.5 and edges >= 3, (log, found)
    nobody = replace(logs[0], x=-60.0, z=-330.0)
    assert wood.refine([p.image] * 2, p.where, nobody, LOG)[1] < 3


def test_logs_keep_their_names(tuning: dict[str, Picture]) -> None:
    p = tuning[OPEN_DESK]
    first = wood.find(p.image, p.where)
    renamed = [replace(t, name=f"log {i + 40}") for i, t in enumerate(first)]
    again = wood.find(p.image, p.where, known=renamed[:-1])
    names = {t.name for t in again}
    assert {t.name for t in renamed[:-1]} <= names and len(names) == len(again) == len(first)
    assert renamed[-1].name not in names


def test_a_known_log_that_only_peeks_out_still_carries_those_above_it(tuning: dict[str, Picture]) -> None:
    """In this pile two thirds of the lowest log are hidden. From the picture alone nobody can tell what is under the next one, if nobody
    knows where the lamps are, so that one is told higher than it lies. Whoever saw the lowest before knows better. But it has to be there:
    not when somebody took it away, or remembers it wrong."""
    p = tuning[PILE]
    lowest = replace(next(label.thing for label in p.labels if label.thing.name == "RG"), name="log 99")

    def look(*known: Thing) -> tuple[dict[str, float], set[str]]:
        found = wood.find(p.image, p.where, known=known)
        pairs = match([in_picture(p.where, t) for t in found], p.labels)
        return {p.labels[j].thing.name: found[i].foot for j, i in pairs.items()}, {t.name for t in found}

    alone, _ = look()
    told, names = look(lowest)
    assert "log 99" in names and told["RG"] == 0 and told["RF"] == 15 and told["RD"] == 30
    assert alone["RF"] > 15 and all(told[k] == alone[k] for k in ("RA", "RB", "RC"))
    wrong, names = look(replace(lowest, x=lowest.x - 16, z=lowest.z + 9))
    assert "log 99" not in names and wrong == alone


def test_who_lies_on_whom(tuning: dict[str, Picture]) -> None:
    p = tuning[PILE]
    seen = {s.thing.name: s for s in wood.seen(p.image, p.where)}
    pairs = match([in_picture(p.where, s.thing) for s in seen.values()], p.labels)
    name = {list(seen)[i]: p.labels[j].thing.name for j, i in pairs.items()}
    upper = next(s for n, s in seen.items() if name.get(n) == "RD")
    lower = next(s for n, s in seen.items() if name.get(n) == "RF")
    assert upper.rests_on == (lower.thing.name,) and upper.thing.name in lower.carries


def test_a_doubtful_log_says_why(tuning: dict[str, Picture]) -> None:
    doubts = [s for p in tuning.values() for s in wood.seen(p.image, p.where) if s.thing.sure < 0.5]
    assert doubts and all(s.why for s in doubts)


def test_an_empty_desk_has_no_logs() -> None:
    noise = np.random.default_rng(1).normal(0, 2, (500, 800, 3))
    desk = np.clip(np.array([150, 165, 180]) + noise, 0, 255).astype(np.uint8)
    where = CameraMap.hanging_straight(0.9, 0.0, 0.0, 0.0, 400, 250, 1200)
    assert wood.find(desk, where) == []
    with pytest.raises(ValueError, match="too little picture"):
        wood.find(desk[:50], where)
    with pytest.raises(ValueError, match="shaped like"):
        wood.find(desk, where, replace(LOG, size=(75, 75, 15)))


def test_the_command_draws_what_it_finds(tuning: dict[str, Picture], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tuning[PILE]
    numbers = {"h": (p.where._down.ravel()[:8]).tolist(), "height": p.where.height, "below": p.where.below.tolist()}
    (tmp_path / "map.json").write_text(json.dumps(numbers))
    (tmp_path / "map.toml").write_text("[camera]\n" + "".join(f"{k} = {v}\n" for k, v in numbers.items()))
    cv2.imwrite(str(tmp_path / "in.png"), p.image)
    for name in ("map.json", "map.toml"):
        out = tmp_path / f"{name}.jpg"
        assert _wood_look.main(["look", str(tmp_path / "in.png"), str(out), "--map", str(tmp_path / name)]) == 0
        assert cv2.imread(str(out)).shape[1] == 2 * p.image.shape[1]
        assert "log 1" in capsys.readouterr().out
    assert _wood_look.main(["look", str(tmp_path / "nothing.png"), str(tmp_path / "x.jpg"), "--map", str(tmp_path / "map.json")]) == 1


def test_the_map_goes_there_and_back_also_for_a_camera_that_hangs_crooked() -> None:
    where = CameraMap({"h": [0.9, 0.03, -880, -0.028, 0.905, -600, 2e-5, -3e-5], "height": 1207, "below": [939, 525]})
    rng = np.random.default_rng(3)
    uv, y = rng.uniform((700, 200), (1700, 900), (40, 2)), rng.uniform(0, 150, 40)
    assert np.allclose(where.to_pixel(where.to_desk(uv, y), y), uv)
    lens = where.to_desk(where.below[None], 0.0)[0]
    assert np.allclose(where.to_desk(where.below[None], 100.0)[0], lens)
    low, high = where.to_desk(uv, 0.0), where.to_desk(uv, 100.0)          # what is higher lies nearer to the lens's own place
    assert np.allclose((high - lens) / (low - lens), 1 - 100 / 1207)
    down = where.straight_down(low)
    assert np.allclose(np.linalg.norm(down, axis=1), 1) and np.allclose(down[:, [0, 2]] / -down[:, 1:2] * 1207, low - lens)
    assert where.scale(100.0) == pytest.approx(where.scale() * 1207 / 1107, rel=1e-3)
