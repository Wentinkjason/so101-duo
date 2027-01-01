"""One folder a job: what was asked, what the joints did, and a few pictures. Enough to find out afterwards why something went
wrong, and to measure the arms from what they do anyway (calibrate.lag reads these).

    runs/20261231-184410-tidy/
        job.json     what was asked, every move with its time and where it landed, how it ended
        ticks.npz    one row a tick: time, then for each arm plan (5), goal (6), reading (6), and how fast time ran
        look-03.jpg  the picture each look was made from

In a row the joints are in rad from the URDF's zero and the jaws in raw counts; motion.columns says which number stands where.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np

COLUMNS = 37
"""numbers in a row"""


class Record:
    """Collects one job in memory; writes when it ends, and also when it ends badly."""

    def __init__(self, runs: Path, job: str) -> None:
        """`job` = what was asked, in a word or two. Nothing is written yet."""
        name = f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^a-z0-9]+', '-', job.lower()).strip('-')[:40] or 'job'}"
        folders = [Path(runs) / name, *(Path(runs) / f"{name}-{n}" for n in range(2, 100))]
        self.folder = next(folder for folder in folders if not folder.exists())
        self.job, self.began = job, time.time()
        self._ticks: list[np.ndarray] = []
        self._notes: list[dict[str, Any]] = []
        self._pictures: list[tuple[str, bytes]] = []
        self._closed = False

    def tick(self, row: np.ndarray) -> None:
        """Called by the loop. Must cost next to nothing."""
        self._ticks.append(row)

    def note(self, what: str, **facts: Any) -> None:
        """One line for job.json."""
        self._notes.append({"at": round(time.time() - self.began, 2), "what": what, **{k: _plain(v) for k, v in facts.items()}})

    def picture(self, name: str, frame: np.ndarray) -> None:
        """A picture to keep, blue green red. `name` such as "look-03". It is packed at once: a job may have a hundred of them."""
        self._pictures.append((f"{name}.jpg", _packed(frame, ".jpg")))

    def close(self, how: str) -> Path:
        """Write it all down. -> the folder"""
        if self._closed:
            return self.folder
        self.folder.mkdir(parents=True, exist_ok=True)
        job = {"job": self.job, "began": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.began)),
               "seconds": round(time.time() - self.began, 2), "how": how, "ticks": len(self._ticks), "notes": self._notes}
        (self.folder / "job.json").write_text(json.dumps(job, indent=1, ensure_ascii=False), encoding="utf-8")
        np.savez_compressed(self.folder / "ticks.npz", ticks=np.array(self._ticks, float).reshape(-1, COLUMNS))
        for name, packed in self._pictures:
            (self.folder / name).write_bytes(packed)
        self._closed = True
        return self.folder

    def __enter__(self) -> Record:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: object) -> None:
        """A job that ends badly is the one somebody will want to read."""
        self.close("done" if error is None else f"{type(error).__name__}: {error}")


def save_picture(path: str | Path, picture: np.ndarray) -> None:
    """Blue green red, as jpg or png by its name. OpenCV itself can't write to a path with letters from outside plain English in it, and
    doesn't even say so. Raises OSError."""
    Path(path).write_bytes(_packed(picture, Path(path).suffix))


def _packed(picture: np.ndarray, like: str) -> bytes:
    """As the inside of a file that ends like this, .jpg or .png."""
    import cv2      # here and not above: the loop's own process has no use for it

    made, data = cv2.imencode(like, picture, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not made:
        raise OSError(f"this can't be made into a {like} picture")
    return data.tobytes()


def read(folder: str | Path) -> tuple[Mapping[str, Any], np.ndarray]:
    """(job.json, the ticks) of one job."""
    folder = Path(folder)
    with np.load(folder / "ticks.npz") as stored:
        return json.loads((folder / "job.json").read_text(encoding="utf-8")), stored["ticks"]


def _plain(value: Any) -> Any:
    """Anything the package works with, as json has it: arrays as lists, a Thing or a Place as its fields."""
    if is_dataclass(value) and not isinstance(value, type):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.round(5).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_plain(v) for v in value]
    if isinstance(value, float):
        return round(value, 5)
    return value if isinstance(value, (str, int, bool, type(None))) else str(value)
