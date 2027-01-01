"""What the tests of the eyes share: one desk (docs/duo.example.toml, with the measured numbers of one real desk beside it)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from duo.config import Config, load

ROOT = Path(__file__).parents[2]


@pytest.fixture(scope="session")
def config(tmp_path_factory: pytest.TempPathFactory) -> Config:
    """Read from a folder of its own, so that whatever a test writes stays out of the repository."""
    folder = tmp_path_factory.mktemp("desk")
    shutil.copy(ROOT / "docs" / "duo.example.toml", folder / "duo.toml")
    shutil.copy(ROOT / "tests" / "body" / "desk" / "duo.measured.toml", folder)
    return load(folder / "duo.toml")
