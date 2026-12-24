"""Distinguish optional real-data replay from always-runnable unit checks."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def raw_data_assets():
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    paths = [
        ROOT / row["file"]
        for row in assets
        if row["file"].startswith("datasets/australia/")
    ]
    present = [p.is_file() for p in paths]
    if not any(present):
        pytest.skip("Full-shot raw data bundle is absent from this checkout")
    assert all(present), "Partially installed Australian raw data bundle"
