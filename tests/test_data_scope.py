"""Australian benchmark coverage and asset validation."""

import hashlib
import json
from pathlib import Path
import sys

import pytest

import australia
import evaluate_australia
import verify

ROOT = Path(__file__).resolve().parents[1]


def test_missing_csv_error_is_explicit(tmp_path, monkeypatch):
    row = australia.records("pvfm")[0]
    monkeypatch.setattr(australia, "ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="station CSV assets"):
        australia.load(row)


def test_missing_csvs_fail_before_weights_and_output(tmp_path, monkeypatch):
    row = australia.records("pvfm")[0]
    monkeypatch.setattr(australia, "ROOT", tmp_path)
    monkeypatch.setattr(
        evaluate_australia, "records", lambda *args, **kwargs: [row]
    )

    def forbidden(*args, **kwargs):
        pytest.fail(
            "Missing assets must be rejected before model loading or output creation"
        )

    monkeypatch.setattr(evaluate_australia, "load_model", forbidden)
    monkeypatch.setattr(evaluate_australia, "safe_output", forbidden)
    output = tmp_path / "not-created"
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        evaluate_australia.main()
    assert error.value.code == 2
    assert not output.exists()


def test_assets_manifest_only_lists_distributed_files():
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    for row in assets:
        assert not row["file"].startswith("example_data/")
        if not row["file"].startswith("datasets/australia/"):
            assert (ROOT / row["file"]).is_file(), row["file"]


def test_raw_data_asset_files(raw_data_assets):
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    for row in assets:
        if row["file"].startswith("datasets/australia/"):
            assert (ROOT / row["file"]).is_file(), row["file"]


def test_only_raw_data_can_be_omitted(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    row = dict(
        file="datasets/australia/station.csv",
        bytes=3,
        sha256=hashlib.sha256(b"abc").hexdigest(),
    )
    assert verify.verify_assets([row], allow_missing=True) == ({}, [row["file"]])
    with pytest.raises(FileNotFoundError):
        verify.verify_assets([row])
    with pytest.raises(FileNotFoundError):
        verify.verify_assets([{**row, "file": "checkpoints/pvfm.pt"}], allow_missing=True)
    path = tmp_path / row["file"]
    path.parent.mkdir(parents=True)
    path.write_bytes(b"abc")
    assert verify.verify_assets([row]) == ({row["file"]: row["sha256"]}, [])
    with pytest.raises(ValueError, match="duplicate"):
        verify.verify_assets([row, row])
    with pytest.raises(ValueError, match="Invalid"):
        verify.verify_assets([{**row, "file": "../escape"}], allow_missing=True)
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="Checksum"):
        verify.verify_assets([row], allow_missing=True)


def test_evaluation_covers_australian_stations_for_both_roles():
    expected = set(json.loads((ROOT / "baselines/australia_stations.json").read_text()))
    for role in ("pvfm", "fullshot"):
        rows = australia.records(role)
        tasks = {r["task"] for r in rows}
        assert len(rows) == 55 and len(tasks) == 5
        assert {r["role"] for r in rows} == {role}
        for task in tasks:
            assert {r["station_dir"] for r in rows if r["task"] == task} == expected
