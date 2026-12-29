"""Check station files and test windows against the benchmark configuration."""

import csv
import hashlib
import json
from pathlib import Path
import re

from australia import records, source_paths
from baselines.config import catalog, load_config

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "baselines"


def rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_benchmark_input_checksums():
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    checksums = {ROOT / row["file"]: row["sha256"] for row in assets}
    paths = {source_paths(r)[k] for r in records() for k in ("origins", "station")}
    assert len(paths) == 47
    for path in paths:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == checksums[path]


def test_station_manifests_have_no_machine_roots():
    files = list((BASE / "manifests").glob("*/*.csv"))
    assert len(files) == 22
    assert {p.parent.name for p in files} == {"1h", "15min"}
    for path in files:
        data = rows(path)
        assert len(data) == 1 and "source_root" not in data[0]
        assert data[0]["station_dir"].split("__", 1)[1] == path.stem
        assert data[0]["granularity"] == path.parent.name
        assert data[0]["region"] == "Australia"
        for value in data[0].values():
            assert not value.startswith("/")
            assert not re.match(r"^[A-Za-z]:[\\/]", value)


def test_station_test_windows():
    native = [r for r in records() if r["resolution"] == "15min"]
    assert len(native) == 22
    total = 0
    for record in native:
        path = source_paths(record)["origins"]
        data = rows(path)
        assert len(data) == record["windows"]
        starts = [r["future_start_time"] for r in data]
        assert starts == sorted(set(starts))
        total += len(data)
        for row in data:
            assert row["station_dir"] == record["station_dir"]
            assert row["resolution"] == "15min"
            assert path.parent.name == f"15min_C{row['seq_len']}_H{row['pred_len']}"
            assert row["split"] == "test"
    assert total == 52964


def test_all_job_csv_references_exist_and_are_shared():
    references = set()
    jobs = catalog()
    assert len(jobs) == 2500
    for job in jobs:
        config = load_config(job)
        assert "baselines/artifacts/" not in json.dumps(config)
        for option in ("--manifest_path", "--eval_origin_manifest"):
            for name in config["options"].get(option, []):
                name = name.removeprefix("{PACKAGE}/")
                target = ROOT / name
                assert target.is_file()
                references.add(name)
        if config.get("reference_eval_origins"):
            assert (ROOT / config["reference_eval_origins"]).is_file()
    expected = {
        p.relative_to(ROOT).as_posix()
        for folder in ("manifests", "eval_windows")
        for p in (BASE / folder).glob("*/*.csv")
    }
    assert len(expected) == 44
    assert references == expected
