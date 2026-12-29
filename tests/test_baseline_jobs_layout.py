"""Check baseline configurations, launch commands and benchmark coverage."""

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import pytest

from baselines import run as launcher

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "baselines"


def test_configurations_with_readable_model_ids():
    jobs = launcher.catalog()
    assert len(jobs) == 2500
    paths = {launcher.run_directory(job, BASE) for job in jobs}
    assert len(paths) == len(jobs)
    for job in jobs:
        path = launcher.run_directory(job, BASE)
        assert path.relative_to(BASE).parts == (
            job["variant"],
            job["task"],
            job["station_dir"].split("__", 1)[1],
            f"seed{job['seed']}",
        )
        config = launcher.load_config(job)
        assert config["options"]["--model_id"] == [f"{job['station']}__{job['variant']}"]
        assert config["options"]["--station_dir_filter"] == [job["station_dir"]]
        assert config["options"].get("--seed", ["2021"]) == [str(job["seed"])]


def test_training_and_audit_arguments_with_readable_model_ids(monkeypatch):
    # Use fixed relative paths so the digest is independent of the checkout.
    monkeypatch.setattr(launcher, "PACKAGE", Path("package"))
    actual = hashlib.sha256()
    for job in launcher.catalog():
        out = launcher.run_directory(job, Path("results"))
        for workers in (None, 0):
            _, args = launcher.command_for(job, out, workers)
            row = [job["id"], out.as_posix(), [a.replace("\\", "/") for a in args]]
            actual.update(json.dumps(row).encode())
    assert actual.hexdigest() == "665497cccd4994c3c37a1e9385f20e4b2e67a15745f3a78d473d16a84ae1d11e"


def test_reference_scores_use_seeds_covering_all_stations():
    with (ROOT / "results/baselines.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    coverage = defaultdict(lambda: defaultdict(set))
    for job in launcher.catalog():
        coverage[job["variant"], job["task"]][job["seed"]].add(job["station"])
    assert len(rows) == len(coverage) == 80
    assert {(row["variant"], row["task"]) for row in rows} == set(coverage)
    for row in rows:
        counts = coverage[row["variant"], row["task"]]
        seeds = sorted(s for s, stations in counts.items() if len(stations) == 11)
        assert int(row["stations"]) == 11
        assert int(row["n_seeds"]) == len(seeds)
        assert row["included_seeds"] == ";".join(map(str, seeds))
        for key in ("R2", "MAE", "RMSE", "CRPS", "AQL"):
            assert math.isfinite(float(row[key]))
            std = row[key + "_std"]
            if len(seeds) > 1:
                assert math.isfinite(float(std)) and float(std) >= 0
            else:
                assert std == ""


@pytest.mark.parametrize(
    "change",
    [
        {"station": "../bad"},
        {"task": "/bad"},
        {"variant": ".."},
        {"data_root": "../bad"},
        {"id": "unknown"},
        {"seed": 9999},
    ],
)
def test_bad_configuration_paths_and_metadata_fail_closed(change):
    job = {**launcher.catalog()[0], **change}
    with pytest.raises(ValueError, match="Catalog/config mismatch"):
        launcher.run_directory(job, BASE)
    with pytest.raises(ValueError, match="Catalog/config mismatch"):
        launcher.load_config(job)


def test_show_config_without_training(monkeypatch, capsys):
    args = [
        "run.py",
        "--model",
        "PatchTST",
        "--mode",
        "feature_concat",
        "--task",
        "1h_dayahead_24h",
        "--station",
        "Bannerton",
        "--show-config",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--seed", "2023"])
    launcher.main()
    config = json.loads(capsys.readouterr().out)
    assert config["id"] == "beea7001f1ea9e47"
    assert config["options"]["--model_id"] == ["Bannerton_Solar_Park__PatchTST_FC"]
    assert config["options"]["--seed"] == ["2023"]
    assert config["options"]["--base_model_name"] == ["PatchTST"]
    assert config["protocol"] == "protocol_02"
    for extra in ("--all-seeds", "--execute", "--audit"):
        monkeypatch.setattr(sys, "argv", args + [extra])
        with pytest.raises(SystemExit) as error:
            launcher.main()
        assert error.value.code == 2


def test_dry_run_does_not_launch(monkeypatch, capsys):
    job = launcher.catalog()[0]
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--id", job["id"], "--seed", str(job["seed"])]
    )
    monkeypatch.setattr(
        launcher.subprocess,
        "run",
        lambda *a, **k: pytest.fail("dry-run launched a process"),
    )
    launcher.main()
    output = capsys.readouterr().out
    assert job["id"] in output and job["variant"] in output
    assert "1 job. No process launched." in output


@pytest.mark.parametrize("mode", ["--audit", "--execute"])
def test_new_run_directories_are_readable(monkeypatch, tmp_path, mode):
    job = launcher.catalog()[0]
    output = tmp_path / "results"
    calls = []
    monkeypatch.setattr(launcher, "PACKAGE", tmp_path)
    monkeypatch.setattr(launcher, "ipc_directory", lambda: tmp_path)
    monkeypatch.setattr(
        launcher, "materialize_engine", lambda protocol, out: out / "engine"
    )
    monkeypatch.setattr(
        launcher.subprocess, "run", lambda *a, **k: calls.append((a, k))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--id",
            job["id"],
            "--seed",
            str(job["seed"]),
            mode,
            "--output",
            str(output),
        ],
    )
    launcher.main()
    run = launcher.run_directory(job, output)
    launch = json.loads((run / "launch.json").read_text())
    assert launch["job"] == job and (run / "train.log").is_file()
    assert not (output / job["id"]).exists()
    assert len(calls) == (1 if mode == "--audit" else 2)
    assert calls[0][1]["env"]["PVFM_RESULTS_ROOT"] == str(run / "results")
