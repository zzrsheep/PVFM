import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from australia import records, load, model_batch
from evaluate_australia import evaluation_profile
from pvfm.metrics import METRICS, station_metrics
from pvfm.runtime import load_model, model_inputs

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["1h_C24_H6", "1h_C72_H24", "1h_C336_H168", "15min_C64_H16", "15min_C96_H24"]


def test_holdout_checkpoint_and_evaluation_manifest():
    hold = evaluation_profile("australia_holdout")
    allreg = evaluation_profile("all_region")
    assert hold["checkpoint"] == "checkpoints/pvfm_holdout.pt"
    assert hold["manifest"] == allreg["manifest"]
    assert (ROOT / hold["manifest"]).is_file()
    assert hold["checkpoint"] != allreg["checkpoint"]
    assert hold["checkpoint_sha256"] != allreg["checkpoint_sha256"]
    path = ROOT / hold["checkpoint"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hold["checkpoint_sha256"]
    model, cfg = load_model(path)
    assert sum(p.numel() for p in model.parameters()) == 3879252
    assert cfg == json.loads((ROOT / "configs/pvfm_3_9m.json").read_text())


@pytest.mark.parametrize("task", TASKS)
def test_holdout_frozen_manifest_and_model_inputs(task, raw_data_assets):
    rows = records(
        "pvfm", task, manifest=evaluation_profile("australia_holdout")["manifest"]
    )
    assert len(rows) == 11
    assert {r["station_dir"] for r in rows} == set(
        json.loads((ROOT / "baselines/australia_stations.json").read_text())
    )
    for row in rows:
        a = load(row)
        cuts = a["cutoffs"]
        assert len(cuts) == row["windows"]
        assert cuts.min() >= row["C"] and cuts.max() + row["H"] <= len(a["target"])
        inputs = model_inputs(model_batch(row, a, [0, len(cuts) - 1]))
        assert "future_target" not in inputs
        assert inputs["past_target"].shape == (2, row["C"], 1)
        assert inputs["future_covariates"].shape == (2, row["H"], 6)
        assert np.isfinite(inputs["past_target"].numpy()).all()


def test_holdout_averages_weight_stations_equally():
    scores = pd.read_csv(ROOT / "results/pvfm_station.csv")
    table = pd.read_csv(ROOT / "results/pvfm_holdout.csv").set_index("task")
    expected = {(r["task"], r["station_dir"]) for r in records()}
    assert len(scores) == len(expected) == 55
    assert set(zip(scores.task, scores.station_dir)) == expected
    means = scores.groupby("task")[list(METRICS)].mean()
    pd.testing.assert_frame_equal(means, table.sort_index(), atol=1e-12, rtol=0)


def test_csv_holdout_matches_station_scores(raw_data_assets):
    row = records("pvfm", "1h_C24_H6", "Bannerton")[0]
    arrays = load(row)
    model, _ = load_model(ROOT / evaluation_profile("australia_holdout")["checkpoint"])
    torch.set_num_threads(2)
    predictions = []
    with torch.inference_mode():
        for start in range(0, row["windows"], 32):
            indices = np.arange(start, min(start + 32, row["windows"]))
            batch = model_batch(row, arrays, indices)
            predictions.append(model(**model_inputs(batch))[1]["quantiles"].numpy())
    targets = arrays["cutoffs"][:, None] + np.arange(row["H"])
    metrics = station_metrics(
        np.concatenate(predictions), arrays["target"][targets],
        arrays["target_mask"][targets], model.probabilistic_quantiles,
    )
    reference = pd.read_csv(ROOT / "results/pvfm_station.csv")
    expected = reference.loc[
        (reference.task == row["task"]) & (reference.station_dir == row["station_dir"])
    ].iloc[0]
    np.testing.assert_allclose(
        [metrics[name] for name in METRICS], expected[list(METRICS)].to_numpy(dtype=float),
        rtol=0, atol=2e-6,
    )
