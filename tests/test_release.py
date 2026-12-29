import ast
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pvfm.runtime import load_model, model_inputs
from pvfm.metrics import common_q9, station_metrics, station_equal

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def test_release_configs_match_checkpoints():
    configs = ROOT / "configs"
    assert {p.name for p in configs.glob("*.json")} == {
        "evaluation_profiles.json", "pvfm_3_9m.json"
    }
    profiles = json.loads((configs / "evaluation_profiles.json").read_text())
    assert set(profiles) == {"all_region", "australia_holdout"}
    assert {ROOT / p["checkpoint"] for p in profiles.values()} == set(
        (ROOT / "checkpoints").glob("*.pt")
    )


def test_standalone_imports():
    for p in (ROOT / "pvfm").rglob("*.py"):
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    ("foundation", "scripts.", "models.")
                )


@pytest.mark.parametrize(
    "task",
    ["1h_C24_H6", "1h_C72_H24", "1h_C336_H168", "15min_C64_H16", "15min_C96_H24"],
)
def test_synthetic_checkpoint_forward_and_no_label_input(task):
    resolution, context, horizon = task.split("_")
    c, h = int(context[1:]), int(horizon[1:])
    rng = torch.Generator().manual_seed(20260926)
    batch = {
        "past_target": torch.rand(2, c, 1, generator=rng),
        "past_observed_mask": torch.ones(2, c, 1),
        "historical_covariates": torch.randn(2, c, 6, generator=rng),
        "historical_covariates_mask": torch.ones(2, c, 6),
        "future_covariates": torch.randn(2, h, 6, generator=rng),
        "future_covariates_mask": torch.ones(2, h, 6),
        "past_time_features": torch.zeros(2, c, 5),
        "future_time_features": torch.zeros(2, h, 5),
        "static_features": torch.tensor(
            [c, h, h, h * (1 if resolution == "1h" else 0.25)]
        ).repeat(2, 1),
        "site_features": torch.tensor([-30.0, 150.0, 0.0, 1.0, 10.0]).repeat(2, 1),
        "future_target": torch.rand(2, h, 1, generator=rng),
    }
    model, _ = load_model(ROOT / "checkpoints/pvfm.pt")
    with torch.inference_mode():
        q = model(**model_inputs(batch))[1]["quantiles"].numpy()
    assert q.shape == (2, h, 11)
    assert np.isfinite(q).all()
    assert (np.diff(q, axis=-1) >= 0).all()
    # Future PV labels are not a model input.
    batch["future_target"] = np.full_like(batch["future_target"], 1e9)
    with torch.inference_mode():
        changed = model(**model_inputs(batch))[1]["quantiles"].numpy()
    np.testing.assert_array_equal(q, changed)


def test_probabilistic_grid():
    y = np.array([0.0, 1.0])
    mask = np.ones(2)
    levels = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    q = np.tile(np.arange(11) / 10, (2, 1))
    nine = common_q9(q, levels)
    a = station_metrics(q, y, mask, levels)
    b = station_metrics(nine, y, mask, np.arange(1, 10) / 10)
    assert a == b
    q[:, 0] = -10000
    q[:, -1] = 10000
    assert station_metrics(q, y, mask, levels) == a
    with pytest.raises(ValueError):
        common_q9(q, [0.01] * 11)


def test_mask_and_constant():
    q = np.zeros((3, 9))
    y = np.array([0.0, 0.0, np.nan])
    mask = np.array([1, 1, 0])
    m = station_metrics(q, y, mask, np.arange(1, 10) / 10)
    assert np.isnan(m["R2"]) and m["MAE"] == m["CRPS"] == m["AQL"] == 0
    assert m["valid_targets"] == 2
    m2 = {**m, "MAE": 2.0, "valid_targets": 100}
    assert station_equal([m, m2])["MAE"] == 1


def test_australian_cohort_is_the_only_supplied_forecast_data():
    stations = json.loads((ROOT / "baselines/australia_stations.json").read_text())
    assert len(stations) == len(set(stations)) == 11
    assert all("/Australia/" in station for station in stations)
    assert not (ROOT / "example_data").exists()
