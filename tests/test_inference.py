import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from pvfm.inference import (
    WEATHER_COLUMNS,
    align_hourly_weather,
    fit_weather_scaler,
    forecast,
    prepare_window,
)
from pvfm.runtime import INPUT_FIELDS, load_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def example():
    folder = ROOT / "examples/bannerton"
    return (
        pd.read_csv(folder / "history.csv"),
        pd.read_csv(folder / "future.csv"),
        json.loads((folder / "site.json").read_text()),
    )


@pytest.mark.parametrize("checkpoint", ["pvfm.pt", "pvfm_holdout.pt"])
def test_example_forecast(example, checkpoint):
    history, future, site = example
    torch.set_num_threads(2)
    model, _ = load_model(ROOT / "checkpoints" / checkpoint)
    result = forecast(model, history, future, site)
    assert result.shape == (24, 12)
    assert pd.DatetimeIndex(result.datetime).equals(pd.DatetimeIndex(future.datetime))
    quantiles = result.iloc[:, 1:].to_numpy()
    assert np.isfinite(quantiles).all()
    assert (np.diff(quantiles, axis=1) >= 0).all()
    assert "q50" in result
    future["power"] = 1e9
    pd.testing.assert_frame_equal(result, forecast(model, history, future, site))


def test_time_grid_normalization_and_masks(example):
    history, future, site = example
    history.loc[0, "power"] = np.nan
    history.loc[1, "temperature_2m"] = np.nan
    future.loc[0, "wind_speed_10m"] = np.nan
    batch, _ = prepare_window(history, future, site)
    assert set(batch) == set(INPUT_FIELDS)
    assert batch["past_target"][0, 0, 0] == batch["past_observed_mask"][0, 0, 0] == 0
    assert batch["past_target"][0, 2, 0] == history.loc[2, "power"] / site["capacity"]
    assert batch["historical_covariates"][0, 1, 0] == 0
    assert batch["historical_covariates_mask"][0, 1, 0] == 0
    assert batch["future_covariates_mask"][0, 0, -1] == 0
    np.testing.assert_array_equal(batch["static_features"], [[72, 24, 24, 24]])
    np.testing.assert_array_equal(batch["past_time_features"][0, :, 0], -0.5)

    future.loc[0, "datetime"] = future.loc[1, "datetime"]
    with pytest.raises(ValueError, match="consecutive"):
        prepare_window(history, future, site)


def test_independent_scaler_fit():
    frame = pd.DataFrame([[1] * 6, [3] * 6, [100] * 6], columns=WEATHER_COLUMNS)
    frame.loc[2, "temperature_2m"] = np.nan
    assert fit_weather_scaler(frame) == {"mean": [2.0] * 6, "scale": [1.0] * 6}


def test_hourly_weather_alignment(example):
    history, future, site = example
    history_dates = pd.date_range(history.datetime.iloc[0], periods=72 * 4, freq="15min")
    future_dates = pd.date_range(future.datetime.iloc[0], periods=24 * 4, freq="15min")
    aligned = align_hourly_weather(history.drop(index=1), history_dates)
    np.testing.assert_array_equal(
        aligned.loc[:3, list(WEATHER_COLUMNS)].to_numpy(),
        np.repeat(history.loc[[0], list(WEATHER_COLUMNS)].to_numpy(), 4, axis=0),
    )
    assert aligned.loc[4:7, list(WEATHER_COLUMNS)].isna().all().all()
    aligned["power"] = np.arange(len(aligned))
    aligned.loc[1, "power"] = np.nan
    site["resolution"] = "15min"
    batch, _ = prepare_window(aligned, align_hourly_weather(future, future_dates), site)
    np.testing.assert_array_equal(batch["historical_covariates_mask"][0, 4:8], 0)
    np.testing.assert_array_equal(batch["past_observed_mask"][0, :4, 0], [1, 0, 1, 1])
    np.testing.assert_allclose(batch["past_time_features"][0, :4, 0], np.arange(4) * 15 / 59 - 0.5)
    np.testing.assert_array_equal(batch["static_features"], [[288, 96, 96, 24]])
    with pytest.raises(ValueError, match="unique"):
        align_hourly_weather(pd.concat([history, history.iloc[[0]]]), history_dates)
