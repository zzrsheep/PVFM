"""Prepare aligned station CSV data for the pretrained PVFM forecaster."""

import numpy as np
import pandas as pd
import torch

from .runtime import model_inputs

WEATHER_COLUMNS = (
    "temperature_2m",
    "cloud_cover",
    "relative_humidity_2m",
    "surface_pressure",
    "shortwave_radiation",
    "wind_speed_10m",
)
RESOLUTIONS = {"1h": pd.Timedelta(hours=1), "15min": pd.Timedelta(minutes=15)}


def time_features(timestamps):
    """Canonical minute/hour/weekday/day/day-of-year encoding."""
    dates = pd.DatetimeIndex(timestamps)
    return np.column_stack(
        [
            dates.minute / 59.0 - 0.5,
            dates.hour / 23.0 - 0.5,
            dates.dayofweek / 6.0 - 0.5,
            (dates.day - 1) / 30.0 - 0.5,
            (dates.dayofyear - 1) / 365.0 - 0.5,
        ]
    ).astype(np.float32)


def fit_weather_scaler(frame):
    """Fit on complete, finite rows from a separate historical reference period."""
    values = frame[list(WEATHER_COLUMNS)].to_numpy(dtype=np.float32)
    values = values[np.isfinite(values).all(axis=1)]
    if not len(values):
        raise ValueError("Weather reference data has no complete rows")
    mean = values.mean(axis=0, dtype=np.float64)
    scale = values.std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1.0
    return {"mean": mean.tolist(), "scale": scale.tolist()}


def _dates(frame):
    dates = pd.DatetimeIndex(pd.to_datetime(frame["datetime"], errors="raise"))
    if dates.hasnans or dates.tz is not None:
        raise ValueError("Use valid local timestamps without timezone suffixes")
    return dates


def align_hourly_weather(hourly_weather, timestamps):
    """Map hourly weather to native quarter-hour timestamps by their hour.

    Missing hourly records remain NaN. Use the corresponding historical or
    NWP stream separately, with its own scaler fitted at hourly resolution.
    """
    hours = _dates(hourly_weather)
    dates = _dates(pd.DataFrame({"datetime": timestamps}))
    if not hours.is_unique or not hours.equals(hours.floor("h")):
        raise ValueError("Hourly weather must have unique, whole-hour timestamps")
    if not dates.equals(dates.floor("15min")):
        raise ValueError("Weather alignment requires quarter-hour timestamps")
    values = hourly_weather[list(WEATHER_COLUMNS)].copy()
    values.index = hours
    aligned = values.reindex(dates.floor("h")).reset_index(drop=True)
    aligned.insert(0, "datetime", dates)
    return aligned


def standardize_weather(frame, scaler):
    """Apply the PVFM cache's float32 weather transform and validity masks."""
    values = frame[list(WEATHER_COLUMNS)].to_numpy(dtype=np.float32, copy=True)
    mean = np.asarray(scaler["mean"], dtype=np.float64)
    scale = np.asarray(scaler["scale"], dtype=np.float64)
    if (
        mean.shape != (6,)
        or scale.shape != (6,)
        or not np.isfinite(mean).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Each weather scaler needs six finite means and positive scales")
    mask = np.isfinite(values)
    # Match the original scaler's float32 transform and zero-fill convention.
    values[~mask] = 0.0
    values -= mean
    values /= scale
    values[~mask] = 0.0
    if not np.isfinite(values).all():
        raise ValueError("Weather standardization produced non-finite values")
    return values, mask.astype(np.float32)


def prepare_window(history, future, site):
    """Return a single batch and its future timestamps from two aligned tables.

    Power and capacity must use the same physical unit. Weather statistics
    must be fitted before the forecast origin, separately for history and NWP.
    """
    if site["resolution"] not in RESOLUTIONS:
        raise ValueError("Supported resolutions are 1h and 15min")
    interval = RESOLUTIONS[site["resolution"]]
    past_dates, future_dates = _dates(history), _dates(future)
    c, h = len(past_dates), len(future_dates)
    if not c or not h:
        raise ValueError("History and future must both be nonempty")
    dates = past_dates.append(future_dates)
    if not dates.equals(pd.date_range(dates[0], periods=c + h, freq=interval)):
        raise ValueError("History and future must form one consecutive regular time grid")

    latitude = float(site["latitude"])
    longitude = float(site["longitude"])
    offset = float(site["utc_offset_hours"])
    capacity = float(site["capacity"])
    if not (
        np.isfinite([latitude, longitude, offset, capacity]).all()
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
        and -14 <= offset <= 14
        and capacity > 0
    ):
        raise ValueError("Invalid latitude, longitude, UTC offset or capacity")

    power = history[["power"]].to_numpy(dtype=np.float32) / capacity
    power_mask = np.isfinite(power)
    if not power_mask.any():
        raise ValueError("History must contain observed PV power")
    power[~power_mask] = 0.0
    historical, historical_mask = standardize_weather(history, site["history_scaler"])
    predicted, predicted_mask = standardize_weather(future, site["future_scaler"])
    if not historical_mask.any() or not predicted_mask.any(axis=1).all():
        raise ValueError("Weather coverage is empty in history or at a future step")

    batch = {
        "past_target": power,
        "past_observed_mask": power_mask.astype(np.float32),
        "historical_covariates": historical,
        "historical_covariates_mask": historical_mask,
        "future_covariates": predicted,
        "future_covariates_mask": predicted_mask,
        "past_time_features": time_features(past_dates),
        "future_time_features": time_features(future_dates),
        "static_features": np.array([c, h, h, h * interval.total_seconds() / 3600]),
        "site_features": np.array([latitude, longitude, 1.0, capacity, offset]),
    }
    return {
        name: value[None].astype(np.float32) for name, value in batch.items()
    }, future_dates


def forecast(model, history, future, site, device="cpu"):
    """Forecast one station. Return Q11 in capacity-factor units as a table."""
    batch, dates = prepare_window(history, future, site)
    c, h = len(history), len(future)
    if c > model.fixed_seq_len or h > model.max_pred_len:
        raise ValueError(
            f"Checkpoint supports at most {model.fixed_seq_len} history and "
            f"{model.max_pred_len} forecast steps"
        )
    with torch.inference_mode():
        _, result = model(**model_inputs(batch, device))
    quantiles = result["quantiles"].float().cpu().numpy()
    if (
        quantiles.shape != (1, h, len(model.probabilistic_quantiles))
        or not np.isfinite(quantiles).all()
    ):
        raise ValueError("Invalid model forecasts")
    columns = [f"q{round(level * 100):02d}" for level in model.probabilistic_quantiles]
    frame = pd.DataFrame(quantiles[0], columns=columns)
    frame.insert(0, "datetime", dates)
    return frame
