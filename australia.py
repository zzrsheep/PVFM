"""Build Australian evaluation inputs from station CSVs and frozen test origins."""

import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from pvfm.inference import fit_weather_scaler, standardize_weather, time_features

ROOT = Path(__file__).resolve().parent

DATA_VERSIONS = {
    "1h_C24_H6": "3d0cd486b9ce",
    "1h_C72_H24": "3d0cd486b9ce",
    "1h_C336_H168": "3d0cd486b9ce",
    "15min_C64_H16": "ed9e746ac531",
    "15min_C96_H24": "dceb3082b0cb",
}


def records(role="pvfm", task=None, station=None, manifest=None):
    """PVFM and full-shot evaluation use the same stations and forecast windows."""
    if role not in ("pvfm", "fullshot"):
        return []
    path = ROOT / (manifest or "datasets/australia_evaluation/manifest.json")
    spec = json.loads(path.read_text())
    rows = []
    for name, settings in spec["tasks"].items():
        if task is not None and task != name:
            continue
        for directory, count in settings["windows"].items():
            if station is not None and station not in directory:
                continue
            rows.append({
                "role": role,
                "task": name,
                "resolution": settings["resolution"],
                "C": settings["C"],
                "H": settings["H"],
                "station_dir": directory,
                # Keep the prediction filenames stable across both evaluators.
                "station_key": hashlib.sha1(directory.encode()).hexdigest()[:20],
                "weather_columns": spec["weather_columns"],
                "windows": count,
            })
    return rows


def source_paths(row):
    """Locate the CSV version and exact origin list used for this task."""
    station = row["station_dir"]
    name = station.split("__", 1)[1]
    task = row["task"]
    folder = ROOT / "datasets/australia" / DATA_VERSIONS[task] / station
    if row["resolution"] == "1h":
        power = "pv_semantic_repaired_1h.csv"
        weather = "open_meteo_weather.csv"
        nwp = "future_nwp_1h_linear.csv"
        origins = ROOT / "datasets/australia_evaluation" / (task + "_origins.csv")
    else:
        power = "pv_native15min_nanpad.csv"
        weather = "open_meteo_weather_15min_nanpad.csv"
        nwp = "future_nwp_1h_linear_15min_nanpad.csv"
        origins = ROOT / "baselines/eval_windows" / task / (name + ".csv")
    return {
        "power": folder / power,
        "history": folder / weather,
        "future": folder / nwp,
        "metadata": folder / "other_data.json",
        "station": ROOT / "baselines/manifests" / row["resolution"] / (name + ".csv"),
        "origins": origins,
    }


def require_raw_assets(rows):
    """Check the input files before loading model weights or creating outputs."""
    paths = {path for row in rows for path in source_paths(row).values()}
    missing = sorted(path for path in paths if not path.is_file())
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} Australian benchmark input files, including {missing[0]}. "
            "Restore the station CSV assets listed in ASSETS.json. See README.md."
        )


def read_series(path):
    frame = pd.read_csv(path, parse_dates=["datetime"])
    if frame["datetime"].isna().any():
        raise ValueError(f"Invalid timestamps in {path}")
    return (
        frame.sort_values("datetime")
        .drop_duplicates("datetime", keep="last")
        .set_index("datetime")
    )


def fullshot_weather(frame, train_count):
    """Original full-shot loader fits and transforms float64 weather, then casts."""
    values = frame.to_numpy(dtype=np.float64)
    train = values[:train_count]
    train = train[np.isfinite(train).all(axis=1)]
    if not len(train):
        raise ValueError("No complete training weather rows")
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale[scale == 0] = 1.0
    mask = np.isfinite(values).all(axis=1)
    result = np.zeros(values.shape, dtype=np.float32)
    result[mask] = ((values[mask] - mean) / scale).astype(np.float32)
    return result, np.broadcast_to(mask[:, None], values.shape).astype(np.float32)


def load(row):
    """Load a station and apply the weather scaling for the selected model."""
    require_raw_assets([row])
    paths = source_paths(row)
    power = read_series(paths["power"])
    dates = power.index
    train_count = int(len(dates) * 0.7)
    metadata = json.loads(paths["metadata"].read_text())["station_metadata"]
    station = pd.read_csv(paths["station"]).iloc[0]
    capacity = float(metadata["capacity_kw"])
    offset = dates[0].tz_localize(metadata["timezone"]).utcoffset().total_seconds() / 3600
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError(f"Invalid capacity for {row['station_dir']}")
    hourly_pvfm = row["resolution"] == "1h" and row["role"] == "pvfm"
    dtype = np.float32 if hourly_pvfm else np.float64
    target = (power[["power"]].to_numpy(dtype=dtype) / capacity).astype(np.float32)
    target_mask = np.isfinite(target)
    target[~target_mask] = 0.0
    arrays = {"target": target, "target_mask": target_mask.astype(np.float32)}
    for name in ("history", "future"):
        frame = read_series(paths[name]).reindex(dates)[row["weather_columns"]]
        if hourly_pvfm:
            values, mask = standardize_weather(frame, fit_weather_scaler(frame.iloc[:train_count]))
        else:
            values, mask = fullshot_weather(frame, train_count)
        arrays[name], arrays[name + "_mask"] = values, mask

    c, h = row["C"], row["H"]
    hourly = row["resolution"] == "1h"
    # The historical hourly full-shot loader returns the test partition with
    # C preceding steps. The PVFM cache and native replay use the full axis.
    if hourly and not hourly_pvfm:
        start = len(dates) - int(len(dates) * 0.2) - c
        dates = dates[start:]
        arrays = {name: value[start:] for name, value in arrays.items()}
    origins = pd.read_csv(paths["origins"])
    origins = origins[origins["station_dir"] == row["station_dir"]]
    cuts = dates.get_indexer(pd.to_datetime(origins["future_start_time"]))
    interval = pd.Timedelta(hours=1) if hourly else pd.Timedelta(minutes=15)
    if (
        len(cuts) != row["windows"] or not len(cuts)
        or (np.diff(cuts) <= 0).any()
        or cuts.min() < c or cuts.max() + h > len(dates)
    ):
        raise ValueError(f"Frozen origins do not match {row['station_dir']} {row['task']}")
    expected_ends = pd.to_datetime(origins["input_end_time"]).to_numpy()
    if not np.array_equal(dates[cuts - 1].to_numpy(), expected_ends):
        raise ValueError("Frozen history endpoints do not match")
    # All original frozen windows have contiguous timestamps and fully
    # observed PV/weather in the portions consumed by the evaluator.
    window_indices = cuts[:, None] + np.arange(-c, h)
    steps = np.diff(dates.to_numpy()[window_indices], axis=1)
    if not (steps == interval.to_timedelta64()).all():
        raise ValueError("Non-contiguous frozen evaluation window")
    for name, indices in (
        ("target", window_indices),
        ("history", window_indices[:, :c]),
        ("future", window_indices[:, c:]),
    ):
        if not arrays[name + "_mask"][indices].all():
            raise ValueError(f"Missing {name} in a frozen evaluation window")
    arrays.update(
        timestamps_ns=dates.to_numpy(dtype="datetime64[ns]").astype(np.int64),
        cutoffs=cuts.astype(np.int64),
        time=time_features(dates),
        static=np.array([c, h, h, h if hourly else h / 4], dtype=np.float32),
        site=np.array([station.lat, station.lon, 1.0, capacity, offset], dtype=np.float32),
    )
    return arrays


def item(row, arrays, index):
    c, h = row["C"], row["H"]
    cut = int(arrays["cutoffs"][index])
    a, b = cut - c, cut + h
    target = arrays["target"]
    history = arrays["history"]
    future = arrays["future"]
    result = dict(
        past_target=target[a:cut].reshape(c, 1),
        future_target=target[cut:b].reshape(h, 1),
        historical_covariates=history[a:cut],
        future_covariates=future[cut:b],
        past_observed_mask=arrays["target_mask"][a:cut].reshape(c, 1),
        future_observed_mask=arrays["target_mask"][cut:b].reshape(h, 1),
        historical_covariates_mask=arrays["history_mask"][a:cut],
        future_covariates_mask=arrays["future_mask"][cut:b],
        seq_len=c,
        pred_len=h,
        metadata=dict(
            timestamps=arrays["timestamps_ns"][a:b].astype("datetime64[ns]"),
            history_covariate_cols=row["weather_columns"],
            future_covariate_cols=row["weather_columns"],
        ),
    )
    if "time" in arrays:
        result.update(
            past_time_features=arrays["time"][a:cut],
            future_time_features=arrays["time"][cut:b],
            static_features=arrays["static"],
            site_features=arrays["site"],
        )
    return result


def model_batch(row, arrays, indices):
    from pvfm.runtime import INPUT_FIELDS

    samples = [item(row, arrays, int(i)) for i in indices]
    return {
        **{k: np.stack([s[k] for s in samples]) for k in INPUT_FIELDS},
        "resolutions": [row["resolution"]] * len(samples),
    }
