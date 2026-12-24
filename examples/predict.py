"""Run PVFM on the bundled example or your own two aligned CSV files."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pvfm.inference import fit_weather_scaler, forecast
from pvfm.runtime import load_model, safe_output

EXAMPLE = ROOT / "examples" / "bannerton"


def synthetic_example():
    """A deterministic fictitious station for testing without observations."""
    dates = pd.date_range("2025-09-01", periods=8 * 24, freq="h")
    daylight = np.maximum(0, np.sin(np.pi * (dates.hour.to_numpy() - 6) / 12))
    phase = np.arange(len(dates))
    weather = pd.DataFrame(
        {
            "datetime": dates,
            "temperature_2m": 12 + 12 * daylight,
            "cloud_cover": 30 + 20 * np.sin(phase / 9),
            "relative_humidity_2m": 80 - 30 * daylight,
            "surface_pressure": 1010 + 5 * np.cos(phase / 17),
            "shortwave_radiation": 800 * daylight,
            "wind_speed_10m": 12 + 3 * np.sin(phase / 5),
        }
    )
    nwp = weather.copy()
    nwp["temperature_2m"] += 0.5
    nwp["shortwave_radiation"] *= 0.95
    history = weather.iloc[-96:-24].copy()
    history["power"] = 80 * daylight[-96:-24]
    site = {
        "latitude": -35,
        "longitude": 145,
        "utc_offset_hours": 10,
        "capacity": 100,
        "resolution": "1h",
        "history_scaler": fit_weather_scaler(weather.iloc[:-96]),
        "future_scaler": fit_weather_scaler(nwp.iloc[:-96]),
    }
    return history, nwp.iloc[-24:], site


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--future", type=Path)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/pvfm.pt")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="New output directory inside the repository")
    args = parser.parse_args()

    custom = (args.history, args.future, args.site)
    if any(custom) and (args.synthetic or not all(custom)):
        parser.error("Supply --history, --future and --site together, without --synthetic")
    if args.synthetic:
        history, future, site = synthetic_example()
    else:
        history_path, future_path, site_path = (
            custom
            if all(custom)
            else (EXAMPLE / "history.csv", EXAMPLE / "future.csv", EXAMPLE / "site.json")
        )
        history = pd.read_csv(history_path)
        future = pd.read_csv(future_path)
        site = json.loads(site_path.read_text())

    torch.set_num_threads(2)
    model, _ = load_model(args.checkpoint, args.device)
    predictions = forecast(model, history, future, site, args.device)
    print(predictions.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if args.output:
        out = safe_output(args.output)
        path = out / "forecast.csv"
        predictions.to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
