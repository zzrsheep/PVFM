# Predict with PVFM

## Quick Example

Run from the repository root (Python 3.11):

```bash
python -m pip install -r requirements.txt
python examples/predict.py --output outputs/bannerton_forecast
```

Outputs 11 quantiles (`q05`–`q95`, capacity-factor units) to `outputs/bannerton_forecast/forecast.csv`. Multiply by station capacity to obtain power. Pass `--checkpoint checkpoints/pvfm_holdout.pt` for the holdout weights or `--device cuda` for GPU.

Optional plot:

```bash
python -m pip install matplotlib
python examples/plot_forecast.py --forecast outputs/bannerton_forecast/forecast.csv \
  --output outputs/bannerton_forecast/forecast.svg
```

## Use Your Own Station Data

Prepare `history.csv`, `future.csv`, and `site.json` (see templates in `examples/bannerton/`):

```bash
python examples/predict.py --history my_history.csv --future my_nwp.csv \
  --site my_site.json --output outputs/my_forecast
```

Python API:

```python
import json, pandas as pd
from pvfm.inference import forecast
from pvfm.runtime import load_model

model, _ = load_model("checkpoints/pvfm.pt")
history = pd.read_csv("my_history.csv")
future = pd.read_csv("my_nwp.csv")
with open("my_site.json") as f:
    site = json.load(f)
result = forecast(model, history, future, site)
```

### Input Format

- **Timestamps**: Consecutive, regular local timestamps with a fixed UTC offset (`future` starts one step after `history`).
- **Lengths**: Up to `672` history steps and `168` forecast steps (`1h` or `15min`).
- **Missing values**: Leave cells blank (zero-filled with validity masks); real zero power is valid.

| CSV column | Unit |
|---|---|
| `datetime` | Local timestamp, e.g. `2025-09-20 00:00:00` |
| `power` (history only) | kW (or same unit as `capacity`) |
| `temperature_2m` | °C |
| `cloud_cover` | % |
| `relative_humidity_2m` | % |
| `surface_pressure` | hPa |
| `shortwave_radiation` | W/m² |
| `wind_speed_10m` | km/h |

`site.json` requires `latitude`, `longitude`, `capacity`, `utc_offset_hours`, `resolution` (`1h` or `15min`), and two weather scalers fitted on a prior reference period:

```python
from pvfm.inference import fit_weather_scaler

site["history_scaler"] = fit_weather_scaler(pd.read_csv("reference_weather.csv"))
site["future_scaler"] = fit_weather_scaler(pd.read_csv("reference_nwp.csv"))
with open("my_site.json", "w") as f:
    json.dump(site, f, indent=2)
```

### 15-Minute PV with Hourly Weather

Map each hourly weather record to its four quarter-hour timestamps with `align_hourly_weather`:

```python
from pvfm.inference import align_hourly_weather

pv = pd.read_csv("pv_15min.csv")  # columns: datetime, power
hourly_history = pd.read_csv("history_weather_1h.csv")
hourly_nwp = pd.read_csv("future_nwp_1h.csv")
future_dates = pd.date_range(
    pd.Timestamp(pv["datetime"].iloc[-1]) + pd.Timedelta(minutes=15),
    periods=24, freq="15min",
)
history = align_hourly_weather(hourly_history, pv["datetime"])
history["power"] = pv["power"].to_numpy()
future = align_hourly_weather(hourly_nwp, future_dates)
site["resolution"] = "15min"
result = forecast(model, history, future, site)
```
