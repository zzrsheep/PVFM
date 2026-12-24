# Predict with PVFM

Run from the repository root with Python 3.11:

```bash
python -m pip install -r requirements.txt
python examples/predict.py
python examples/predict.py --output outputs/bannerton_forecast
```

The CPU example uses 72 hourly observations and 24 hourly NWP inputs
from Bannerton Solar Park, Australia. The forecast contains a median
(`q50`) and ten other quantiles (`q05`, `q10`, ..., `q90`, `q95`).
Use `--checkpoint checkpoints/pvfm_holdout.pt` to select the Australia
region-holdout model, or `--synthetic` to use generated inputs instead.
Use `--device cuda` if a CUDA-enabled PyTorch installation is available.

With `--output`, the command writes `forecast.csv` into a new directory
inside the repository. The quantiles are in capacity-factor units.
Multiply by the station capacity to obtain power in the corresponding unit.
The model returns its original, unclipped predictions.

To regenerate the README preview of the default checkpoint:

```bash
python -m pip install matplotlib
python examples/plot_forecast.py --forecast outputs/bannerton_forecast/forecast.csv \
  --output outputs/bannerton_forecast/forecast.svg
```

The shaded areas are the model's Q05–Q95 and Q10–Q90 predictive intervals.
The dashed line marks the beginning of the forecast. The dotted curve uses
`observed.csv` for visual comparison with the forecast. Those future
measurements are used only by the plotting script.

## Bring your own station data

```bash
python examples/predict.py --history my_history.csv --future my_nwp.csv \
  --site my_site.json --output outputs/my_forecast
```

Use [history.csv](bannerton/history.csv), [future.csv](bannerton/future.csv)
and [site.json](bannerton/site.json) as format examples. The Python
API is also available directly:

```python
import json
import pandas as pd
from pvfm.inference import forecast
from pvfm.runtime import load_model

model, _ = load_model("checkpoints/pvfm.pt")
history = pd.read_csv("my_history.csv")
future = pd.read_csv("my_nwp.csv")
with open("my_site.json") as handle:
    site = json.load(handle)
result = forecast(model, history, future, site)
```

### Inputs and preprocessing

Each CSV represents one station and one forecast window. Supply consecutive,
strictly ordered, regular timestamps, with the future starting one time
step after the last historical timestamp. Both tables use the same local
clock with a fixed UTC offset for the entire window. Convert timezone-aware
timestamps to a fixed-offset local clock before removing their timezone
suffixes, particularly across daylight-saving transitions.

| CSV column | Unit |
|---|---|
| `datetime` | Local timestamp, e.g. `2025-09-20 00:00:00` |
| `power` (history only) | kW, or another unit shared with station capacity |
| `temperature_2m` | °C |
| `cloud_cover` | % |
| `relative_humidity_2m` | % |
| `surface_pressure` | hPa |
| `shortwave_radiation` | W/m² |
| `wind_speed_10m` | km/h |

The JSON specifies latitude and longitude in degrees, positive station
capacity in the power unit, `utc_offset_hours`, and `resolution`
(`1h` or `15min`). The released checkpoints support up to 672 history
steps and 168 forecast steps. See the [five benchmark tasks](../README.md#32-evaluate-pvfm)
for tested context/horizon combinations.

PVFM uses power divided by capacity, with no additional target
standardization. Each weather stream is standardized using its own
six feature means and standard deviations, in the order shown above.
Fit these statistics on complete observed rows from a reference period
before the forecast origin; for the future-weather scaler use archived
NWP from that reference period. The helper implements the original
population-standard-deviation convention:

```python
from pvfm.inference import fit_weather_scaler

site["history_scaler"] = fit_weather_scaler(pd.read_csv("reference_weather.csv"))
site["future_scaler"] = fit_weather_scaler(pd.read_csv("reference_nwp.csv"))
```

```python
with open("my_site.json", "w") as handle:
    json.dump(site, handle, indent=2)
```

The reference tables may cover a longer
period than the prediction window. Scaler parameters should remain fixed
for a benchmark. Missing numerical values are represented by blank cells
and converted to zero-filled tensors with validity masks. Real zero power
is valid. Clean sentinel values and resolve power units before using this
interface. Use NWP available at the forecast origin for operational forecasts.

### 15-minute PV with hourly weather

PVFM pretraining uses native 15-minute PV and hourly weather repeated four
times after standardization. The `align_hourly_weather` helper applies the
equivalent timestamp mapping to raw weather before the fixed hourly scaler:

| PV timestamp | Corresponding hourly weather timestamp |
|---|---|
| 10:00 | 10:00 |
| 10:15 | 10:00 |
| 10:30 | 10:00 |
| 10:45 | 10:00 |
| 11:00 | 11:00 |

For example, start with native 15-minute power, 24 hours of history and six
hours of future NWP (`C=96`, `H=24`). For `pv_15min.csv`, use columns
`datetime` and `power` with consecutive quarter-hour timestamps. The two
hourly weather files must have the six weather columns above and unique
whole-hour timestamps. Fit the scalers from separate hourly training/reference
weather and NWP tables as shown above.

```python
from pvfm.inference import align_hourly_weather

pv = pd.read_csv("pv_15min.csv")  # 96 rows, including blank power if missing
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

A missing hour produces four rows of missing weather. No PV interpolation
is needed. Supply the original power values; the adapter builds separate
power and weather masks. The forecast window needs at least one available
NWP variable per step. If your weather is already native 15-minute data,
provide aligned CSVs and reference statistics at the corresponding cadence.

### Model input contract

`prepare_window` converts the CSVs and metadata to the ten model inputs.
Here `B` is batch size (1 for this adapter), `C` is history steps and `H`
is forecast steps.

| Input | Shape | Meaning |
|---|---|---|
| `past_target`, `past_observed_mask` | B × C × 1 | Capacity factor and validity |
| `historical_covariates`, `historical_covariates_mask` | B × C × 6 | Standardized historical weather and validity |
| `future_covariates`, `future_covariates_mask` | B × H × 6 | Standardized NWP and validity |
| `past_time_features` | B × C × 5 | Historical calendar features |
| `future_time_features` | B × H × 5 | Future calendar features |
| `static_features` | B × 4 | C, H, H, forecast duration in hours |
| `site_features` | B × 5 | Latitude, longitude, site-valid flag, capacity, UTC offset |

Both resolutions use the calendar order `[minute, hour, weekday, day,
day_of_year]`. The minute feature is `minute / 59 - 0.5`, hence it is
`-0.5` for whole-hour samples. A mask of 1 means observed and 0 means
missing. Forecast labels are unnecessary for prediction.

See [training data preparation](../docs/TRAINING.md#multi-resolution-data-interface)
for the corresponding original cache conventions and
[MODEL_CARD.md](../docs/MODEL_CARD.md) for the lower-level model API.

## Example data provenance

The Bannerton example uses the existing Australian reproduction package's
AEMO PV measurements and Open-Meteo historical and forecast weather. It
contains 72 hours (17–19 September 2025) of history and the next 24 hours
of archived NWP, using local timestamps (UTC+10).
The site metadata and independent historical/future weather scalers come
from the original hourly Bannerton station cache. This is a single
inference example with archived valid-time weather. The archive does not
establish availability of every covariate at the forecast issue time.
The full frozen benchmark loads the Australian station CSV bundle and the
supplied evaluation-origin manifests.
See [Australian data provenance](../docs/AUSTRALIA_DATA.md).
See also the [data licence and attribution](../datasets/DATA_LICENSE.md)
for the source-specific reuse terms and citations.
