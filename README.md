# PVFM: A foundation model for photovoltaic power forecasting

PVFM is a pretrained model for probabilistic photovoltaic power forecasting
with historical PV measurements, historical weather and numerical weather
prediction (NWP). It supports hourly and 15-minute series, variable history
and forecast lengths, and zero-shot inference at unseen stations.

- [Quick start](#1-quick-start) — run a forecast with the supplied example.
- [Use your own data](#2-use-your-own-data) — forecast at a new PV station.
- [Reproduce experiments](#3-reproduce-experiments) — evaluate the pretrained
  weights and reproduce the Australian baseline experiments.

## 1. Quick start

With Python 3.11:

```bash
git clone https://github.com/zzrsheep/PVFM.git
cd PVFM
python -m pip install -r requirements.txt
python examples/predict.py --output outputs/forecast
```

The example runs the pretrained checkpoint on CPU using three days of
historical PV and weather and one day of future weather from Bannerton
Solar Park, Australia. It prints eleven forecast quantiles per hour and saves
`outputs/forecast/forecast.csv`. Use `q50` for the median forecast.
The example data and weights are included in the checkout.

![PVFM example forecast on Bannerton Solar Park](examples/bannerton/forecast.svg)

The two supplied 3.9M checkpoints can be used from the same inference API.

| Checkpoint | Pretraining scope |
|---|---|
| [pvfm.pt](checkpoints/pvfm.pt) | All-region pretraining, excluding the unseen target stations |
| [pvfm_holdout.pt](checkpoints/pvfm_holdout.pt) | Pretraining with the entire Australian region held out |

Select the second checkpoint with `--checkpoint checkpoints/pvfm_holdout.pt`,
or a GPU with `--device cuda`. All commands below run from the repository root.

## 2. Use your own data

Prepare three files using the Bannerton templates:

| File | Contents |
|---|---|
| [history.csv](examples/bannerton/history.csv) | Timestamp, observed PV power and six historical weather variables |
| [future.csv](examples/bannerton/future.csv) | Timestamp and the same six variables from NWP |
| [site.json](examples/bannerton/site.json) | Coordinates, capacity, UTC offset, resolution and weather scaling statistics |

```bash
python examples/predict.py --history my_history.csv --future my_nwp.csv \
  --site my_site.json --output outputs/my_forecast
```

The CSV adapter converts PV power to capacity factor, standardizes historical
weather and NWP independently, builds missing-value masks, and constructs the
five time features and site/window features expected by PVFM. Input timestamps
use one consecutive grid on a fixed-offset local clock, at 1h or 15min cadence.
For 15-minute PV with hourly weather, the supplied `align_hourly_weather` helper
maps each hourly record to its four quarter-hour timestamps, preserving missing
hours. Use native-resolution PV measurements.

See [input format, weather alignment and Python API](examples/README.md) for
column names, units, scaler construction and an example using your own files.
This workflow uses the released weights for zero-shot inference.

## 3. Reproduce experiments

The reproduction scope is downstream forecasting using the supplied PVFM
weights, and the corresponding Australian baseline experiments. The benchmark
covers 11 unseen PV stations, five forecast tasks, both released checkpoints,
16 full-shot baseline variants and six external TSFM adapters. The original
PVFM pretraining corpus is outside the scope of this release.

| Asset | Availability |
|---|---|
| PVFM code, two weights, Bannerton example | Included in the checkout |
| Baseline code and 2,500 archived job configurations | Included in the checkout |
| Frozen window manifests and reference metric tables | Included in the checkout |
| Australian station-level CSVs and metadata | [Download from GitHub Releases](https://github.com/zzrsheep/PVFM/releases/tag/australia-data-v1) |
| External TSFM weights and model-specific environments | Obtain from their original providers |

The evaluation loader reconstructs model inputs in memory from the station
CSVs using the original scaling rules and frozen forecast origins. See
[data preparation and evaluation](docs/AUSTRALIA_DATA.md) and
[data licensing and citations](datasets/DATA_LICENSE.md).

### 3.1 Download and verify the benchmark data

Run these commands from the repository root to download, verify and extract
the Australian data into `datasets/australia/`:

```bash
curl -fLO https://github.com/zzrsheep/PVFM/releases/download/australia-data-v1/pvfm-australia-11-stations-v1.tar.gz
curl -fLO https://github.com/zzrsheep/PVFM/releases/download/australia-data-v1/pvfm-australia-11-stations-v1.tar.gz.sha256
sha256sum -c pvfm-australia-11-stations-v1.tar.gz.sha256
tar -xzf pvfm-australia-11-stations-v1.tar.gz
python verify.py
```

The [release page](https://github.com/zzrsheep/PVFM/releases/tag/australia-data-v1)
also provides both downloads. To verify a code-only checkout, use
`python verify.py --allow-missing-assets`. For the test suite, install
`requirements-test.txt` and run `python -m pytest -q`.

### 3.2 Evaluate PVFM

With the Australian CSV data restored, evaluate the two checkpoints using the
same frozen Australian test windows:

```bash
# All 11 Australian unseen targets, all five tasks.
python evaluate.py --model-profile all_region \
  --device cuda --output outputs/australia_all_region

# Entire-region hold-out checkpoint, same Australian evaluation windows.
python evaluate_australia.py --model-profile australia_holdout \
  --device cuda --output outputs/australia_holdout
```

Use `--help` for station/task filters and bounded window checks. Output
directories must be new and inside the repository; existing results are not
overwritten. Point forecasts use q50. AQL and CRPS are rescored on the shared
0.1–0.9 grid; native Q11 training outputs are not changed.

| Task | Resolution | C (steps) | H (steps) | History → forecast |
|---|---|---:|---:|---|
| `1h_C24_H6` | hourly | 24 | 6 | 24h → 6h |
| `1h_C72_H24` | hourly | 72 | 24 | 72h → 24h |
| `1h_C336_H168` | hourly | 336 | 168 | 336h → 168h |
| `15min_C64_H16` | 15-minute | 64 | 16 | 16h → 4h |
| `15min_C96_H24` | 15-minute | 96 | 24 | 24h → 6h |

For the Australia holdout checkpoint, CSV-based evaluation matched the
archived metrics across all 55 station/task cells (65,419 forecast windows),
with a maximum absolute metric difference of 6.8e-8 on CPU.
The following regional averages provide a reference for checking your run.

| Resolution | Horizon | R² | MAE | CRPS |
|---|---:|---:|---:|---:|
| 1h | 6h | 0.668924 | 0.092909 | 0.072907 |
| 1h | 24h | 0.680585 | 0.090132 | 0.067887 |
| 1h | 168h | 0.695297 | 0.088690 | 0.065354 |
| 15min | 4h | 0.622329 | 0.098699 | 0.077810 |
| 15min | 6h | 0.669320 | 0.091239 | 0.069097 |

Source: [reference metrics](reference/australia_holdout/common_q9_task_metrics.csv),
[CSV evaluation verification](verification/australia_csv_parity.json).

### 3.3 Retrain full-shot baselines

Restore the Australian station-level raw data before running the audit or
training commands.

```bash
python -m pip install -r requirements-baselines.txt

# Dry run: lists configurations without launching training.
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021

# Bounded CPU input/forward/backward audit.
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021 \
  --audit --output outputs/baseline_audit

# Original full-shot configuration: train, validate, test, common-Q9 rescore.
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021 \
  --execute --output outputs/baseline_train
```

The catalog has 2,500 station/task/seed jobs. See
[`baselines/coverage.csv`](baselines/coverage.csv) for available seed coverage
and [`baselines/reference_metrics.csv`](baselines/reference_metrics.csv) for
archived scores. Configurations and new run outputs are organized by model
variant, task, station and seed.
Historical retraining checks cover 44 runs (four model/task groups of 11
stations, seed 2021). Three groups matched their archived scores exactly;
the 15-minute iTransformer 4h group's regional MAE changed by -0.36%.
See [baseline reproduction comparisons](reference/baseline_reproduction/regional_comparison.csv)
and [full experiment commands](docs/BASELINES.md).

The baseline runner combines `baselines/engine/` with the archived protocol
overrides in `baselines/compat/` for each job.

### 3.4 Evaluate external foundation models

The six adapters are in `baselines/external/`. Each requires its own runtime
environment, upstream checkpoint and the matching frozen Australian evaluation
data derived from the same station CSVs. See
[external-model setup and commands](docs/BASELINES.md#external-tsfms).

## Source map

| File | Responsibility |
|---|---|
| `pvfm/model.py` | Complete published forward path and Q11 reconstruction |
| `pvfm/inference.py` | User CSV input preparation and forecasting |
| `pvfm/blocks.py` | Factorized historical encoder and PV←NWP decoder |
| `pvfm/layers.py` | Patch/solar/position embeddings, RoPE and attention |
| `pvfm/loss.py` | Training loss |
| `pvfm/metrics.py`, `pvfm/probabilistic.py` | Common-Q9 evaluation |
| `pvfm/data/sampler.py` | Average-supply source/region/window sampling |
| `pvfm/data/window_shapes.py` | Context/horizon distributions and collation |
| `pvfm/data/temporal_pool_v1.py` | Reusable station/segment pool |
| `pvfm/data/temporal_quality_index.py` | Fast legal-window queries |
| `train.py`, `evaluate.py`, `evaluate_australia.py` | Entry points |

See the [model card](docs/MODEL_CARD.md), [data card](docs/DATA_CARD.md),
[metric definitions](docs/METRICS.md) and [licensing notices](LICENSE_NOTICE.md)
for technical details and redistribution terms. The model configurations,
training implementation and [training documentation](docs/TRAINING.md) are
provided for inspecting the method, including its multi-resolution sampling
and preprocessing conventions.
