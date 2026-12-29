# PVFM: A Foundation Model for Photovoltaic Power Forecasting

PVFM is a pretrained foundation model for probabilistic photovoltaic (PV) power forecasting from historical PV power, historical weather, and numerical weather predictions (NWP). It supports hourly and 15-minute resolutions, variable context/horizon lengths, and zero-shot inference on unseen stations.

![PVFM example forecast on Bannerton Solar Park](examples/bannerton/forecast.svg)

## 1. Quick Start

Requires Python 3.11:

```bash
git clone https://github.com/zzrsheep/PVFM.git
cd PVFM
python -m pip install -r requirements.txt
python examples/predict.py --output outputs/forecast
```

This runs zero-shot inference on Bannerton Solar Park (72h history → 24h forecast) on CPU and writes 11 quantiles (`q05`–`q95`, use `q50` for point forecasts) to `outputs/forecast/forecast.csv`.

Two 3.9M checkpoints are included:

| Checkpoint | Pretraining scope |
|---|---|
| [`checkpoints/pvfm.pt`](checkpoints/pvfm.pt) | All-region pretraining (unseen target stations excluded) |
| [`checkpoints/pvfm_holdout.pt`](checkpoints/pvfm_holdout.pt) | Pretraining with all of Australia held out |

Pass `--checkpoint checkpoints/pvfm_holdout.pt` to switch weights, or `--device cuda` to run on GPU.

## 2. Use Your Own Data

Prepare `history.csv`, `future.csv`, and `site.json` following the templates in [`examples/bannerton/`](examples/bannerton/):

```bash
python examples/predict.py --history my_history.csv --future my_nwp.csv \
  --site my_site.json --output outputs/my_forecast
```

See [`examples/README.md`](examples/README.md) for CSV columns, units, scaler fitting, 15-minute PV + hourly weather alignment, and the Python API.

## 3. Australian Benchmark

### 3.1 Download benchmark data

Download and extract the 11-station Australian benchmark dataset from [GitHub Releases (`australia-data-v1`)](https://github.com/zzrsheep/PVFM/releases/tag/australia-data-v1):

```bash
curl -fLO https://github.com/zzrsheep/PVFM/releases/download/australia-data-v1/pvfm-australia-11-stations-v1.tar.gz
curl -fLO https://github.com/zzrsheep/PVFM/releases/download/australia-data-v1/pvfm-australia-11-stations-v1.tar.gz.sha256
sha256sum -c pvfm-australia-11-stations-v1.tar.gz.sha256
tar -xzf pvfm-australia-11-stations-v1.tar.gz
python verify.py
```

*(For a code-only checkout without the dataset, run `python verify.py --allow-missing-assets`.)*

### 3.2 Evaluate PVFM

```bash
# All-region checkpoint on 11 unseen Australian stations (all 5 tasks)
python evaluate.py --model-profile all_region --device cuda --output outputs/australia_all_region

# Australia-holdout checkpoint on the same windows
python evaluate.py --model-profile australia_holdout --device cuda --output outputs/australia_holdout
```

The [regional scores](results/pvfm_holdout.csv) for `pvfm_holdout.pt` average the [11 station scores](results/pvfm_station.csv) equally. Evaluation uses nine quantiles from `q10` to `q90`.

| Task | Resolution | History → Forecast | R² | MAE | CRPS |
|---|---|---|---:|---:|---:|
| `1h_C24_H6` | 1h | 24h → 6h | 0.6689 | 0.0929 | 0.0729 |
| `1h_C72_H24` | 1h | 72h → 24h | 0.6806 | 0.0901 | 0.0679 |
| `1h_C336_H168` | 1h | 336h → 168h | 0.6953 | 0.0887 | 0.0654 |
| `15min_C64_H16` | 15min | 16h → 4h | 0.6223 | 0.0987 | 0.0778 |
| `15min_C96_H24` | 15min | 24h → 6h | 0.6693 | 0.0912 | 0.0691 |

### 3.3 Baselines & External TSFMs

11 full-shot baseline families (16 variants) and 6 external TSFM adapters are provided in `baselines/`:

```bash
python -m pip install -r requirements-baselines.txt
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021 \
  --execute --output outputs/baseline_train
```

See the [baseline guide](docs/BASELINES.md) for training and external TSFM setup, and [baseline scores](results/baselines.csv) for all 16 variants across five tasks.

## 4. Satellite Add-on

An optional satellite-enhanced adapter for hourly 16h → 4h forecasting is available in [`satellite/README.md`](satellite/README.md).

## Acknowledgements & License

We thank the following organizations for making the benchmark data publicly available:

- **PV generation data**: [Australian Energy Market Operator (AEMO)](https://www.aemo.com.au/) NEM public SCADA records (2024–2025), used for non-commercial research under AEMO copyright permissions.
- **Weather & NWP data**: [Open-Meteo](https://open-meteo.com/) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), incorporating modified Copernicus Climate Change Service (ERA5) data (2024–2025; neither the European Commission nor ECMWF assumes responsibility for the use of these data) and NOAA/NCEP Global Forecast System (GFS) forecasts.

The PVFM code and pretrained checkpoints are released under the [Apache License 2.0](LICENSE). Third-party baseline implementations and external TSFM adapters retain their respective upstream licenses.
