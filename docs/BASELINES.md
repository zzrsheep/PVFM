# Australia Baseline Reproduction

Includes **11 full-shot model families (16 variants)** and adapters for **6 external TSFMs**.

| Family | Variants |
|---|---|
| PatchTST, iTransformer, Crossformer, TimeMixer, LightTS | `feature_concat`, `time_concat` |
| Cross-Unet (`Cross_Unet`) | `cross_unet_nwp_direct` |
| FusionSF-no-spatial (`FusionSFNoSpatial`) | `mode=none` |
| DAG, GCGNet, TiDE, TimeXer | `*Wrapper`, `dag_external_direct` |
| External TSFMs | Chronos-2, CITRAS-FM, Moirai-2, TiRex-2 + NWP, TimesFM-3, TabPFN-TS3 |

## Full-Shot Baselines

```bash
pip install -r requirements-baselines.txt

# Inspect one training configuration
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021 --show-config

# CPU smoke test
python baselines/run.py --model iTransformer --mode time_concat \
  --task 15min_short_4h --station Bannerton --seed 2021 \
  --audit --output outputs/audit_itf

# Train, evaluate, and common-Q9 rescore
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --station Bannerton --seed 2021 \
  --execute --output outputs/itf_bannerton_6h

# Train all stations and seeds for one task, then summarize
python baselines/run.py --model iTransformer --mode time_concat \
  --task 1h_short_6h --all-seeds --execute --output outputs/itf_australia_6h
python baselines/summarize.py --runs outputs/itf_australia_6h \
  --output outputs/itf_australia_6h_summary
```

- **Tasks**: `1h_short_6h`, `1h_dayahead_24h`, `1h_week_168h`, `15min_short_4h`, `15min_short_6h`.
- **Training** uses [shared settings](../baselines/configs/) and the [run catalog](../baselines/catalog.csv). By default the launcher lists matching runs for seed `2021`. Use `--all-seeds` to select every available seed and `--execute` to train.
- **[Reference scores](../results/baselines.csv)** include only seeds covering all 11 stations. For `15min_short_4h`, use `--seed 2021` for the feature-concat and time-concat variants. See [seed coverage](../baselines/coverage.csv).

## External TSFMs

Install each model in its own environment (`baselines/external/environments/`, `baselines/external/weights.json`) and download weights from the upstream provider:

```bash
python baselines/external/evaluate.py --model chronos2 \
  --checkpoint /path/to/chronos2 --task 15min_C64_H16 \
  --station Bannerton --limit-windows 1 --output outputs/chronos_smoke
```

- **Models**: `chronos2`, `citras`, `moirai2`, `timesfm3`, `tirex2`, `tabpfn3` (pass `.ckpt` file for TabPFN).
- **Input role**: `--input-role fullshot` (default) or `pvfm`.

## Acknowledgements

We thank the authors of [Time-Series-Library](https://github.com/thuml/Time-Series-Library), **DAG**, [FusionSF](https://github.com/MAZiqing/FusionSF), and the external time-series foundation models for sharing their implementations.
