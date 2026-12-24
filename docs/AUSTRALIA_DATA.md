# Australian unseen cohort: full-shot training and frozen evaluation

This package includes **11 physical Australian unseen stations**, with the
station's available PV, historical weather, future weather, and metadata
needed to construct **train / validation / test** splits. It does not include
the 746-station PVFM pretraining corpus. The exported cohort was checked to
have zero intersection with that pretraining manifest.

The station CSVs and metadata are available in the
[Australian data release](https://github.com/zzrsheep/PVFM/releases/tag/australia-data-v1).
Follow the [download and verification steps](../README.md#31-download-and-verify-the-benchmark-data)
to install the bundle. A small [Bannerton prediction example](../examples/README.md)
is included in Git. The same station CSV bundle supplies full-shot baseline training, PVFM
evaluation and external-TSFM evaluation. The evaluation loader reconstructs
the inputs in memory using the original forecast origins and scaling rules.

The station list is `baselines/australia_stations.json`: Bannerton, Bomen,
Columboola, Gannawarra, Haughton Stage 1, Karadoc, Mugga Lane, Stubbo 1,
Wemen, Wollar, and Woolooga. Do not interpret these as a random sample of all
Australian PV stations or as a newly designed benchmark.

## Data lineage and redistribution

See [data licence, citations and preprocessing](../datasets/DATA_LICENSE.md)
for the source-specific permissions and attribution applicable to both the
full Australian dataset and the example.

PV measurements were obtained from public **Australian Energy Market
Operator (AEMO) NEM** dispatch/SCADA data. Retain AEMO attribution and the
station-level source notes shipped beside the data. AEMO's
[copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions)
apply to AEMO-owned public material, not confidential or third-party material.
Weather is sourced through **Open-Meteo**, whose data attribution/CC-BY-4.0
conditions are described in its [terms](https://open-meteo.com/en/terms).
Access/API service conditions and redistribution of downloaded data are not
the same thing. These are processed research exports, not untouched upstream
downloads, and providers do not endorse this package.

Source histories are in each `README.md`, `other_data.json`, and, where
present, `future_nwp_1h_linear_info.json`. Those records retain historical
source paths for provenance only. Runtime data locations are portable.
For example, Bannerton records use AEMO dispatch/SCADA material, a station
capacity entry and hourly-to-native weather processing; other stations' exact
date ranges and metadata are kept separately rather than assumed identical.

## Data and evaluation manifests

- `datasets/australia/<version>/<station>/`: station-level CSVs and metadata
  for the original full-shot loader. Different version folders preserve
  genuine differences in time-axis padding/weather files; they do not
  represent additional physical stations. Each job points to its own version.
- `datasets/australia_evaluation/` and `baselines/eval_windows/`: frozen
  evaluation manifests and test cutoff lists. `manifest.json` records station,
  C/H, weather columns, role and window count. Former NPZ filenames and hashes
  are retained as provenance for the archived input contract.

Raw CSV time series contain all splits. Only the original loader's train
partition is used for training/scaler fitting; validation selects checkpoints
and test is reserved for final scoring. Split ratios and original command
flags remain in the copied job/parser. This package does not relabel dropped
pretraining stations as zero-shot stations, re-sample test origins, or
interpolate missing PV to manufacture additional windows.

The in-memory station arrays contain test labels as well as inputs, because metrics need
labels. `model_inputs()` excludes `future_target`; external adapters follow
the same separation. Missingness is represented by masks (and NaNs in raw
native time-axis-padded files). Preserve these, capacity-factor scaling, and
the original per-station scaler treatment.

## Five tasks and contracts

The five tasks form the Australian subset of the regional forecasting
comparison: station-specific full-shot baselines, pretrained external TSFMs,
and zero-shot PVFM predictions on the unseen target stations. The regional
holdout checkpoint additionally excludes the entire Australian region during
pretraining.

| Manifest task | C/H in data points | C → H in hours |
|---|---|---|
| `1h_C24_H6` | 24 / 6 | 24 → 6 |
| `1h_C72_H24` | 72 / 24 | 72 → 24 |
| `1h_C336_H168` | 336 / 168 | 336 → 168 |
| `15min_C64_H16` | 64 / 16 | 16 → 4 |
| `15min_C96_H24` | 96 / 24 | 24 → 6 |

No 15min 96h→24h task is included. The prepared `pvfm` role preserves the
released PVFM-3.9M checkpoint's hourly full-shot-origin-aligned cache inputs and
native-15min verified replay inputs. The `fullshot` role preserves verified
per-station full-shot prepared arrays for the external-model runner. The
hourly weather normalization differs slightly between roles because the
original PVFM cache standardized float32 data while full-shot processing
standardized float64 data before casting to float32.

### Reconstructing the evaluation inputs

`australia.py` selects the archived station CSV version for each task. It
aligns weather to the PV timestamps, divides kW by the station capacity,
fits separate historical and NWP weather scalers on the first 70% of the
station's time axis, and constructs the calendar and site features. The
fixed UTC offset is derived from the station's timezone at its first PV
timestamp, matching the original station cache. It then selects the exact
forecast origins from the supplied CSV manifests and checks window counts,
time continuity and observed data coverage. Native 15-minute tasks use the
already aligned weather CSVs and the verified full-shot scaling convention.
The original hourly full-shot role retains its test-partition slicing.

The CSV reconstruction was checked against the original hourly cache and
verified full-shot replay for all 110 role/station/task contracts. Power
labels, cutoffs, calendar features, site features and consumed masks match;
the largest absolute difference in a weather value was 1.5e-8. See
[input parity report](../verification/australia_csv_parity.json).

The Australia hold-out profile is separately bound in
`configs/evaluation_profiles.json`. Its manifest is
`datasets/australia_holdout_evaluation/manifest.json`. All 55 station/task
input sets were checked against the original hourly hold-out loader and the
native-15min full-shot replay. Both checkpoints use the verified shared PVFM
input contract. The holdout checkpoint is separately bound by SHA256.

The current main paper's 15min/4h common-68 cohort contains only four of these
Australian sites. This package's **11-site regional** average must not be
labelled that common-68 table's Australian slice. Baseline families with
shorter-context interfaces retain their original archived commands; the
canonical evaluation C/H does not retroactively change those architectures.

## What can and cannot be reproduced

You can train the included full-shot baselines from scratch on these 11
targets and score their predictions in capacity-factor units on common Q9.
The released PVFM checkpoints can be evaluated using the same station CSVs.
All six external TSFM adapters use those CSVs too and require their upstream
packages and weights.

Four complete baseline groups (11 Australian sites each, seed 2021) were
retrained after packaging: three match all five station metrics exactly;
iTransformer-TC 15min/4h differs slightly and remains explicitly unresolved.
See `reference/baseline_reproduction/`. Earlier bounded audits are in
`verification/australia_report.json`; that earlier report predates the
44 full runs. Some external historical hourly weather contracts differ;
see `BASELINES.md` before comparing numbers.
GPU training is not promised bitwise deterministic across environments.

The NWP files are archived **valid-time** covariates. The package does not
prove they were available at each operational forecast issue time. Original
1h→15min weather handling is retained, not relabelled as native 15-minute
forecast production. No new data-quality or operational-vintage claim is
introduced by exporting these experiments.
