# Data scope: Australian target stations only

The supplied forecast data is limited to the **11 Australian unseen stations**
listed in `baselines/australia_stations.json`. Their PV, weather and metadata
are packaged separately under `datasets/australia/`, including the target-site training, validation
and test periods required for full-shot baseline retraining.

The Git checkout includes a small [Bannerton prediction example](../examples/README.md)
with historical power, historical weather and archived NWP.

No Hong Kong or UK demonstration windows and no PVFM pretraining corpus are
distributed. The synthetic training/test fixtures contain no observations.

The evaluation loader builds model inputs from the Australian station CSVs
and frozen forecast-origin manifests. It implements the archived PVFM and
full-shot scaling conventions and validates every selected window. The same
station CSV bundle supports baseline training and checkpoint evaluation.

See [AUSTRALIA_DATA.md](AUSTRALIA_DATA.md) for sources, provider attribution,
five-task definitions and the difference between raw and prepared data.
See [METRICS.md](METRICS.md) for the common-Q9 scoring convention.
