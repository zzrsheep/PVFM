# Independent repository and large assets

This directory is a verified copy of the curated reproduction package,
not a move/delete of the original research workspace. It intentionally
excludes old Git history, duplicate extracted releases, temporary training
checkpoints, caches and logs. Final validation CSV/JSON reports are retained.
Private source-machine paths and archived shell commands are not distributed.
Provenance retains neutral source identifiers and hashes, not personal paths.
Use the portable entry points from the repository root.

## Weights

| Profile | File | Scope |
|---|---|---|
| `all_region` (default) | `checkpoints/pvfm.pt` | Target stations excluded, other Australia sites included |
| `australia_holdout` | `checkpoints/pvfm_holdout.pt` | All Australia sites excluded |

All active tensors are identical to their respective final 80k Q11 models.
Unused calendar and scalar-head tensors are omitted; see the model card.
Neither includes optimizer state, sampler state or pretraining observations.
`configs/evaluation_profiles.json` binds weights to frozen inputs.
`reference/australia_holdout/common_q9_task_metrics.csv` is the correct
five-task common-Q9 reference for the second profile. Do not substitute the
legacy Q11 hourly AQL/CRPS values in `reference/australia_archived/`.

## Git versus assets

Both PVFM inference checkpoints are tracked in Git. The local reproduction
package also includes Australian raw train/val/test data. `.gitignore` excludes
other top-level checkpoints, bulk raw data, prepared arrays, runtime outputs
and `dist/`. A Git checkout includes the weights, a small prediction example
and frozen manifests; full-shot
baseline training and full-package verification require the raw data assets.
No Hong Kong or UK demonstration data is included. The frozen evaluation
manifests also preserve the former array filenames and hashes for provenance.
The station CSVs suffice to reconstruct the evaluation inputs in memory.

The [Australian data release](https://github.com/zzrsheep/PVFM/releases/tag/australia-data-v1)
contains the station CSVs, metadata and data attribution. Extract the archive
from the repository root following the [download instructions](../README.md#31-download-and-verify-the-benchmark-data).
`ASSETS.json` records the relative paths, sizes and SHA256 checksums of the
weights and station files.

## Verify after copying

From the directory containing this README and `verify.py`:

```bash
python verify.py --allow-missing-assets
python examples/predict.py
python -m pytest tests -q -p no:cacheprovider --basetemp outputs/test_tmp
python evaluate_australia.py --model-profile australia_holdout \
  --station Bannerton --limit-windows 2 --output outputs/holdout_smoke
```

Use `python verify.py` without flags to require the entire raw data bundle.
The evaluation smoke command requires the Australian CSV bundle, as do the
data-dependent tests. With those assets present, the smoke command runs all
five tasks on CPU. The loader reads the original forecast-origin manifests
and reconstructs the model inputs without a separate NPZ download.
For complete scores remove
the station/window limits; use `--device cuda` if available. Test/output
directories must be new. No evaluation command initiates training.
