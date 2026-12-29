# Satellite-Enhanced PVFM

Optional add-on attaching a satellite image encoder (`621K` params) to a frozen 3.9M PVFM backbone for **hourly 16h → 4h** `q50` forecasting. Run all commands from the parent repository root using the parent `requirements.txt`.

- **Checkpoint**: `satellite/checkpoints/satellite_forecaster.pt` (step-2,500 inference export, backbone + adapter).
- **Inputs**: PV history + historical satellite frames (`4 × 64 × 64`, `8 × 8` patches) + 6 future NWP variables.

## Quick Checks

```bash
python -m satellite.verify
python -m pytest -q satellite/tests
python -m satellite.evaluate --synthetic --device cpu --output outputs/satellite_smoke_eval
python -m satellite.train --synthetic --device cpu --stop-after 2 --output outputs/satellite_smoke_train
```

## Evaluate & Train on Aligned Data

Supply pre-aligned `.npz` shards with a `manifest.json` (`format: satellite_windows_v1`, `split: train|val|test`, `shards: [{file, samples, sha256}]`):

```bash
# Paired ON/OFF evaluation
python -m satellite.evaluate --manifest data/satellite/test/manifest.json \
  --device cuda --batch-size 32 --output outputs/satellite_test

# Adapter training (2 GPUs, 5k steps)
torchrun --standalone --nproc_per_node=2 -m satellite.train \
  --train-manifest data/satellite/train/manifest.json \
  --val-manifest data/satellite/val/manifest.json \
  --device cuda --num-workers 4 --output outputs/satellite_adaptation
```

See `satellite/data.py` for the `.npz` shard and `manifest.json` schema.
