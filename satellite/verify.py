"""Check satellite assets and run one CPU forecast."""

import json
from pathlib import Path
import torch
from verify import verify_assets
from .checkpoint import DEFAULT_CHECKPOINT, load_model
from .data import synthetic_batch, model_inputs


def main():
    root = Path(__file__).resolve().parents[1]
    assets = json.loads((root / "ASSETS.json").read_text())["assets"]
    verified, _ = verify_assets(row for row in assets if row["file"].startswith("satellite/"))
    if DEFAULT_CHECKPOINT.relative_to(root).as_posix() not in verified:
        raise ValueError("Satellite checkpoint missing from ASSETS.json")
    model, payload = load_model()
    with torch.no_grad():
        prediction = model(**model_inputs(synthetic_batch(1), "cpu"))
    assert prediction.shape == (1, 4, 1) and torch.isfinite(prediction).all()
    print(
        json.dumps(
            {
                "verified_files": len(verified),
                "strict_load": "passed",
                "synthetic_forward": "passed",
                "adaptation_step": payload["adaptation_step"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
