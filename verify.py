"""Check benchmark data and load both PVFM checkpoints."""

import argparse
import hashlib
import json
from pathlib import Path

from pvfm.runtime import load_model

ROOT = Path(__file__).resolve().parent


def verify_assets(assets, allow_missing=False):
    verified = {}
    missing = []
    seen = set()
    for row in assets:
        name = row["file"]
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or path in seen or Path(name).is_absolute():
            raise ValueError(f"Invalid or duplicate asset: {name}")
        seen.add(path)
        raw = path.is_relative_to(ROOT / "datasets/australia")
        if allow_missing and raw and not path.exists():
            missing.append(name)
            continue
        if path.stat().st_size != row["bytes"]:
            raise ValueError("Size mismatch: " + name)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != row["sha256"]:
            raise ValueError("Checksum mismatch: " + name)
        verified[name] = digest
    return verified, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-missing-assets",
        action="store_true",
        help="Allow absent bulk Australian raw data in a Git checkout",
    )
    args = parser.parse_args()
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    verified, missing = verify_assets(assets, args.allow_missing_assets)
    profiles = json.loads((ROOT / "configs/evaluation_profiles.json").read_text())
    counts = {}
    for name, profile in profiles.items():
        path = ROOT / profile["checkpoint"]
        if verified.get(profile["checkpoint"]) != profile["checkpoint_sha256"]:
            raise ValueError("Missing or incorrect checkpoint: " + name)
        model, _ = load_model(path)
        counts[name] = sum(p.numel() for p in model.parameters())
        if counts[name] != 3879252:
            raise ValueError("Unexpected parameter count: " + name)
    print(
        json.dumps(
            {
                "files_verified": len(verified),
                "missing_raw_assets": len(missing),
                "parameters": counts,
                "strict_load": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
