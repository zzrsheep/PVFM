"""Verify packaged SHA256 checksums and strictly load the original PVFM-3.9M weights."""

import argparse
import hashlib
import json
from pathlib import Path

from pvfm.runtime import load_model

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-missing-assets",
        action="store_true",
        help="Allow absent bulk Australian raw data in a Git checkout",
    )
    args = parser.parse_args()
    expected = json.loads((ROOT / "SHA256SUMS.json").read_text())
    assets = json.loads((ROOT / "ASSETS.json").read_text())["assets"]
    optional = {
        row["file"] for row in assets if row["file"].startswith("datasets/australia/")
    }
    missing = []
    for name, digest in expected.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(name)
        if args.allow_missing_assets and name in optional and not path.exists():
            missing.append(name)
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            raise ValueError("Checksum mismatch: " + name)
    profiles = json.loads((ROOT / "configs/evaluation_profiles.json").read_text())
    counts = {}
    for name, profile in profiles.items():
        path = ROOT / profile["checkpoint"]
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == profile["checkpoint_sha256"]
        )
        model, _ = load_model(path)
        counts[name] = sum(p.numel() for p in model.parameters())
        assert counts[name] == 3879252
    print(
        json.dumps(
            {
                "files_verified": len(expected) - len(missing),
                "missing_raw_assets": len(missing),
                "parameters": counts,
                "strict_load": "passed",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
