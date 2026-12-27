"""Zip the images and object labels for training in Google Colab."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from _bootstrap import ROOT

import yaml

from src.sim.dataset_config import load_dataset_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(r"C:\carla_av\data\objects_v1.zip"))
    args = parser.parse_args()
    root = load_dataset_config(ROOT / "configs" / "dataset.yaml").root
    data = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))
    data["path"] = "/content/data"
    with zipfile.ZipFile(args.output, "w", zipfile.ZIP_STORED) as archive:  # JPEGs do not shrink
        archive.writestr("data.yaml", yaml.safe_dump(data, sort_keys=False))
        for kind in ("images", "labels"):
            for path in sorted((root / kind).rglob("*")):
                if path.is_file() and path.suffix in (".jpg", ".txt"):
                    archive.write(path, path.relative_to(root).as_posix())
    print(f"{args.output} ({args.output.stat().st_size / 2**20:.0f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
