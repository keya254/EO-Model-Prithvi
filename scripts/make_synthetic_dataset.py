"""Create a tiny random dataset in the TerraTorch MultiTemporalCropClassification layout.

Used only to smoke-test the training pipeline on CPU without downloading the
11.8 GB HLS baseline dataset. The layout matches the real one exactly, so the
same configs work once real Murang'a chips are available.

    python scripts/make_synthetic_dataset.py --out data/synthetic
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

BANDS = ["BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"]
N_BANDS = len(BANDS)
TIMESTEPS = 3
NUM_CLASSES = 13
SIZE = 64


def write_tif(path: Path, array: np.ndarray, dtype: str, crs: str, transform) -> None:
    array = array.astype(dtype)
    count, height, width = array.shape
    with rasterio.open(
        path, "w", driver="GTiff", height=height, width=width,
        count=count, dtype=dtype, crs=crs, transform=transform,
    ) as dst:
        dst.write(array)


def make_split(root: Path, split_name: str, n_chips: int, rng: np.random.Generator) -> list[str]:
    chips_dir = root / f"{split_name}_chips"
    chips_dir.mkdir(parents=True, exist_ok=True)
    transform = from_origin(37.15, -0.72, 0.001, 0.001)
    ids = []
    for i in range(n_chips):
        chip_id = f"chip_{split_name}_{i:03d}"
        ids.append(chip_id)
        image = rng.random((TIMESTEPS * N_BANDS, SIZE, SIZE)).astype("float32")
        mask = rng.integers(1, NUM_CLASSES + 1, size=(1, SIZE, SIZE)).astype("uint8")
        write_tif(chips_dir / f"{chip_id}_merged.tif", image, "float32", "EPSG:4326", transform)
        write_tif(chips_dir / f"{chip_id}.mask.tif", mask, "uint8", "EPSG:4326", transform)
    (root / f"{split_name}_data.txt").write_text("\n".join(ids) + "\n")
    return ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic")
    parser.add_argument("--train", type=int, default=2)
    parser.add_argument("--val", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    train_ids = make_split(root, "training", args.train, rng)
    val_ids = make_split(root, "validation", args.val, rng)

    rows = []
    for chip_id in train_ids + val_ids:
        rows.append({
            "chip_id": chip_id,
            "first_img_date": "2023-03-15",
            "middle_img_date": "2023-05-01",
            "last_img_date": "2023-06-20",
        })
    pd.DataFrame(rows).to_csv(root / "chips_df.csv", index=False)

    print(f"Wrote synthetic dataset to {root.resolve()}")
    print(f"  training chips: {len(train_ids)}, validation chips: {len(val_ids)}")


if __name__ == "__main__":
    main()
