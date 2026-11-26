"""Download and extract the public Prithvi multi-temporal crop baseline dataset.

Dataset: ibm-nasa-geospatial/multi-temporal-crop-classification (~11.8 GB)
Layout produced under --out:
    <out>/training_chips/*_merged.tif, *.mask.tif
    <out>/validation_chips/*_merged.tif, *.mask.tif
    <out>/training_data.txt, validation_data.txt, chips_df.csv

    python scripts/download_baseline_data.py --out data/multicrop
    python scripts/download_baseline_data.py --out data/multicrop --split validation
"""

import argparse
import tarfile
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "ibm-nasa-geospatial/multi-temporal-crop-classification"
METADATA = ["training_data.txt", "validation_data.txt", "chips_df.csv"]


def extract(tgz: Path, dest: Path) -> None:
    print(f"Extracting {tgz.name} -> {dest}")
    with tarfile.open(tgz) as tar:
        # Drop macOS AppleDouble entries and always place a single top-level
        # folder's contents directly under dest's parent (i.e. the data root).
        members = [m for m in tar.getmembers() if not Path(m.name).name.startswith("._")]
        top_level = {m.name.split("/")[0] for m in members}
        if top_level == {dest.name}:
            tar.extractall(dest.parent, members=members)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            tar.extractall(dest, members=members)
    for junk in dest.rglob("._*"):
        junk.unlink()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/multicrop")
    parser.add_argument("--split", choices=["train", "validation", "both"], default="both")
    parser.add_argument("--keep-raw", action="store_true", help="Keep downloaded .tgz archives")
    args = parser.parse_args()

    out = Path(args.out)
    raw = out / "_raw"
    out.mkdir(parents=True, exist_ok=True)

    splits = ["train", "validation"] if args.split == "both" else [args.split]
    patterns = list(METADATA)
    for s in splits:
        folder = "training" if s == "train" else "validation"
        patterns += [f"{folder}_chips.tgz", f"{folder}_data.txt"]

    print(f"Downloading {REPO} ({', '.join(patterns)})")
    snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=str(raw), allow_patterns=patterns)

    for fname in METADATA:
        src = raw / fname
        if src.exists():
            (out / fname).write_bytes(src.read_bytes())

    for s in splits:
        folder = "training" if s == "train" else "validation"
        tgz = raw / f"{folder}_chips.tgz"
        extract(tgz, out / f"{folder}_chips")
        if not args.keep_raw:
            tgz.unlink(missing_ok=True)

    print("Done. Dataset root:", out.resolve())


if __name__ == "__main__":
    main()
