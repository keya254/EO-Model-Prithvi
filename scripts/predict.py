"""Predict crop classes for one multi-temporal HLS chip.

Input: an 18-band ``*_merged.tif`` (3 dates x 6 bands). Band order per date must be
``BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2``.

Outputs, written next to the input by default:
    <stem>_pred.tif   uint8 class ids (0..N-1) with a colour table
    <stem>_pred.png   RGB preview + coloured prediction + legend

Example:
    .venv/bin/hf download keya254/EO-Model-Prithvi \\
        multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt --local-dir outputs_hf

    .venv/bin/python scripts/predict.py \\
        --checkpoint outputs_hf/multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt \\
        --input data/multicrop/validation_chips/chip_142_475_merged.tif \\
        --dates 2019-05-01,2019-07-01,2019-09-01
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import rioxarray  # noqa: F401
import torch
import torch.nn.functional as F
from einops import rearrange
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.transform import Affine

from terratorch.datasets import MultiTemporalCropClassification
from terratorch.tasks import SemanticSegmentationTask

BANDS = ("BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2")
DEFAULT_CHECKPOINT = (
    "outputs_hf/multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt"
)

PALETTE = [
    "#3d8f3d",  # Natural Vegetation
    "#14532d",  # Forest
    "#f4d03f",  # Corn
    "#7bb661",  # Soybeans
    "#5dade2",  # Wetlands
    "#a6a6a6",  # Developed / Barren
    "#2e86c1",  # Open Water
    "#d4ac0d",  # Winter Wheat
    "#ca6f1e",  # Alfalfa
    "#af7ac5",  # Fallow / Idle Cropland
    "#f5b7b1",  # Cotton
    "#e67e22",  # Sorghum
    "#e74c3c",  # Other
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Path to an 18-band *_merged.tif chip")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="Lightning .ckpt (not the state_dict file)")
    parser.add_argument("--config", default="configs/multicrop_300m_tl.yaml",
                        help="Training config used to rebuild the model (avoids re-downloading the backbone)")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: same as input)")
    parser.add_argument("--date", "--dates", dest="dates", default=None,
                        help="Three comma-separated ISO dates for the three timesteps")
    parser.add_argument("--classes-yaml", default=None,
                        help="Optional YAML with a 'classes' mapping (e.g. configs/muranga_classes.yaml)")
    parser.add_argument("--size", type=int, default=224,
                        help="Run inference at size x size, then resize back (default: 224)")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    # Some remote-sensing ops fall back or hang on MPS; require --device mps explicitly.
    return torch.device("cpu")


def parse_dates(value: str | None) -> list[list[float]]:
    if value is None:
        print("Warning: --dates not given; falling back to 2020-04-01, 2020-07-01, 2020-10-01")
        return [[2020, 91], [2020, 182], [2020, 274]]
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 3:
        raise ValueError("--dates must contain exactly three comma-separated dates")
    import pandas as pd

    coords = []
    for part in parts:
        ts = pd.Timestamp(part)
        coords.append([ts.year, ts.dayofyear - 1])
    return coords


def load_class_names(classes_yaml: str | None, task: SemanticSegmentationTask) -> list[str]:
    if classes_yaml:
        import yaml

        with open(classes_yaml) as f:
            data = yaml.safe_load(f)
        classes = data.get("classes", data)
        if isinstance(classes, dict):
            return [classes[k] for k in sorted(classes, key=lambda x: int(x))]
        return list(classes)

    hparams_names = task.hparams.get("class_names")
    if hparams_names:
        return list(hparams_names)
    return list(MultiTemporalCropClassification.class_names)


def center_latlon(data) -> tuple[float, float]:
    if data.rio.crs is None:
        print("Warning: input has no CRS; using (0, 0) for the location encoding")
        return 0.0, 0.0
    px = data.rio.width // 2
    py = data.rio.height // 2
    point = data.isel(band=0, x=slice(px, px + 1), y=slice(py, py + 1))
    point = point.rio.reproject("EPSG:4326")
    return float(point.y[0]), float(point.x[0])


def make_rgb(array: np.ndarray, timestep: int = 1) -> np.ndarray:
    offset = timestep * len(BANDS)
    rgb = np.stack([array[offset + 2], array[offset + 1], array[offset + 0]], axis=-1)
    rgb = rgb.astype("float32")
    lo, hi = np.percentile(rgb, [2, 98])
    return np.clip((rgb - lo) / max(hi - lo, 1e-6), 0, 1)


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    checkpoint = Path(args.checkpoint)

    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"{checkpoint} not found. Download the full checkpoint with:\n"
            f"  .venv/bin/hf download keya254/EO-Model-Prithvi "
            f"multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt --local-dir outputs_hf"
        )
    if "state_dict" in checkpoint.name:
        raise ValueError("Use the full epoch=49.ckpt; the *_state_dict.ckpt file cannot rebuild the Lightning task")

    device = resolve_device(args.device)
    print(f"Loading {checkpoint} on {device}")
    import yaml

    with open(args.config) as f:
        config = yaml.safe_load(f)
    model_args = dict(config["model"]["init_args"]["model_args"])
    # The checkpoint already contains the trained weights; skip the pretrained download.
    model_args["backbone_pretrained"] = False
    task = SemanticSegmentationTask.load_from_checkpoint(
        str(checkpoint), map_location="cpu", model_args=model_args
    )
    model = task.model.to(device).eval()
    num_classes = int(task.hparams["model_args"]["num_classes"])
    class_names = load_class_names(args.classes_yaml, task)
    if len(class_names) != num_classes:
        print(f"Warning: {len(class_names)} class names for {num_classes} classes; using generic names")
        class_names = [f"class_{i}" for i in range(num_classes)]

    data = rioxarray.open_rasterio(input_path, masked=True)
    data = data.fillna(0)
    height, width = data.rio.height, data.rio.width
    crs = data.rio.crs
    transform = data.rio.transform()
    if crs is None:
        transform = Affine.identity()

    array = data.to_numpy()
    n_timesteps = array.shape[0] // len(BANDS)
    if array.shape[0] != n_timesteps * len(BANDS) or n_timesteps != 3:
        raise ValueError(
            f"Expected 18 bands (3 dates x 6 bands), got {array.shape[0]} bands"
        )

    image = rearrange(array.astype("float32"), "(time channels) h w -> channels time h w", channels=len(BANDS))
    image = torch.from_numpy(image).unsqueeze(0)

    if args.size and (height != args.size or width != args.size):
        flat = image.reshape(1, len(BANDS) * n_timesteps, height, width)
        flat = F.interpolate(flat, size=(args.size, args.size), mode="bilinear", align_corners=False)
        image = flat.reshape(1, len(BANDS), n_timesteps, args.size, args.size)

    lat, lon = center_latlon(data)
    temporal_coords = torch.tensor([parse_dates(args.dates)], dtype=torch.float32)
    location_coords = torch.tensor([[lat, lon]], dtype=torch.float32)

    with torch.no_grad():
        output = model(
            image.to(device),
            location_coords=location_coords.to(device),
            temporal_coords=temporal_coords.to(device),
        )
        logits = output.output if hasattr(output, "output") else output
        prediction = logits.argmax(dim=1).cpu()

    if prediction.shape[-2:] != (height, width):
        prediction = F.interpolate(
            prediction.unsqueeze(1).float(), size=(height, width), mode="nearest"
        ).squeeze(1)
    prediction = prediction[0].numpy().astype("uint8")

    out_dir = Path(args.out_dir) if args.out_dir else input_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.name.replace("_merged.tif", "").replace(".tif", "")
    out_tif = out_dir / f"{stem}_pred.tif"
    out_png = out_dir / f"{stem}_pred.png"

    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": "uint8",
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
    }
    with rasterio.open(out_tif, "w", **profile) as dst:
        dst.write(prediction, 1)
        dst.write_colormap(
            1, {i: tuple(int(PALETTE[i % len(PALETTE)].lstrip("#")[j:j + 2], 16) for j in (0, 2, 4))
                for i in range(num_classes)}
        )

    colors = [PALETTE[i % len(PALETTE)] for i in range(num_classes)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    axes[0].imshow(make_rgb(array))
    axes[0].set_title("RGB (middle date)")
    axes[0].axis("off")
    axes[1].imshow(prediction, cmap=ListedColormap(colors), vmin=-0.5, vmax=num_classes - 0.5)
    axes[1].set_title("Prediction")
    axes[1].axis("off")
    handles = [Patch(color=colors[i], label=f"{i}: {class_names[i]}") for i in range(num_classes)]
    axes[1].legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, frameon=False)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Wrote {out_tif}")
    print(f"Wrote {out_png}")
    print(f"Predicted classes: {sorted(np.unique(prediction).tolist())}")


if __name__ == "__main__":
    main()
