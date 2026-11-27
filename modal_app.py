"""Run the Murang'a crop-model baseline on Modal.com GPUs.

Setup (one time):
    uv pip install --python .venv/bin/python -e ".[modal]"
    .venv/bin/modal setup          # browser login, stores ~/.modal.toml

Download the 11.8 GB baseline dataset into a persistent Modal Volume:
    .venv/bin/modal run modal_app.py::download_baseline

Train on an A10G (edit the gpu= decorator for T4 / L4 / A100):
    .venv/bin/modal run modal_app.py::train --epochs 30

Continue from the latest checkpoint (epochs is the new total):
    .venv/bin/modal run modal_app.py::train --epochs 60 --resume

Run a full validation pass and print metrics:
    .venv/bin/modal run modal_app.py::evaluate

Or via the local entrypoint:
    .venv/bin/modal run modal_app.py --action download
    .venv/bin/modal run modal_app.py --action train --epochs 30
    .venv/bin/modal run modal_app.py --action resume --epochs 60
    .venv/bin/modal run modal_app.py --action evaluate

Logs/checkpoints persist in the "muranga-outputs" Volume. Download them with:
    .venv/bin/modal volume get muranga-outputs / ./outputs_modal

Publish the trained baseline to Hugging Face (needs a Modal secret named "huggingface"
containing HF_TOKEN):
    .venv/bin/modal run modal_app.py::upload_hf
"""

import re
import subprocess
from pathlib import Path

import modal

APP_NAME = "muranga-crop"
REPO_MOUNT = "/root/eomodel"
DATA_DIR = "/data/multicrop"
OUT_DIR = "/outputs"
HF_REPO = "keya254/EO-Model-Prithvi"

MODEL_CARD = """---
library_name: terratorch
tags:
  - remote-sensing
  - crop-classification
  - prithvi
  - semantic-segmentation
  - terratorch
license: apache-2.0
---

# Prithvi-EO-2.0-300M crop classification baseline

Fine-tuned **Prithvi-EO-2.0-300M-TL** with a UperNet decoder on the public
IBM/NASA multi-temporal crop classification dataset (13 classes, 6 HLS bands,
3 dates, 30 m). Trained for 60 epochs on a single NVIDIA A10G via Modal.

## Results (validation split)

| Metric | Epoch 29 | Epoch 39 | Epoch 49 |
| --- | --- | --- | --- |
| Loss | 1.242 | 1.245 | **1.231** |
| mIoU | 0.335 | **0.358** | 0.358 |
| F1 | 0.499 | **0.525** | 0.524 |
| Pixel accuracy | 0.508 | 0.533 | **0.535** |

## Files

- `multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt` - full Lightning checkpoint (best val loss)
- `multicrop_300m_tl/version_1/checkpoints/epoch=49_state_dict.ckpt` - model weights only
- `multicrop_300m_tl/version_1/*.yaml` - resolved training config
- `multicrop_300m_tl/version_1/events.out.tfevents.*` - TensorBoard logs

## Usage

```python
from terratorch.tasks import SemanticSegmentationTask

task = SemanticSegmentationTask.load_from_checkpoint(
    "multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt",
    map_location="cpu",
)
model = task.model.eval()
```

Reproduce with the training code: https://github.com/keya254/EO-Model-Prithvi
"""

# CUDA base image already ships torch; install the TerraTorch stack on top.
image = (
    modal.Image.from_registry("pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime")
    .pip_install(
        "numpy>=2.2",
        "brotli>=1.2.0",
        "terratorch==1.2.11",
        "lightning",
        "rasterio",
        "rioxarray",
        "pystac-client",
        "stackstac",
        "huggingface_hub",
        "pandas",
        "matplotlib",
        "scikit-learn",
    )
    .add_local_dir(
        ".",
        remote_path=REPO_MOUNT,
        ignore=[
            ".venv",
            ".git",
            "data",
            "outputs",
            "outputs_hf",
            "outputs_modal",
            "**/*.ckpt",
            "**/__pycache__",
        ],
    )
)

data_vol = modal.Volume.from_name("muranga-data", create_if_missing=True)
out_vol = modal.Volume.from_name("muranga-outputs", create_if_missing=True)
hf_cache_vol = modal.Volume.from_name("muranga-hf-cache", create_if_missing=True)

app = modal.App(APP_NAME)


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=2 * 60 * 60,
    retries=2,
)
def download_baseline(split: str = "both") -> str:
    """Download + extract the public HLS crop dataset into the data Volume."""
    cmd = [
        "python",
        f"{REPO_MOUNT}/scripts/download_baseline_data.py",
        "--out",
        DATA_DIR,
        "--split",
        split,
    ]
    subprocess.run(cmd, cwd=REPO_MOUNT, check=True)
    data_vol.commit()
    return f"Dataset ready at {DATA_DIR} (split={split})"


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=30 * 60,
)
def fix_layout() -> str:
    """Flatten nested chip dirs and drop macOS AppleDouble files in the data Volume."""
    import shutil
    from pathlib import Path

    root = Path(DATA_DIR)
    for split in ("training", "validation"):
        dest = root / f"{split}_chips"
        if not dest.is_dir():
            continue
        for junk in list(dest.rglob("._*")):
            junk.unlink()
        nested = dest / f"{split}_chips"
        if nested.is_dir():
            for item in list(nested.iterdir()):
                if item.name.startswith("._"):
                    item.unlink()
                else:
                    shutil.move(str(item), str(dest / item.name))
            nested.rmdir()
    data_vol.commit()
    return f"Repaired layout under {DATA_DIR}"


def latest_checkpoint(root: str = OUT_DIR) -> tuple[str | None, int]:
    """Return the full Lightning checkpoint with the highest epoch, if any."""
    best, best_epoch = None, -1
    for path in Path(root).rglob("epoch=*.ckpt"):
        if path.name.endswith("_state_dict.ckpt"):
            continue
        match = re.search(r"epoch=(\d+)", path.name)
        if match and int(match.group(1)) > best_epoch:
            best, best_epoch = str(path), int(match.group(1))
    return best, best_epoch


@app.function(
    image=image,
    gpu="A10G",  # 24 GB. Swap for "T4" (16 GB, cheaper) or "A100" if needed.
    volumes={
        "/data": data_vol,
        "/outputs": out_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    timeout=8 * 60 * 60,
)
def train(
    epochs: int = 30,
    config: str = "configs/multicrop_300m_tl.yaml",
    batch_size: int = 8,
    resume: bool = False,
) -> str:
    """Fine-tune Prithvi-EO-2.0-300M-TL headless on a Modal GPU.

    Set ``resume=True`` to continue from the highest-epoch checkpoint in the
    outputs Volume (``epochs`` is the new total, not an increment).
    """
    data_vol.reload()
    out_vol.reload()
    hf_cache_vol.reload()
    cmd = [
        "terratorch",
        "fit",
        "-c",
        f"{REPO_MOUNT}/{config}",
        "--data.init_args.data_root",
        DATA_DIR,
        "--data.init_args.batch_size",
        str(batch_size),
        "--trainer.default_root_dir",
        OUT_DIR,
        "--trainer.logger.init_args.save_dir",
        OUT_DIR,
        "--trainer.max_epochs",
        str(epochs),
        "--trainer.devices",
        "1",
    ]
    if resume:
        checkpoint, last_epoch = latest_checkpoint()
        if checkpoint is None:
            print("No checkpoint found; starting training from scratch")
        else:
            if epochs <= last_epoch:
                raise ValueError(f"--epochs must be greater than {last_epoch} when resuming")
            print(f"Resuming from {checkpoint} (epoch {last_epoch})")
            cmd += ["--ckpt_path", checkpoint]
    subprocess.run(cmd, cwd=REPO_MOUNT, check=True)
    out_vol.commit()
    hf_cache_vol.commit()
    return f"Training finished for {config} ({epochs} epochs)"


@app.function(
    image=image,
    gpu="A10G",
    volumes={
        "/data": data_vol,
        "/outputs": out_vol,
        "/root/.cache/huggingface": hf_cache_vol,
    },
    timeout=2 * 60 * 60,
)
def evaluate(
    config: str = "configs/multicrop_300m_tl.yaml",
    batch_size: int = 8,
    checkpoint: str = "",
) -> str:
    """Run a full validation pass for the latest (or given) checkpoint."""
    data_vol.reload()
    out_vol.reload()
    hf_cache_vol.reload()
    if not checkpoint:
        checkpoint, _ = latest_checkpoint()
    if not checkpoint:
        raise FileNotFoundError(f"No checkpoint found under {OUT_DIR}")
    cmd = [
        "terratorch",
        "validate",
        "-c",
        f"{REPO_MOUNT}/{config}",
        "--data.init_args.data_root",
        DATA_DIR,
        "--data.init_args.batch_size",
        str(batch_size),
        "--trainer.devices",
        "1",
        "--ckpt_path",
        checkpoint,
    ]
    subprocess.run(cmd, cwd=REPO_MOUNT, check=True)
    return f"Validation finished for {checkpoint}"


@app.function(
    image=image,
    volumes={"/outputs": out_vol},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=2 * 60 * 60,
)
def upload_hf(repo_id: str = HF_REPO) -> str:
    """Upload the latest checkpoint, configs and logs to a Hugging Face model repo."""
    from huggingface_hub import HfApi, create_repo

    checkpoint, epoch = latest_checkpoint()
    if checkpoint is None:
        raise FileNotFoundError(f"No checkpoint found under {OUT_DIR}")

    api = HfApi()
    create_repo(repo_id, repo_type="model", exist_ok=True, private=False)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=OUT_DIR,
        allow_patterns=[
            "*.yaml",
            "*events.out.tfevents.*",
            f"*epoch={epoch}*.ckpt",
        ],
        commit_message=f"Upload Prithvi-EO-2.0-300M crop baseline (epoch {epoch})",
    )
    api.upload_file(
        path_or_fileobj=MODEL_CARD.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Update model card",
    )
    return f"Uploaded epoch {epoch} to https://huggingface.co/{repo_id}"


@app.local_entrypoint()
def main(
    action: str = "download",
    epochs: int = 30,
    split: str = "both",
    resume: bool = False,
) -> None:
    if action == "download":
        print(download_baseline.remote(split=split))
    elif action == "train":
        print(train.remote(epochs=epochs, resume=resume))
    elif action == "resume":
        print(train.remote(epochs=epochs, resume=True))
    elif action == "evaluate":
        print(evaluate.remote())
    elif action == "upload":
        print(upload_hf.remote())
    else:
        raise ValueError(
            f"Unknown action: {action!r} (use 'download', 'train', 'resume', 'evaluate' or 'upload')"
        )
