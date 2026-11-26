# Murang'a Crop-Mapping (Prithvi-EO-2.0)

Phase 1 pilot: fine-tune **Prithvi-EO-2.0-300M-TL** + UperNet to map crop / land-cover
classes across Murang'a County from 3-date HLS time series (6 bands at 30 m).
Phase 2 (crop suitability / recommendations) is a separate tabular/GIS model and is
**not** part of this repo yet.

Planning document: [`Murang'a Prithvi Crop-Mapping Recommendation Plan.md`](Murang’a%20Prithvi%20Crop-Mapping%20Recommendation%20Plan.md)

## Summary

This repo fine-tunes **Prithvi-EO-2.0-300M-TL + UperNet** to map 13 crop / land-cover
classes from 3-date HLS time series (6 bands at 30 m). It contains the TerraTorch
configs, data download/prep scripts, and a Modal app for GPU training with persistent
volumes.

- Code: <https://github.com/keya254/EO-Model-Prithvi>
- Weights + model card: <https://huggingface.co/keya254/EO-Model-Prithvi>
- Best baseline (30 epochs, A10G): **mIoU 0.335 · F1 0.499 · pixel accuracy 0.508**

## Status

- [x] Python env (`.venv`, Python 3.11) with torch + TerraTorch
- [x] Official baseline config (`configs/multicrop_300m_tl.yaml`)
- [x] End-to-end pipeline verified on CPU (`configs/synthetic_smoke.yaml`, 305M params)
- [x] Murang'a 13-class config and class list
- [x] Modal.com GPU training app (`modal_app.py`)
- [x] Download the real HLS baseline data and run a 30-epoch GPU baseline
- [ ] Build the Murang'a HLS/Sentinel-2 seasonal composites + field labels
- [ ] Fine-tune + spatially-independent validation

## Hardware reality

This machine is an **Intel i7 Mac, CPU only, 16 GB RAM** (newest torch wheel is 2.2.2,
no CUDA, no MPS). CPU is fine for data prep, inference on small tiles, and smoke tests,
but **not** for training 300M params on 11.8 GB of chips. Do real training on
**Colab T4** (see the Prithvi example notebook) or any Linux CUDA host.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .
```

## Quick start (CPU smoke test, ~1 min)

```bash
.venv/bin/python scripts/make_synthetic_dataset.py --out data/synthetic
.venv/bin/terratorch fit -c configs/synthetic_smoke.yaml
```

This builds the 305M model, runs one training + validation batch, and proves the
full config/data/dataloader/task path works.

## Reproduce the official baseline

Data: <https://huggingface.co/datasets/ibm-nasa-geospatial/multi-temporal-crop-classification>
(~11.8 GB, public: 13-class US crop chips, 6 HLS bands x 3 dates).

```bash
.venv/bin/python scripts/download_baseline_data.py --out data/multicrop
# On a GPU host only:
terratorch fit -c configs/multicrop_300m_tl.yaml
```

The config is the NASA-IMPACT `multicrop.yaml` updated to the **300M-TL** backbone
(uses time + location metadata; SelectIndices `5,11,17,23`).

If you only want to unblock the pipeline locally, download the validation split:

```bash
.venv/bin/python scripts/download_baseline_data.py --out data/multicrop --split validation
```

## Train on Modal.com (recommended for the real runs)

`modal_app.py` runs download + training on Modal GPUs with persistent Volumes, so the
11.8 GB dataset and checkpoints survive between runs.

```bash
uv pip install --python .venv/bin/python -e ".[modal]"
.venv/bin/modal setup                       # one-time browser login

# 1. Download the dataset into the "muranga-data" Volume (~11.8 GB)
.venv/bin/modal run modal_app.py::download_baseline

# 2. Fine-tune on an A10G (24 GB) for 30 epochs
.venv/bin/modal run modal_app.py::train --epochs 30

# 3. Pull checkpoints/logs back to this machine
.venv/bin/modal volume get muranga-outputs / ./outputs_modal

# 4. Publish the checkpoint to Hugging Face (needs a Modal secret "huggingface" with HF_TOKEN)
.venv/bin/modal run modal_app.py::upload_hf
```

### Baseline results (30 epochs, A10G)

| Epoch | Val loss | mIoU | F1 | Pixel accuracy |
| --- | --- | --- | --- | --- |
| 9 | 1.333 | 0.308 | 0.468 | 0.470 |
| 19 | 1.316 | 0.330 | 0.493 | 0.505 |
| 29 | **1.242** | **0.335** | **0.499** | **0.508** |

Checkpoints for epochs 9, 19 and 29 are committed to the `muranga-outputs` Volume;
the epoch 29 full checkpoint and state dict are also on Hugging Face.

- GPU is set in the `@app.function(gpu="A10G", ...)` decorator. Cheaper: `"T4"`;
  faster: `"A100"` / `"H100"`.
- Approx. cost on A10G is ~$1.10/GPU-hour, so Modal credits go a long way for a
  30-epoch baseline. Use `T4` first to sanity-check the run.
- Training uses `/data/multicrop` and writes to `/outputs`; the command overrides
  `data_root`, `batch_size`, `default_root_dir`, `max_epochs`, and `devices`.
- For the Murang'a model: `.venv/bin/modal run modal_app.py::train --config configs/muranga_300m_tl.yaml --epochs 50`
  once `data/muranga` exists in the Volume.

## Murang'a model

`configs/muranga_300m_tl.yaml` uses the same architecture with the 13 classes in
`configs/muranga_classes.yaml`. It expects this layout (identical to the baseline):

```
data/muranga/
  training_chips/
    <chip>_merged.tif     # float32, 18 bands = 3 dates x (BLUE,GREEN,RED,NIR_NARROW,SWIR_1,SWIR_2)
    <chip>.mask.tif       # uint8, single band, labels 1..13 (reduce_zero_label shifts to 0..12)
  validation_chips/
  training_data.txt       # one chip id per line
  validation_data.txt
  chips_df.csv            # chip_id, first_img_date, middle_img_date, last_img_date
```

Band order per timestep must be `BLUE, GREEN, RED, NIR_NARROW, SWIR_1, SWIR_2`.
Keep masks in `1..13` because `reduce_zero_label: true` subtracts 1.

Start with the backbone frozen (already set in the config), then unfreeze only if
validation improves. Split by farm / village / ward / sub-county, never random pixels.

## Repo layout

```
configs/
  multicrop_300m_tl.yaml   # official baseline (US CDL data)
  muranga_300m_tl.yaml     # Murang'a 13-class target model
  muranga_classes.yaml     # class id -> name
  synthetic_smoke.yaml     # fast CPU pipeline test
modal_app.py               # Modal.com download + GPU training
scripts/
  make_synthetic_dataset.py
  download_baseline_data.py
data/                      # gitignored
outputs/                   # gitignored checkpoints/logs
```

## Next steps

1. Download the real baseline data and, on a GPU, train + evaluate it (sanity check).
2. Build the Murang'a HLS seasonal composites and collect 300-600 labelled field polygons.
3. Fine-tune `muranga_300m_tl.yaml`, compare against a Random Forest / XGBoost baseline,
   and report per-class / per-stratum metrics + an uncertainty map.
4. Only then build the Phase 2 suitability model.
