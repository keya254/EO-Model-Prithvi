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
- Best baseline (60 epochs, A10G): **mIoU 0.358 · F1 0.524 · pixel accuracy 0.535**

## Status

- [x] Python env (`.venv`, Python 3.11) with torch + TerraTorch
- [x] Official baseline config (`configs/multicrop_300m_tl.yaml`)
- [x] End-to-end pipeline verified on CPU (`configs/synthetic_smoke.yaml`, 305M params)
- [x] Murang'a 13-class config and class list
- [x] Modal.com GPU training app (`modal_app.py`)
- [x] Download the real HLS baseline data and run a 30-epoch GPU baseline
- [ ] Build the Murang'a HLS/Sentinel-2 seasonal composites + field labels
- [ ] Fine-tune + spatially-independent validation

## Recommended hardware

Full training needs a CUDA GPU; the rest of the pipeline runs anywhere. The best setup
depends on what you are doing:

| Goal | Recommended hardware | Notes |
| --- | --- | --- |
| Full training (best default) | **Modal NVIDIA A10G (24 GB)** | Used for the baseline: 30 epochs in ~1.5 GPU-hours, ~$1.10/GPU-hour |
| Faster experiments / bigger batches | **A100 40–80 GB** or **H100** | Best if you want to unfreeze the backbone or train the Murang'a model |
| Budget training / smoke tests | **L4 (24 GB)** or **T4 (16 GB)** | Use `batch_size` 4–8 and fewer epochs to sanity-check |
| Data prep, inference, CPU smoke test | Any laptop/desktop, 16 GB+ RAM | No GPU required |
| Storage | ~30–40 GB free | 11.8 GB dataset + ~5 GB of checkpoints |

Recommendations:

- **Run training on Modal** (or another on-demand CUDA provider). You do not need a
  local GPU, and CPU training of 300M parameters is not practical.
- Use **mixed precision (`16-mixed`)** and **8 dataloader workers** — both are already
  set in the configs.
- Start with an **A10G** for the baseline, then move to an **A100/H100** for the
  Murang'a fine-tune or longer runs.
- Keep the dataset and checkpoints in persistent Volumes so runs are resumable.

## Best way to run this project (Modal)

`modal_app.py` runs download + training on Modal GPUs with persistent Volumes, so the
11.8 GB dataset, Hugging Face cache, and checkpoints survive between runs.

```bash
uv venv --python 3.11 .venv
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

- The GPU is set in `@app.function(gpu="A10G", ...)`. Swap to `"T4"` / `"L4"` for
  cheaper sanity checks, or `"A100"` / `"H100"` for faster runs.
- Training reads `/data/multicrop`, writes checkpoints and TensorBoard logs directly to
  `/outputs`, and caches pretrained weights in the `muranga-hf-cache` Volume.
- All settings (batch size, epochs, data root, devices) are overridden from the CLI, so
  the YAML stays the source of truth for the model and data pipeline.
- For the Murang'a model:
  `.venv/bin/modal run modal_app.py::train --config configs/muranga_300m_tl.yaml --epochs 50`
  once `data/muranga` exists in the Volume.

### Baseline results (60 epochs, A10G)

| Epoch | Val loss | mIoU | F1 | Pixel accuracy |
| --- | --- | --- | --- | --- |
| 9 | 1.333 | 0.308 | 0.468 | 0.470 |
| 19 | 1.316 | 0.330 | 0.493 | 0.505 |
| 29 | 1.242 | 0.335 | 0.499 | 0.508 |
| 39 | 1.245 | **0.358** | **0.525** | 0.533 |
| 49 | **1.231** | 0.358 | 0.524 | **0.535** |

The best checkpoint by validation loss is **epoch 49** (`version_1`). Gains flatten
after epoch 39, so further epochs give little improvement. Checkpoints are in the
`muranga-outputs` Volume; the epoch 49 full checkpoint and state dict are on Hugging Face.

### Continue training, then evaluate

Resume from the latest checkpoint in the Volume (the `--epochs` value is the new
**total**, not an increment):

```bash
# Continue from the best checkpoint to a new total (e.g. 80)
.venv/bin/modal run modal_app.py::train --epochs 80 --resume

# Full validation pass on the validation split (prints loss, mIoU, F1, per-class scores)
.venv/bin/modal run modal_app.py::evaluate
```

Every validation epoch writes a new checkpoint, and early stopping (patience 20) stops
runs that stop improving. Pull the new outputs with
`.venv/bin/modal volume get muranga-outputs / ./outputs_modal`.

## Run predictions on a chip

Download the trained checkpoint and predict a single HLS chip:

```bash
.venv/bin/hf download keya254/EO-Model-Prithvi \
  multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt --local-dir outputs_hf

.venv/bin/python scripts/predict.py \
  --checkpoint outputs_hf/multicrop_300m_tl/version_1/checkpoints/epoch=49.ckpt \
  --input data/multicrop/validation_chips/chip_142_475_merged.tif \
  --dates 2019-05-01,2019-07-01,2019-09-01
```

This writes `<chip>_pred.tif` (uint8 class ids with a colour table) and
`<chip>_pred.png` (RGB + prediction + legend) next to the input. The input must be an
18-band `*_merged.tif` with the band order `BLUE, GREEN, RED, NIR_NARROW, SWIR_1,
SWIR_2` per date. Predictions run at 224×224 and are resized back to the source grid.
For a Murang'a checkpoint, also pass the matching model config and class list:

```bash
.venv/bin/python scripts/predict.py \
  --checkpoint outputs_hf/muranga_300m_tl/version_0/checkpoints/epoch=49.ckpt \
  --config configs/muranga_300m_tl.yaml \
  --classes-yaml configs/muranga_classes.yaml \
  --input data/muranga/validation_chips/chip_001_merged.tif \
  --dates 2024-03-01,2024-06-01,2024-09-01
```

## Local setup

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
full config/data/dataloader/task path works without a GPU.

## Reproduce the baseline on any GPU host

Data: <https://huggingface.co/datasets/ibm-nasa-geospatial/multi-temporal-crop-classification>
(~11.8 GB, public: 13-class US crop chips, 6 HLS bands x 3 dates).

```bash
.venv/bin/python scripts/download_baseline_data.py --out data/multicrop
terratorch fit -c configs/multicrop_300m_tl.yaml
```

The config is the NASA-IMPACT `multicrop.yaml` updated to the **300M-TL** backbone
(uses time + location metadata; SelectIndices `5,11,17,23`).

If you only want to unblock the pipeline, download the validation split:

```bash
.venv/bin/python scripts/download_baseline_data.py --out data/multicrop --split validation
```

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
modal_app.py               # Modal.com download + GPU training + HF upload
scripts/
  make_synthetic_dataset.py
  download_baseline_data.py
  predict.py                 # chip -> prediction GeoTIFF + PNG
data/                      # gitignored
outputs/                   # gitignored checkpoints/logs
```

## Next steps

1. Build the Murang'a HLS seasonal composites and collect 300–600 labelled field polygons.
2. Fine-tune `muranga_300m_tl.yaml` on an A10G/A100, compare against a Random Forest /
   XGBoost baseline, and report per-class / per-stratum metrics + an uncertainty map.
3. Only then build the Phase 2 suitability model.
