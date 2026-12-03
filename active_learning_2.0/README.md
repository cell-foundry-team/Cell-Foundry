# Active learning 2.0: porcine bright-field (code only)

Predict with the three fine-tuned models on the unannotated porcine bright-field images, then rank the
cells by how many models agree. The cells are PROPOSALS for the expert, not ground truth. Nothing here
is confirmed by anyone, and no retraining has been done.

This folder has code only. Images, masks, thumbnails, overlays and weights are IMES data or derived
from it and are not in the repo (keep `--out` outside the repo).

## What it does

`al2_run.py` runs three models on every image of `--images`:

| Model | Preprocessing |
|---|---|
| `cpsam-ft-raw-v1-s0` (Cellpose-SAM) | none |
| `cpdino-vitb-ft-raw-v1-s0` (CP-DINO ViT-B) | none |
| `cpdino-ft-clahe-v1-s0` (CP-DINO ViT-L) | `imes_clahe` (imported from `experiments/cpdino_vitb_finetune_v1/scripts/`) |

Cells from the three models are clustered per image (IoU >= 0.30). Each cluster counts how many models
found it (1 to 3). Ranking: more models first, then mean cell probability. Cells below 150 px are dropped.

The review package keeps only cells found by all 3 models (`--min-models 3`, default), at most
`--per-image-cap` (3) per image and `--top-n` (100) overall. Cells found by 1 or 2 models are not in the
package, but every cell is listed in `reports/all_candidates.csv`.

## Safety checks (the script stops if any fails)

- no image may be in split `porcine_bf_v1` (`splits/porcine_bf_v1.json`); its test images stay out of every export and retraining
- with `--annotated-dir <folder with the 28 annotated images>`, no image may have exactly the same pixels as an annotated image, whatever its file name (a re-saved copy is caught; a cropped or rescaled one is not). Optional, but recommended
- the weight files' SHA-256 must match `SHA256SUMS.txt` in `--weights`
- the weights are loaded with every key checked and compared with the file after loading (Cellpose itself only warns)
- `--out` must be outside the repo (the outputs contain IMES images), and a new folder or an earlier run of this script; predictions are cached per model and image inside it
- each model's cache stores its weights SHA-256, preprocessing and flow/cellprob thresholds (`masks/<model>/cache_meta.json`); a re-run with different weights or thresholds stops instead of reusing the old masks (an older run without that file is checked against its `summary.json`)

## Run

Environment: `cellpose-env` (cellpose 4.2.1.1). Mac MPS and CUDA are both used if available.

```bash
uv run --no-sync --project cellpose-env python active_learning_2.0/al2_run.py \
    --images <data>/Porcine_brightfield_only_images \
    --weights <folder with the 3 weight files + SHA256SUMS.txt> \
    --out <outside repo>/al2_run1 --no-caption
```

`--limit 2` runs a quick test. On a Mac (MPS) each model took roughly 8 to 26 s per image, so 105 images
with three models take a couple of hours. A re-run of the same command reuses the cached predictions and
only redraws the outputs.

## Output (in `--out`)

| Path | Content |
|---|---|
| `overlays/<image>_overlay.png` | full image, every cell outlined: gold = 3 models, orange = 2, red = 1 |
| `thumbnails/Cxxx__<image>.png` | 256 px crop shown at 2x, candidate outlined in gold (`--no-caption` for expert review) |
| `review.csv` | the cells in the package; `decision` and `notes` are blank |
| `reports/all_candidates.csv` | every cell with `n_models`, `models`, per-model confidence, area and bounding box |
| `reports/per_image.csv` | cells per model and per agreement level, per image |
| `reports/summary.json` | weights SHA-256, image fingerprint, settings, counts, versions |
| `reports/contact_sheet_top20.png` | the top 20 crops on one sheet |
| `consensus_masks/`, `candidate_masks/` | full-size label images (`.tif`) |

## Known limits

- All three models are fine-tuned on the same 18 training images, so agreement is not independent evidence.
  Cells all three find are probably the easy ones, and they may share mistakes (touching cells, clumps).
- Cells found by only 1 or 2 models are where the models disagree and are not in the default package.
- The 105 images have no annotations, so there is no accuracy number for these predictions.
- First full run (1 Dec 2026): 22,562 cells in total; 18,405 found by 3 models, 2,072 by 2, 2,085 by 1;
  100 cells from 47 images in the package.
