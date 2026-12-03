# cpdino-vitb pipeline v2: Stage 0 (reproduce Cellpose's default fine-tuning)

**Data:** porcine bright-field (`Training_porcine_bf`) · **Split:** `porcine_bf_v1` (fingerprint `22d6fd1c60e2`, 18 / 4 / 6)
**Status:** Stage 0 passed (2 Dec 2026). Test set not used.

## Why

v1 (`experiments/cpdino_vitb_finetune_v1/`) fine-tuned cpdino-vitb with Cellpose's own training function
`train_seg` (Cellpose 4.2.1.1). That function fixes the augmentation (crop, rotation, scale, flip), draws one
crop per image per epoch and offers no hooks for other sampling, intensity augmentation or preprocessing.
Pipeline v2 replaces it with **our own training loop**, so that later stages can change one thing at a time.

**Stage 0** only proves that the new loop is correct: with v1's settings it must give the same model as v1
"FT raw" (`cpdino-vitb-ft-raw-v1-s0/s1/s2`). It is not meant to improve the result.

## What the loop does (`v2_loop.py`)

| Step | v2 Stage 0 | Source |
|---|---|---|
| Targets + normalisation | flows + cell probability from the masks; per channel 1st percentile → 0, 99th → 1 | Cellpose `train._process_train_test` |
| Sampling | 18 training images shuffled, 1 crop each per epoch | our loop |
| Augmentation | 384 × 384 crop, rotation −180…180°, scale 0.75–1.25, h-flip p = 0.5 (flows rotated/flipped with the image) | Cellpose `transforms.random_rotate_and_resize` |
| Loss | ½ · MSE(flows, 5 × target flows) + BCE(cell-probability logit, mask) | Cellpose `train._loss_fn_seg` |
| Optimiser | AdamW, lr 1e-5, weight decay 0.1, batch 1, FP32, 100 epochs | our loop |
| LR schedule | epoch 0 = 0, warm-up to 1e-5 by epoch 9, constant to 49, then halved every 5 epochs | our function (= Cellpose's) |
| Val loss | epoch 5 and every 10th epoch, 4 check images | our loop |
| Random numbers | numpy reseeded with `epoch + 100000 × seed` (val: `42 + 100000 × seed`), torch seeded before the model is built | = v1 |

The network draws random numbers on every forward pass (layer drops in training and a dummy `torch.randn`
output, also in the val pass), so the val passes must run at the same epochs as in v1 to keep the same
sequence. All settings are in `configs/stage0_v1_repro.toml`; `v2_config.py` stops on any value that is
not implemented, so a variant can never run silently as the baseline.

Unchanged from v1: split, `predict_split.py` (prediction: flow 0.4, cellprob 0.0, no diameter, bf16) and
`scripts/score_masks_v2.py`.

## Checks

1. **Equivalence test** (`tests/test_equivalence_cpu.py`, CPU, real cpdino-vitb weights, 2 train + 1 val image,
   12 epochs, 64 px crops, seed 1): v1 `train_seg` and the v2 loop give identical losses and identical weights
   (193 tensors, difference 0). Negative control: v2 with seed 2 differs (max loss difference 1.47).
2. **Epoch 0 on the GPU** (seed 0, lr = 0): train loss 0.55874 and val loss 0.30740, identical to v1;
   epochs 1–10 differ by ≤ 0.00002 (GPU rounding).
3. **Pass criterion**, fixed before any v2 result, differentiated check images:
   3-seed mean |fat % error| within ±0.2 pp of v1, every seed within ±0.3 pp, mean Dice within ±0.005.
   This is a **reproduction tolerance** (v2 = v1 for the same seed, i.e. the same random draws), not the
   decision rule for later stages below. The only expected difference is GPU rounding, which is far smaller
   than the spread between seeds (v1: 1.33–1.66 pp).

## Result (check images; v1 and v2 scored in the same scorer run)

| Seed | v1 \|fat % err\| (pp) | v2 \|fat % err\| (pp) | Diff | v1 Dice | v2 Dice |
|---|---|---|---|---|---|
| 0 | 1.33 | 1.31 | −0.02 | 0.878 | 0.878 |
| 1 | 1.66 | 1.72 | +0.06 | 0.874 | 0.873 |
| 2 | 1.58 | 1.60 | +0.02 | 0.873 | 0.873 |
| **Mean** | **1.52** | **1.54** | **+0.02** | 0.875 | 0.875 |

**Stage 0 passed.** Cost per seed as v1: 10 min, peak GPU memory 3.22 GB (RTX 5060 Laptop, 8 GB).
Scorer output: `results/stage0/summary.csv`, `results/stage0/per_image.csv`.

v2 Stage 0 is the baseline for all later variants.

## Next stages (one change at a time, accepted only by the decision rule below)

1. Prediction settings only (no training): cellprob / flow threshold, test-time flips, tile overlap, small-object filter.
2. Sampling: crops per epoch, crop size, oversampling hard images.
3. Augmentation: brightness/contrast/gamma, blur/noise, colour, elastic.
4. Preprocessing: flat-field, grey vs RGB, normalisation, downscaling.
5. Optimisation: epochs, LR schedule, batch size, frozen backbone, bf16 training.
6. Combine accepted changes → 3 seeds → test once → 5-fold among final candidates.

## Decision rule (step 1 fixed 2 Dec, step 2 added 3 Dec 2026; both before any variant result)

A variant is accepted only if it passes **both** steps against the current baseline. Otherwise the simpler
setting is kept.

**Step 1: screen on the check images** (seeds 0–2): mean |fat % error| on the differentiated check images
better by ≥ 0.2 pp and better in 3 of 3 seeds; control (Negativ_2) not worse by > 0.2 pp; mean Dice and
F1@0.7 not worse. 0.2 pp ≈ one seed SD of v1 (0.17 pp). Seeds are only paired (same random draws) when the
variant does not change the random-number use, e.g. prediction-only settings; after an augmentation change
the seeds no longer cancel training noise, which is one reason for step 2.

**Step 2: confirm on a 4-fold** (only variants that passed step 1):
- Folds: 4 folds over the **22 non-test images** of `porcine_bf_v1` (train + check), whole images, stratified
  like `porcine_bf_v1`. The 6 test images are **never** part of any fold (not in train, val or test); they stay
  closed until the final model. The fold script and fold files are added before any k-fold run.
- Baseline: the current baseline settings trained once per fold (seed 0). Prediction-only variants (Stage 1)
  are run on these same fold models, without extra training.
- Accept if: pooled mean |fat % error| over all held-out differentiated images ≥ 0.2 pp better than the
  k-fold baseline; better in at least 3 of 4 folds (fold mean |fat % error|); control |fat % error| (pooled
  over the held-out controls) not worse by > 0.2 pp; pooled mean Dice and F1@0.7 not worse.
- k-fold numbers are compared only with k-fold numbers (each fold trains on fewer than 18 images), never with
  the check-image numbers.

Why two steps: with only 3 differentiated check images, no threshold can tell a gain that only fits these 3
images from a general one; a higher threshold would mainly reject real gains. The screen keeps the cost low,
the k-fold confirms on 22 images.

## Run (PowerShell, from this folder)

```powershell
# 1. equivalence test (CPU, a few minutes)
uv run --project "<repo>\cellpose-env" python tests\test_equivalence_cpu.py --repo "<repo>" --group-dir "<data>\Training_porcine_bf"

# 2. train seeds 0, 1, 2 (GPU, ~10 min each)
foreach ($s in 0, 1, 2) {
    uv run --project "<repo>\cellpose-env" python train_v2.py --config configs\stage0_v1_repro.toml `
        --seed $s --label "cpdino-vitb-v2-stage0-s$s" --repo "<repo>" `
        --group-dir "<data>\Training_porcine_bf" --out-root "<results>\cpdino_v2"
}

# 3. predict the check images with v1's predict_split.py (per model)
uv run --project "<repo>\cellpose-env" python "<repo>\experiments\cpdino_vitb_finetune_v1\scripts\predict_split.py" `
    --split-file "<repo>\splits\porcine_bf_v1.json" --subset val --group-dir "<data>\Training_porcine_bf" `
    --out-root "<results>\cpdino_v2" --model "<train run>\models\<label>" --preprocess none --label <label>

# 4. score v1 raw and v2 together, then check
uv run --project "<repo>\cellpose-env" python "<repo>\scripts\score_masks_v2.py" `
    --batch-dirs <3 v1 raw val predict folders> <3 v2 val predict folders> `
    --group-dir "<data>\Training_porcine_bf" --out-root "<results>\cpdino_v2"
uv run --project "<repo>\cellpose-env" python check_stage0.py --summary "<rescore run>\summary.csv"
```

## Files

| File | What it does |
|---|---|
| `configs/stage0_v1_repro.toml` | All v1 training settings, written out |
| `v2_config.py` | Reads a config; stops on settings that are not implemented |
| `v2_loop.py` | Data preparation, LR schedule, training loop; stops on import unless Cellpose is exactly 4.2.1.1 (it uses Cellpose's private `_process_train_test` and `_loss_fn_seg`) |
| `train_v2.py` | Trains one model (one seed); writes `train_config.json`, `losses.csv`, `train.log`, weights |
| `check_stage0.py` | Stage 0 pass/fail from one scorer `summary.csv` holding v1 raw and v2 |
| `tests/test_equivalence_cpu.py` | v1 `train_seg` vs v2 loop on the CPU: must be identical |
| `results/stage0/` | Scorer output of the Stage 0 comparison |

Uses from the repo: `splits/porcine_bf_v1.json`, `experiments/cpdino_vitb_finetune_v1/scripts/split_io.py`
(split check, file finding, safe model loading), `finetune_cpdino.py` (seed shift, test only), `scripts/score_masks_v2.py`.
No data, masks or weights are stored here.
