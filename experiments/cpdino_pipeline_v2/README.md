# cpdino-vitb pipeline v2: Stage 0 (reproduce Cellpose's default fine-tuning)

**Data:** porcine bright-field (`Training_porcine_bf`) · **Split:** `porcine_bf_v1` (fingerprint `22d6fd1c60e2`, 18 / 4 / 6)
**Status:** Stage 0 passed (2 Dec 2026). Stage 1 (augmentation) closed 15 Dec 2026: no change adopted, see
`../cpdino_pipeline_v2_stage1_augmentation/`. Stage 0 (this folder) stays the baseline. Test set not used.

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

## Stages (order changed 13 Dec 2026 on the professor's recommendation; one change at a time)

| Stage | What | Training? | Seeds | Status |
|---|---|---|---|---|
| 0 | Own loop reproducing v1 (this folder) | yes | 0, 1, 2 | done, passed |
| 1 | Augmentation: 11 extra augmentations, one at a time + robustness readout | yes | 0 | done: none adopted → `../cpdino_pipeline_v2_stage1_augmentation/` |
| 2 | Sampling: crops per epoch, crop size, cell-centred crops, oversampling hard images | yes | 0 | next |
| 3 | Preprocessing: flat-field, grey vs RGB, normalisation, downscaling | yes | 0 | |
| 4 | Optimisation: epochs, LR schedule, batch size, frozen backbone, bf16 training | yes | 0 | |
| 5 | Prediction settings on the current best model: cellprob / flow threshold, test-time flips, tile overlap, small-object filter | no | 0 | |
| 6 | Final pipeline: 3 seeds vs Stage 0 → k-fold only if needed → test once | yes | 0, 1, 2 | |

Winners of a stage become the baseline for the next one. Prediction settings come last because the best thresholds
depend on the trained model; until then they stay at the v1 values. The variant list of each stage is fixed before
the stage starts.

## Decision rule (Stages 1–5; fixed 13 Dec 2026 before any Stage 1 result)

Replaces the two-step rule of 2/3 Dec (3-seed screen + 4-fold confirmation). Each variant is trained with
**seed 0** and compared, paired, with the current baseline (seed 0, same prediction settings) on the
differentiated check images; gain = baseline mean |fat % error| − variant mean |fat % error|:

- **Accept:** gain ≥ 0.4 pp, control (Negativ_2) not worse by > 0.2 pp, mean Dice not lower by > 0.01, mean F1@0.7
  not lower by > 0.025.
- **Borderline** (gain 0.2–0.4 pp, safeguards met): train seeds 1 and 2 for the variant (and the baseline where
  needed) and require a mean gain ≥ 0.2 pp, better in 3 of 3 seeds, same safeguards.
- **Reject:** otherwise; the simpler setting is kept.

Why: Stage 0 seeds differ by ~0.21 pp (1.31 / 1.72 / 1.60), so a single-run difference has ~0.3 pp noise; at a
0.2 pp threshold a useless variant would pass ~25 % of the time, at 0.4 pp ~9 %. The borderline tier keeps real but
modest gains. The Dice / F1 tolerances are ~2 SD of single-run noise. A same-seed rerun of the baseline differed by
0.002 pp (GPU randomness negligible). Safety net: the final pipeline must beat Stage 0 over 3 seeds; if not,
accepted changes are removed one at a time. Implementation: `check_stage1.py` in the Stage 1 folder.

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
