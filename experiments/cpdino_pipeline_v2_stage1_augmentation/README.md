# cpdino-vitb pipeline v2 — Stage 1: augmentation (frozen record)

**Status: closed (15 Dec 2026). Result: none of the 11 extra augmentations improved the model; nothing from this
folder is used in the main pipeline.** This folder is a frozen snapshot of the code, configs, tests and results that
produced that result, so it can be checked and re-run. Do not edit it; later stages build on
`experiments/cpdino_pipeline_v2/` (Stage 0 code).

**Data:** porcine bright-field (`Training_porcine_bf`) · **Split:** `porcine_bf_v1` (fingerprint `22d6fd1c60e2`, 18 / 4 / 6)
· **Model:** cpdino-vitb, fine-tuned 100 epochs · **Seed:** 0 · **Images used for decisions:** the 4 check (val) images
(Positiv_16, 19, 22 differentiated; Negativ_2 control). Test set not used.

## What was tested

Baseline = Stage 0 (`experiments/cpdino_pipeline_v2/`), which reproduces Cellpose's own fine-tuning: random 384 px
crop, rotation −180…180°, scale 0.75–1.25, horizontal flip. Each variant adds **one** extra augmentation. The list and
all values were fixed before any result.

| # | Config | Augmentation | Setting | p per crop |
|---|---|---|---|---|
| 1a | `stage1a_brightness` | brightness | x + b, b ~ U(−0.10, 0.10) | 0.5 |
| 1b | `stage1b_contrast` | contrast | m + c·(x − m), m = crop mean, c ~ U(0.8, 1.25) | 0.5 |
| 1c | `stage1c_gamma` | gamma | clip(x,0,1)^g + (x − clip(x,0,1)), ln g ~ U(ln 0.7, ln 1.4) | 0.5 |
| 1d | `stage1d_illumination` | illumination gradient | x·(1 + g·r), r = linear ramp −1…+1 in a random direction, g ~ U(0, 0.15) | 0.5 |
| 1e | `stage1e_blur` | Gaussian blur | σ ~ U(0.5, 1.5) px | 0.5 |
| 1f | `stage1f_noise` | Gaussian noise | x + N(0, s²), s ~ U(0, 0.03) | 0.5 |
| 1g | `stage1g_colour` | colour | per channel: gain U(0.9, 1.1), offset U(−0.03, 0.03) | 0.5 |
| 1h | `stage1h_greyscale` | greyscale | all channels ← channel mean | 0.2 |
| 1i | `stage1i_scale_wide` | wider scale range | scale 0.5–1.5 instead of 0.75–1.25 (config only) | always |
| 1j | `stage1j_elastic` | elastic deformation | smooth random displacement, Gaussian σ = 16 px, max 4 px | 0.5 |
| 1k | `stage1k_shear` | shear + anisotropic scale | shear U(−0.1, 0.1), y/x scale ratio U(0.9, 1.1), area kept | 0.5 |

How it works:
- **1a–1h** act on the training crop after Cellpose's 1–99 % percentile normalisation (brightness or contrast
  applied before it would be removed exactly). They use their own random generator, so for the same seed the
  baseline and the variant see the **same crops**; only the extra augmentation differs. Flow targets are unchanged.
- **1j / 1k** (`v2_geometric.py`): rotation and equal scaling move the precomputed flow arrows exactly; shear and
  elastic warps do not. For a deformed crop the code replays Cellpose's crop draws, builds the same crop on a window
  of 384 + 2 × 64 px, warps image (bilinear) and instance mask (nearest), recomputes the flows with Cellpose's
  `masks_to_flows_gpu` and cuts the centre. Crops without the deformation use Cellpose's own crop.
- Training crops only; the val-loss pass is never augmented. `train_config.json` records the augmentation, its
  values and how many crops it was applied to.
- Not tested, on purpose: vertical flip / 90° rotations (already covered: v-flip = h-flip + 180° rotation), extra
  small rotations (already inside −180…180°), 3D/perspective tilt, cutout (hides cells the mask still calls cells),
  MixUp/CutMix (breaks flow targets).

## Decision rule (fixed before any result)

Per variant vs the baseline (Stage 0 seed-0 model), seed 0, same prediction settings, on the 3 differentiated
check images; gain = baseline mean |fat % error| − variant mean |fat % error|:
- **Accept:** gain ≥ 0.4 pp, control not worse by > 0.2 pp, mean Dice not lower by > 0.01, mean F1@0.7 not lower
  by > 0.025.
- **Borderline:** gain 0.2–0.4 pp (safeguards met) → train seeds 1 and 2 and require ≥ 0.2 pp mean gain, better in
  3 of 3 seeds.
- **Reject:** otherwise.

Why: seeds differ by ~0.21 pp (Stage 0: 1.31 / 1.72 / 1.60), so a single-run difference has ~0.3 pp noise; at
0.4 pp a useless variant passes ~9 % of the time. The Dice/F1 tolerances are ~2 SD of single-run noise (a stricter
tolerance would already reject Stage 0 seeds 1 and 2 against seed 0). A re-run of the baseline with the same seed
differed by 0.002 pp, so GPU randomness is negligible: numpy and torch seeds are fixed, but PyTorch's fully
deterministic GPU mode is not switched on (DINOv3 attention may have no deterministic backward on this GPU, and the
rerun shows it is not needed for reproducible numbers). Implemented in `check_stage1.py` (means from the scorer's
`per_image.csv`, 3 decimals).

## Results (one scorer run for all models: `results/`)

| Model | mean \|fat % err\| | gain (pp) | control | Dice | F1@0.7 | verdict |
|---|---|---|---|---|---|---|
| baseline `stage0-s0` (2 Dec) | 1.310 | — | 0.074 | 0.8783 | 0.6597 | — |
| rerun `stage0rerun-s0` (same settings) | 1.307 | gap 0.002 | 0.074 | 0.8783 | 0.6600 | measurement |
| 1a brightness | 1.348 | −0.038 | 0.074 | 0.8783 | 0.6633 | reject |
| 1b contrast | 1.340 | −0.030 | 0.073 | 0.8787 | 0.6637 | reject |
| 1c gamma | 1.221 | +0.089 | 0.068 | 0.8757 | 0.6630 | reject |
| 1d illumination | 1.356 | −0.047 | 0.077 | 0.8773 | 0.6617 | reject |
| 1e blur | 1.714 | −0.404 | 0.062 | 0.8767 | 0.6617 | reject |
| 1f noise | 1.377 | −0.067 | 0.074 | 0.8777 | 0.6660 | reject |
| 1g colour | 1.298 | +0.012 | 0.075 | 0.8780 | 0.6630 | reject |
| 1h greyscale | 1.332 | −0.023 | 0.058 | 0.8767 | 0.6607 | reject |
| 1i wider scale | 1.361 | −0.051 | 0.109 | 0.8763 | 0.6643 | reject |
| 1j elastic | 1.352 | −0.043 | 0.069 | 0.8777 | 0.6600 | reject |
| 1k shear | 1.406 | −0.096 | 0.073 | 0.8757 | 0.6547 | reject |

- No safeguard failed; every rejection is on gain. 9 of 11 variants lie within ±0.1 pp of the baseline. Gamma is
  best (+0.09 pp, practically irrelevant at ~22 % true fat). Blur clearly hurts (under-estimate, signed −0.59 pp,
  fewer cells found).

### Robustness readout (report only, did not change any verdict)

Each model predicted the check images flipped, rotated 90°, ×0.8 / ×1.2 brighter and with gamma 0.8 / 1.2
(`experiments/cpsam_robustness_kfold_v1/scripts/robustness_check.py`, unchanged). Number = mean over the 3
differentiated images of |change in predicted fat %| vs the unchanged image (pp); mean7 = mean over the 7 changes.

| Model | hflip | vflip | rot90 | bright 0.8 | bright 1.2 | gamma 0.8 | gamma 1.2 | mean7 |
|---|---|---|---|---|---|---|---|---|
| baseline | 0.155 | 0.152 | 0.172 | 0.013 | 1.383 | 0.158 | 0.352 | 0.341 |
| 1a brightness | 0.160 | 0.106 | 0.131 | 0.023 | 1.450 | 0.246 | 0.221 | 0.334 |
| 1b contrast | 0.155 | 0.125 | 0.050 | 0.058 | 1.435 | 0.247 | 0.265 | 0.334 |
| 1c gamma | 0.048 | 0.100 | 0.064 | 0.011 | 1.381 | 0.200 | 0.176 | 0.283 |
| 1d illumination | 0.159 | 0.156 | 0.148 | 0.045 | 1.370 | 0.253 | 0.254 | 0.341 |
| 1e blur | 0.243 | 0.269 | 0.235 | 0.017 | 1.467 | 0.291 | 0.404 | 0.418 |
| 1f noise | 0.186 | 0.084 | 0.035 | 0.009 | 1.457 | 0.274 | 0.170 | 0.316 |
| 1g colour | 0.122 | 0.134 | 0.148 | 0.111 | 1.407 | 0.212 | 0.307 | 0.349 |
| 1h greyscale | 0.217 | 0.124 | 0.038 | 0.061 | 1.489 | 0.378 | 0.209 | 0.359 |
| 1i wider scale | 0.215 | 0.062 | 0.088 | 0.039 | 1.410 | 0.294 | 0.295 | 0.343 |
| 1j elastic | 0.131 | 0.111 | 0.123 | 0.076 | 1.389 | 0.202 | 0.285 | 0.331 |
| 1k shear | 0.056 | 0.129 | 0.160 | 0.017 | 1.283 | 0.197 | 0.221 | 0.295 |

- **Brightness ×1.2 is the weak point of every model** (1.3–1.5 pp, up to ~3 pp on one image): bright pixels clip
  at 255, information is lost, and no tested augmentation fixes it. A brighter image always gives more predicted fat.
- Brightness ×0.8 barely matters: percentile normalisation removes a plain scaling.
- Flips alone move results by up to ~0.27 pp, so model differences in mean7 of about ±0.05 pp are prediction jitter.
  Gamma's lower mean7 comes mostly from the flip rows, which gamma augmentation does not target → most likely chance.

### Interpretation (hypotheses, not tested)
- The check images come from the same microscope and conditions as the training images, so robustness gains from
  augmentation do not show in the plain score.
- Training is light (~7 image-equivalents per image; learning rate ≈ 0 after epoch ~75), leaving little room for
  augmentation to act.
- Possible follow-ups (not decided): an augmentation that simulates clipping on the raw image; advice to avoid
  saturated exposure when imaging.

## Re-run (PowerShell, from this folder)

`<repo>` = repository root, `<data>` = folder that holds `Training_porcine_bf`, `<results>` = results root
(outside the repo). Cellpose must be exactly 4.2.1.1 (`v2_loop.py` stops otherwise).

```powershell
# 1. tests (CPU, synthetic data except the equivalence test; a few minutes in total)
uv run --project "<repo>\cellpose-env" --no-sync python tests\test_augment_cpu.py
uv run --project "<repo>\cellpose-env" --no-sync python tests\test_geometric_cpu.py
uv run --project "<repo>\cellpose-env" --no-sync python tests\test_equivalence_cpu.py --repo "<repo>" --group-dir "<data>\Training_porcine_bf"

# 2. train: baseline rerun + 11 variants (GPU, ~10-11 min each)
foreach ($c in "stage0_v1_repro", "stage1a_brightness", "stage1b_contrast", "stage1c_gamma", "stage1d_illumination",
               "stage1e_blur", "stage1f_noise", "stage1g_colour", "stage1h_greyscale", "stage1i_scale_wide",
               "stage1j_elastic", "stage1k_shear") {
    if ($c -eq "stage0_v1_repro") { $label = "cpdino-vitb-v2-stage0rerun-s0" }
    else { $label = "cpdino-vitb-v2-" + $c.Replace("_", "-") + "-s0" }
    uv run --project "<repo>\cellpose-env" --no-sync python train_v2.py --config "configs\$c.toml" `
        --seed 0 --label $label --repo "<repo>" --group-dir "<data>\Training_porcine_bf" --out-root "<results>\cpdino_v2"
}

# 3. predict the check images (per model)
uv run --project "<repo>\cellpose-env" --no-sync python "<repo>\experiments\cpdino_vitb_finetune_v1\scripts\predict_split.py" `
    --split-file "<repo>\splits\porcine_bf_v1.json" --subset val --group-dir "<data>\Training_porcine_bf" `
    --out-root "<results>\cpdino_v2" --model "<train run>\models\<label>" --preprocess none --label <label>

# 4. ONE scorer run (Stage 0 seed-0 baseline + rerun + 1a-1k), then the decision
uv run --project "<repo>\cellpose-env" --no-sync python "<repo>\scripts\score_masks_v2.py" `
    --batch-dirs <13 val predict folders> --group-dir "<data>\Training_porcine_bf" --out-root "<results>\cpdino_v2"
uv run --project "<repo>\cellpose-env" --no-sync python check_stage1.py --per-image "<rescore run>\per_image.csv" `
    --baseline cpdino-vitb-v2-stage0-s0 --rerun cpdino-vitb-v2-stage0rerun-s0 `
    --variant-prefix cpdino-vitb-v2-stage1 --out "<rescore run>\stage1_decisions.csv"

# 5. robustness readout (per model; keep --label short on Windows, e.g. v2-1a-brightness-s0,
#    or the mask paths exceed 260 characters)
uv run --project "<repo>\cellpose-env" --no-sync python "<repo>\experiments\cpsam_robustness_kfold_v1\scripts\robustness_check.py" `
    --split-file "<repo>\splits\porcine_bf_v1.json" --subset val --group-dir "<data>\Training_porcine_bf" `
    --out-root "<results>\cpdino_v2" --model "<train run>\models\<label>" --preprocess none --label <short label>
```

## Files

| File | What it does |
|---|---|
| `v2_loop.py` | Stage 0 training loop + the Stage 1 hook; with `extra = "none"` bit-identical to Stage 0 (tested) |
| `v2_config.py` | Reads a config; stops on unknown settings; checks `[augment] extra` and `[extra_aug]` |
| `train_v2.py` | Trains one model (one seed); writes `train_config.json`, `losses.csv`, `train.log`, weights |
| `v2_augment.py` | 1a–1h (photometric), config check for all variants, own random generator |
| `v2_geometric.py` | 1j/1k: geometric crop with flow targets recomputed from the deformed instance mask |
| `check_stage1.py` | Decision rule (accept / borderline / reject) from one scorer `per_image.csv` |
| `configs/` | `stage0_v1_repro.toml` (baseline) and the 11 `stage1*.toml` variants |
| `tests/test_augment_cpu.py` | Configs, every formula, applied share, random-number isolation, same crops as baseline |
| `tests/test_geometric_cpu.py` | 1j/1k: crop replay, flow recompute vs Cellpose, training end to end |
| `tests/test_equivalence_cpu.py` | Loop with Stage 0 settings == Cellpose `train_seg` (real weights, 3 images) |
| `results/scores/` | Scorer output of the 13 models (`summary.csv`, `per_image.csv`) and `stage1_decisions.csv` |
| `results/robustness/` | `<model>_robustness_summary.csv` for the 12 models |

Uses from the repo: `splits/porcine_bf_v1.json`, `experiments/cpdino_vitb_finetune_v1/scripts/` (`split_io.py`,
`predict_split.py`, `finetune_cpdino.py` for the equivalence test), `scripts/score_masks_v2.py`,
`experiments/cpsam_robustness_kfold_v1/scripts/robustness_check.py`. No images, masks or weights are stored here;
the CSVs contain image names and numbers only.
