# Human brightfield: split, zero-shot check and cpdino-vitb fine-tuning (first look)

**Data:** `Training_human_bf` (15 annotated images, 1920 × 1080, all differentiated, no control image; not in the repo)
**Status:** 6 Dec 2026. The 3 `human_bf_v1` test images were used as held-out images in the 5-fold (no untouched human test set remains). Split seed 42 is not yet agreed by the team.

## Split `human_bf_v1` (9 train / 3 check / 3 test)

`splits/human_bf_v1.json`, fingerprint `dc45da08f4f0`, made by `make_human_split.py` (seed 42, whole images).
The images are sorted by fat share (share of the image covered by annotated cells, from the masks), cut into
three groups of five (low / mid / high), and each group gives 3 train, 1 check, 1 test at random.

| Subset | Images | Mean fat share |
|---|---|---|
| train | Positiv 12, 2, 4, 1, 13, 9, 10, 6, 7 | 45.9 % |
| check (val) | Positiv 18, 15, 3 | 43.1 % |
| test | Positiv 17, 8, 11 | 50.4 % |

The test set holds Positiv 11 (73.3 %), the highest of all 15 images (next: 62.3 %), so it is probably harder than the check set.
With 3 images per subset every number below is rough. The JSON loads with `split_io.load_split` of
`experiments/cpdino_vitb_finetune_v1/scripts`.

## Zero-shot (plain downloaded weights, no fine-tuning), check images

Settings of v1: flow threshold 0.4, cell probability threshold 0.0, default diameter. Error = predicted − annotated fat share.

| Model | Mean abs. fat-share error | Mean Dice | Mean F1 at IoU 0.5 | Cells found (annotated 270–316) |
|---|---|---|---|---|
| cpdino-vitb | 27.2 pp | 0.49 | 0.14 | 315–2,462 |
| cpsam | 23.2 pp | 0.58 | 0.002 | 6,801–7,572 |

Both models split the large human cells into many small pieces. Files: `results/zeroshot_check/`.

## Fine-tuned cpdino-vitb, 3 seeds, check images

Same settings as the v1 porcine runs: raw input, Cellpose `train_seg`, AdamW, lr 1e-5, weight decay 0.1, 100 epochs,
batch 1, 384 px crops, seed shift 100000 × seed. Run on an Apple M4 Pro GPU (`finetune_human.py`), about 11 min per seed.

| Seed | Mean abs. fat-share error | Dice | F1 at 0.5 | Cells found |
|---|---|---|---|---|
| 0 | 10.52 pp | 0.793 | 0.584 | 238 |
| 1 | 9.67 pp | 0.804 | 0.575 | 243 |
| 2 | 10.65 pp | 0.793 | 0.572 | 241 |
| **Mean ± SD** | **10.28 ± 0.53 pp** | **0.797 ± 0.006** | **0.577 ± 0.006** | 241 |

| Image | Annotated fat % | Error per seed (pp) | Cells annotated → found |
|---|---|---|---|
| Positiv 15 | 44.4 | −10.4, −10.2, −11.1 | 316 → 219–223 |
| Positiv 18 | 40.4 | −10.3, −8.8, −10.0 | 272 → 226–236 |
| Positiv 3 | 44.6 | −10.8, −10.0, −10.8 | 270 → 265–276 |

The model under-estimates fat on every image and every seed, by about 10 pp. The cause is not examined yet.
Files: `results/finetune_vitb/` (per-image scores, losses, settings, split fingerprint, weights hash per seed).

## 5-fold over all 15 images (run 6 Dec 2026)

Why: 3 check images cannot show whether a change is real, and the prediction-settings sweep (flow threshold 0.4 → 0.6,
cell probability 0 → −1) was chosen on those same 3 images, so its result (about 1 pp) was optimistic.

- `make_human_kfold.py` → `splits/human_bf_kfold5_v1/` (5 files, fingerprints inside). Each image is held out exactly once
  (3 held-out images per fold, one low / mid / high fat share). Each fold's check images are the next fold's held-out
  images and are used **only** to choose prediction settings. Train = 9 images, as in the 9 / 3 / 3 split.
- `run_kfold.sh`: trains cpdino-vitb on each fold (seed 0, same settings as above, about 12 min per fold), then
  `kfold_eval.py` chooses the setting from the grid cellprob {−1, −0.5, 0} × flow {0.4, 0.6, 0.8} on the check images
  and scores the held-out images once with the default and once with the chosen setting.
- **Decision rule (proposed by Pavin, fixed before any result, not yet agreed by the team):** accept the tuned setting only if,
  pooled over all 15 held-out images, mean |fat-share error| is ≥ 0.2 pp better than the default, it is better in at least
  4 of 5 folds, mean Dice is not worse and mean F1@0.5 is not worse by more than 0.02. Otherwise keep the default.
- **Cost of using all 15 images:** the 3 images that `human_bf_v1` keeps as its test set (Positiv 17, 8, 11) are held out
  in the k-fold, so no untouched human test set remains. No result existed on them before.

### Result (15 held-out images, one seed per fold)

| | Default (cellprob 0, flow 0.4) | Tuned (chosen per fold) |
|---|---|---|
| Mean abs. fat-share error | 11.69 pp (signed −11.69, always too low) | 3.24 pp (signed −0.32) |
| Mean Dice | 0.781 | 0.874 |
| Mean F1 at IoU 0.5 | 0.575 | 0.548 |

| Fold | Chosen cellprob / flow | Check-image error, default → chosen (pp) |
|---|---|---|
| 0 | −0.5 / 0.6 | 9.04 → 2.09 |
| 1 | −0.5 / 0.6 | 11.18 → 1.98 |
| 2 | −0.5 / 0.8 | 9.99 → 0.95 |
| 3 | −0.5 / 0.8 | 15.85 → 4.75 |
| 4 | 0.0 / 0.8 | 12.67 → 2.03 |

Rule check: gain 8.45 pp (pass), better in 5 of 5 folds (pass), Dice better (pass), F1@0.5 down by 0.028 (**fails**, limit 0.02).
**The tuned setting is therefore not accepted by the pre-set rule.** The fat-share gain is real on held-out images, but the
tuned setting predicts too many cells (e.g. Positiv 10: 292 annotated, 467 predicted), so cell-level F1 gets worse.
Positiv 11 (73 % fat) stays the worst image: error 33.3 pp default, 14.0 pp tuned.
Files: `results/kfold5_eval/` (`folds.csv`, `heldout_per_image.csv`, `summary.json`). W&B evaluation run `sllszdfq`.

Limits: one seed per fold (seed spread not measured), 3 held-out images per fold, the settings grid is coarse, and the
rule is not agreed by the team.

### Follow-up (post-hoc): one fixed setting, cellprob 0 / flow 0.6

Asked after the 5-fold result was known, so it is **not** a pre-set test and not checked by the decision rule above.
Same five fold models, same 15 held-out images, one setting for all folds (`kfold_fixed_setting.py`).

| Pooled, 15 held-out images | Default (0 / 0.4) | Fixed 0 / 0.6 | Tuned per fold |
|---|---|---|---|
| Mean abs. fat-share error | 11.69 pp | 4.32 pp (signed −4.0) | 3.24 pp |
| Mean Dice | 0.781 | 0.858 | 0.874 |
| Mean F1 at IoU 0.5 | 0.575 | 0.577 | 0.548 |
| Cells predicted per image (annotated 308) | 210 | 287 | not computed |

Better than the default in 5 of 5 folds. F1 is unchanged, and the cell count is close to the annotated one, so it avoids the
over-splitting of the per-fold tuned setting. It still under-estimates fat by about 4 pp, and Positiv 11 stays the worst
image (−20.1 pp; default −33.3 pp). If the rule were applied it would pass, but a setting named after seeing the held-out
results needs an untouched check, and no untouched human image is left.
Files: `results/kfold5_fixed_cp0_flow0.6/` (`summary.json`, `heldout_per_image.csv`). W&B run tagged `post-hoc` (numbers only).

### Prediction-option batch (5-fold models, no retraining)

`kfold_predict_options.py`: 13 options fixed in the file before the run. Per fold the option is picked on the 3 check images
only (rule: among options whose check F1@0.5 is at most 0.02 below the default's, lowest |fat error|); the 3 held-out images
are then scored with the default and with the picked option. Not post-hoc.

| Pooled, 15 held-out images | Default | Picked option |
|---|---|---|
| Mean abs. fat-share error | 11.69 pp | **3.60 pp** (signed −2.2) |
| Mean Dice | 0.781 | 0.872 |
| Mean F1 at IoU 0.5 | 0.575 | 0.582 |
| Cells predicted per image (annotated 308) | 210 | 280 |

Picked: `niter 2000` + flow 0.6 in folds 0, 1, 2, 4 and `bsize 512` + flow 0.6 in fold 3; better than the default in 5 of 5 folds.

| Option (mean of the check images) | Fat error, flow 0.4 | Fat error, flow 0.6 | F1@0.5, flow 0.4 / 0.6 |
|---|---|---|---|
| nothing changed | 11.75 pp | 4.16 pp | 0.581 / 0.584 |
| niter 2000 | 11.12 pp | 3.27 pp | 0.578 / 0.587 |
| bsize 512 | 11.69 pp | 3.85 pp | 0.570 / 0.581 |
| min_size 500 | 11.80 pp | 4.26 pp | 0.581 / 0.590 |
| diameter 50 | 12.70 pp | 4.33 pp | 0.504 / 0.531 |
| cellprob −1 / −2 / −3 alone | 10.68 / 11.82 / 13.98 pp | not tried | 0.564 / 0.517 / 0.468 |

Reading: the flow threshold is the lever that matters; cell probability alone does not recover the area (worse at −2, −3);
diameter 50 hurts F1; `niter 2000` gives a small gain (about 0.9 pp, near noise with one seed). One setting gives both
fat share and cell count, so the "area from relaxed, count from strict" hybrid is not needed. Still one seed per fold and no
untouched images. Files: `results/kfold5_predict_options/`. W&B run `82845y3z` (numbers only).

### Colour / tone augmentation (negative result)

Idea from looking at the images: some are dark blue, some pale grey, and 9 training images may not cover both.
`finetune_human.py --color-aug-copies 4` adds 4 jittered copies of each train image (per-channel gamma 0.7-1.4, 30 % grey,
20 % channel shuffle; masks unchanged). Cellpose normalises each image, so plain gain/offset would be cancelled.
`run_kfold_coloraug.sh`: 45 images x 20 epochs (same number of crops as 9 x 100), same 5 folds, seed 0, then the same 13
prediction options and picking rule. About 14.5 min per fold.

| Pooled, 15 held-out images | No augmentation | Colour augmentation |
|---|---|---|
| Default settings, fat-share error | 11.69 pp | 11.50 pp |
| Picked option, fat-share error | 3.60 pp | 3.16 pp |
| Picked option, Dice / F1@0.5 | 0.872 / 0.582 | 0.877 / 0.583 |
| Cells per image (annotated 308) | 280 | 289 |

The 0.44 pp difference is inside the noise (seed spread was about 0.5 pp; one seed per fold), Dice and F1 are unchanged, and
Positiv 11 stays the worst image (17.7 pp vs 16.8 pp). The picked option was `niter 2000` + flow 0.6 in every fold (mixed
before). **Conclusion: no clear benefit; image-to-image colour differences are not what limits the model.** The code stays as
an off-by-default option. Files: `results/kfold5_coloraug/`. W&B: options run `h67p6n3t`, fold runs tagged `coloraug` (numbers only).

### Foreground map and bias correction (negative result)

`kfold_foreground_bias.py`, set up before any result, same five fold models, no retraining.
**A (foreground map):** fat share = share of pixels with cellprob > t, skipping the split into cells and the flow filter;
t picked per fold on the check images from {-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2}.
**B (bias correction):** subtract the mean signed error of the OTHER folds' held-out images (12 images).
Reference: instances with flow 0.6, niter 2000, cellprob 0 (same setting in all folds).
Rule: better only if pooled |error| is at least 0.5 pp lower and lower in at least 4 of 5 folds.

| Pooled, 15 held-out images | Mean abs. error | Signed | Median | Worst image | Rule |
|---|---|---|---|---|---|
| Reference (instances) | 3.22 pp | -1.80 | 1.97 | 16.8 | |
| Instances + bias correction | 3.21 pp | 0.00 | 1.98 | 15.9 | not better |
| A foreground map | 3.31 pp | +0.12 | 2.57 | 10.4 | not better |
| A + bias correction | 3.76 pp | 0.00 | 2.65 | 11.1 | not better |

Bias correction removes the average offset but not the error (the error is a few images off in different directions).
The foreground map trades a better worst case (Positiv 11: 62.9 % predicted, 73.3 % annotated) for a worse typical image
(median 2.57 vs 1.97 pp) and the same mean; its Dice is slightly higher (0.893 vs 0.877). Most folds picked t = 0.
**Conclusion: about 3.2-3.6 pp looks like the level this approach reaches with 9 training images; neither idea beats it.**
The reference is 3.22 pp here and 3.60 pp in the option batch (that batch picked the option per fold). Files:
`results/kfold5_foreground_bias/`. W&B: a run named `*_human_bf_kfold_foreground_bias` (numbers only).

### Three seeds per fold (negative result)

`run_kfold_seeds.sh` and `kfold_seed_average.py`, set up before any result: seeds 1 and 2 trained for every fold (seed 0 is the
5-fold above), same split, flow 0.6, niter 2000, cellprob 0. Rule: averaging the three seeds' predicted fat share counts as better
only if its error is at least 0.5 pp below the mean per-seed error.

| Pooled, 15 held-out images | Mean abs. error |
|---|---|
| Seed 0 / 1 / 2 | 3.22 / 3.14 / 3.54 pp |
| Single seed (mean +- SD) | 3.30 +- 0.21 pp |
| Seed average | 3.30 pp (rule: not better) |

The predicted fat share of one image moves by about 0.5 pp between seeds (mean SD), so the error is not training luck. It is the
same few images every time: Positiv 11 (55.4 % predicted on average vs 73.3 % annotated, 17.9 pp) and Positiv 6 (low in all seeds).
**Conclusion: seed noise is about 0.2 pp; a seed ensemble does not help.** Files: `results/kfold5_seed_average/`.
W&B: a run named `*_human_bf_kfold_seed_average` (numbers only).

### Unlabelled human images: do the five fold models agree? (check, not a score)

`unlabelled_consistency.py` runs the five 5-fold models (seed 0; cellprob 0, flow 0.6, niter 2000) on the 36 unlabelled
`human_bf_images_only` images. There are no labels, so this gives no error, only agreement between models.

| 36 unlabelled images | Result |
|---|---|
| Predicted fat share, mean (range) | 44.5 % (31.8 to 56.0 %) |
| Disagreement between the 5 models (SD): mean / max | 0.75 / 1.66 pp |
| Images with SD above 3 pp | 0 |

The models give stable answers, and the mean is close to the labelled images (about 46 %). Agreement is not accuracy: the models
share the same systematic mistakes (fattest labelled images underestimated), and nothing here is predicted above 56 %, so it
says nothing about very fat images. Files: `results/unlabelled_consistency/`. W&B: run `2026-12-07_human_bf_unlabelled_consistency` (numbers only).

### Pig pretraining, then human 5-fold (negative result, run 7 Dec 2026)

cpdino-vitb was first trained on the 18 pig brightfield train images (`splits/porcine_bf_v1.json`, raw input, 100 epochs,
seed 0, Mac; 4 pig check images 1.13 pp; pig test images not used), then fine-tuned in each of the five human folds starting
from those weights (`--base-weights`; same splits and settings, seed 0). Rule, stated before the result: better only if the
pooled error on the 15 held-out images is at least 0.5 pp below the plain 5-fold.

| Pooled, 15 held-out images | Plain | Pig-pretrained | Rule |
|---|---|---|---|
| Cellprob 0, flow 0.6, niter 2000 (main comparison) | 3.22 pp | 3.13 pp | not better |
| Default prediction settings | 11.69 pp | 11.34 pp | not better |
| Setting picked per fold on the check images (not part of the rule) | 3.24 pp | 2.55 pp | not counted |

At the main setting 7 of 15 images improved and 8 got worse; Dice and F1@0.5 are about the same; Positiv 11 went from 16.8 to
18.6 pp. The gap in the last row comes mostly from fold 2 (3.72 to 1.02 pp; about 0.54 of the 0.69 pp), and that row was not
named in the rule. **Conclusion: no clear benefit from pig pretraining with these data.**
Interruption: the Mac's battery ran out during fold 2; fold 2 was restarted from the beginning (same seed and settings) and
folds 3 and 4 followed. The partial run is not used. Files: `results/kfold5_pigpre/`. W&B (numbers only): pig training
`8vdifryf`, comparison run `0od4qvru`, fold runs tagged `pigpre`.

### 12 training images, and CLAHE (negative results, run 8 Dec 2026)

Rule, stated before any result: better only if the pooled error on the 15 held-out images is at least 0.5 pp below the
baseline (3.22 pp) AND lower in at least 4 of 5 folds. Setting: cellprob 0, flow 0.6, niter 2000, seed 0.

| Variant | Mean abs. error | Folds better | Images better | Verdict |
|---|---|---|---|---|
| Check images added to training (12 instead of 9; `--train-on-check`) | 3.06 pp | 4/5 | 10/15 | not better (gain 0.16 pp) |
| IMES CLAHE input at training and prediction (`--preprocess imes_clahe`) | 3.24 pp | 3/5 | 8/15 | not better |

With `--train-on-check` the check-image scores of those runs are not unseen and are not used. Files: `results/kfold5_train12/`,
`results/kfold5_clahe/`. W&B (numbers only): `vp4uvhug`, `lpmt6j2x`.

### Pig-trained models on human images, no human training (run 8 Dec 2026)

`transfer_to_human.py`: all 15 annotated human images are unseen. Seed 0 of each model, each with the preprocessing it was
trained with (ViT-L: CLAHE; others: raw). The ViT-B pig model was trained on the Mac, cpsam and ViT-L on CAIRO. Settings fixed
before the run; nothing tuned. Mean absolute fat-share error (pp):

| Model | Downloaded, default | Pig-trained, default | Downloaded, flow 0.6 | Pig-trained, flow 0.6 |
|---|---|---|---|---|
| cpsam | 28.5 | 15.2 | 23.6 | 9.6 |
| cpdino ViT-L | 28.5 | 20.6 | 23.4 | 16.2 |
| cpdino ViT-B | 29.8 | 17.4 | 24.7 | 13.5 |

Every model underestimates the fat share on average. Pig training helps a lot against the downloaded weights but stays far from
a model fine-tuned on 9 human images (ViT-B: 11.7 default, 3.2 flow 0.6). One seed per model, so the ranking between the three
is not established; for ViT-L, model and CLAHE input cannot be separated. "flow 0.6" (with niter 2000) was chosen earlier on
human data for another model. Files: `results/pig_transfer/`. W&B (numbers only): `x5bwugza`.

### cpsam fine-tuned on the human images (run 8 Dec 2026)

Same five folds, 9 training images, 100 epochs, seed 0, `--base-model cpsam` (256 x 256 tiles, as Cellpose requires). Same rule
as above. Each fold's weights were deleted after scoring (low disk space), so they are not available.

| 15 held-out images | cpdino ViT-B | cpsam |
|---|---|---|
| Mean abs. error, flow 0.6 setting (rule) | 3.22 pp | 2.84 pp |
| Mean abs. error, default setting | 11.69 pp | 11.77 pp |
| Worst image | 16.8 pp | 16.0 pp |

4 of 5 folds and 9 of 15 images better, but the gain (0.38 pp) is below the 0.5 pp of the rule: **not counted as better**. One
seed. The flow 0.6 setting was chosen earlier for ViT-B. Files: `results/kfold5_cpsam/`. W&B (numbers only): `qlieirds`.

### Model agreement, and can disagreement flag bad images? (8 Dec 2026, saved predictions only)

`agreement_and_flags.py`. **A:** the three pig-trained models (no human training, default setting) grouped at IoU >= 0.30.

| Found by | Share of cell groups | Matches an annotated cell, IoU >= 0.3 | IoU >= 0.5 |
|---|---|---|---|
| all 3 | 62 % | 82 % | 55 % |
| 2 | 17 % | 65 % | 34 % |
| 1 | 20 % | 50 % | 24 % |

Agreement carries information but is not ground truth. Even the union of all three underestimates the fat share by 12.7 pp
on average: voting cannot recover what all models miss. Unlike `active_learning_2.0`, groups are built in a fixed model order
(no cell probabilities saved), and these models never trained on human cells.

**B (negative):** no disagreement signal showed which images have a large error. Bar fixed beforehand: Spearman >= 0.6,
>= 0.5 without Positiv_11, and 2 of the 3 worst images in the top 3. Best: default vs flow 0.6 gap, 0.41 (0.28 without
Positiv_11); spread of pig models 0.16; spread across seeds 0.05; ViT-B vs cpsam gap -0.04. 15 images only.
Files: `results/agreement_and_flags/`. Overlays stay local. W&B (numbers only): `1nmpyx4z`.

### cpsam vs ViT-B with three seeds each (8 Dec 2026)

cpsam seeds 1 and 2 added for all five folds; ViT-B seeds are the ones above. Flow 0.6 setting. Same bar (gain >= 0.5 pp and
better in >= 4 of 5 folds). **This check was added after seeing cpsam seed 0.**

| 15 held-out images | cpdino ViT-B | cpsam |
|---|---|---|
| Seeds 0 / 1 / 2 | 3.22 / 3.14 / 3.54 pp | 2.84 / 2.65 / 3.05 pp |
| Mean of the three | 3.30 pp | 2.85 pp |

4 of 5 folds better, gain 0.45 pp: **below the bar, not counted as better.** cpsam was lower with every seed, so a small
advantage is likely but not established. Weights were deleted after scoring. Files: `results/cpsam_three_seeds/`.
W&B (numbers only): `9x5z1zyt`.

## Human phase-contrast: first baseline (8 Dec 2026)

`make_human_ph_folds.py` (3-channel copies outside the repo, 4 folds in `splits/human_ph_kfold4_v1/`), `ph_eval.py`.
10 of 11 annotated images; `VID3860_B6` is left out because its instance file has 18 layers (to be clarified). The three
Incucyte frames (one well, three time points) are held out together. ViT-B: 100 epochs, seed 0, training on all non-held-out
images. Nothing tuned. Default setting:

| 10 images | Mean abs. fat-share error | Dice |
|---|---|---|
| Downloaded models, no training | 9.5 to 12.9 pp | 0.08 to 0.10 |
| Trivial: mean fat share of the training images | 6.4 pp | |
| ViT-B fine-tuned (flow 0.6: 2.2 pp) | 2.4 pp | 0.61 |

Fat shares are small here (1 to 26 %), so 2.4 pp is a large relative error. 7 VID3860 wells (other wells in training):
1.7 pp. 3 Incucyte images (training only on VID3860): 4.0 pp, only about a quarter to a third of the fat found. Few images,
two sources, one seed. Files: `results/human_ph_baseline/`. W&B (numbers only): `i7z4cuad`.

### Demo: image in, fat share out

`fat_percent.py --weights <model> --out <folder outside the repo> image ...` writes the fat share and an outline picture.
A research demo: the roughly 3 pp error applies only to images like the 15 brightfield ones.

## What this does not show

- The zero-shot and fine-tuned rows at the top use only 3 check images; the 5-fold and transfer tables use all 15. One split.
- The diameter was not tuned; thresholds were tuned only inside the 5-fold above.
- Weights, images, masks and overlays are not stored here (IMES data stays out of the repo).

## Files

| File | What it does |
|---|---|
| `make_human_split.py` | Makes the split (prints by default; `--write` never overwrites) |
| `make_human_kfold.py`, `run_kfold.sh`, `kfold_eval.py` | The 5-fold (see above) |
| `run_kfold_coloraug.sh` | The 5-fold with colour-jitter augmentation (negative result, see above) |
| `kfold_foreground_bias.py` | Foreground-map fat share and bias correction on the 5-fold models (negative result) |
| `run_kfold_seeds.sh`, `kfold_seed_average.py` | Seeds 1 and 2 for every fold and the seed average (negative result) |
| `unlabelled_consistency.py` | Agreement of the five fold models on the 36 unlabelled images (check, no labels) |
| `kfold_pigpre_compare.py` | Plain vs pig-pretrained 5-fold at one fixed setting (negative result) |
| `kfold_arm_compare.py` | One 5-fold variant against the baseline, with the rule (12 images, CLAHE) |
| `transfer_to_human.py` | Pig-trained and downloaded models on the 15 human images, no human training |
| `agreement_and_flags.py` | Agreement of the pig models, and whether disagreement flags bad images |
| `cpsam_three_seeds.py` | cpsam vs ViT-B, three seeds each |
| `make_human_ph_folds.py`, `ph_eval.py` | Human phase-contrast baseline |
| `fat_percent.py` | Demo: fat share and outline picture for any image |
| `kfold_predict_options.py` | Tries 13 prediction options on the 5-fold models, picks on the check images, scores the held-out images |
| `kfold_fixed_setting.py` | Scores the 5-fold held-out images with one fixed setting (post-hoc follow-up) |
| `finetune_human.py` | Fine-tunes cpdino-vitb on the train images on a Mac (v1's script needs CUDA and is unchanged), scores the check images, logs numbers to W&B |
| `results/` | Scores from the runs above; paths in the configs are shortened to `<local>/` |

W&B (project `cellfoundry`, numbers only): zero-shot `fcx77vyl`; fine-tuning seed 0 `trt2zzpk`, seed 1 `vzbakjoj`,
seed 2 `kaxf04bc`. The runs are in one personal workspace, so teammates need an invite to open them.
