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

## What this does not show

- Only 3 check images, one split. No comparison with a pig-trained model applied to human images.
- The diameter was not tuned; thresholds were tuned only inside the 5-fold above.
- Weights, images, masks and overlays are not stored here (IMES data stays out of the repo).

## Files

| File | What it does |
|---|---|
| `make_human_split.py` | Makes the split (prints by default; `--write` never overwrites) |
| `make_human_kfold.py`, `run_kfold.sh`, `kfold_eval.py` | The 5-fold (see above) |
| `kfold_fixed_setting.py` | Scores the 5-fold held-out images with one fixed setting (post-hoc follow-up) |
| `finetune_human.py` | Fine-tunes cpdino-vitb on the train images on a Mac (v1's script needs CUDA and is unchanged), scores the check images, logs numbers to W&B |
| `results/` | Scores from the runs above; paths in the configs are shortened to `<local>/` |

W&B (project `cellfoundry`, numbers only): zero-shot `fcx77vyl`; fine-tuning seed 0 `trt2zzpk`, seed 1 `vzbakjoj`,
seed 2 `kaxf04bc`. The runs are in one personal workspace, so teammates need an invite to open them.
