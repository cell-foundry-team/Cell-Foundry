# Human brightfield: split, zero-shot check and cpdino-vitb fine-tuning (first look)

**Data:** `Training_human_bf` (15 annotated images, 1920 × 1080, all differentiated, no control image; not in the repo)
**Status:** 6 Dec 2026. Check images only. **The 3 test images were never read.** Split seed 42 is not yet agreed by the team.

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

## What this does not show

- Only 3 check images, one split. No comparison with a pig-trained model applied to human images.
- The prediction settings (thresholds, diameter) were not tuned.
- Weights, images, masks and overlays are not stored here (IMES data stays out of the repo).

## Files

| File | What it does |
|---|---|
| `make_human_split.py` | Makes the split (prints by default; `--write` never overwrites) |
| `finetune_human.py` | Fine-tunes cpdino-vitb on the train images on a Mac (v1's script needs CUDA and is unchanged), scores the check images, logs numbers to W&B |
| `results/` | Scores from the runs above; paths in the configs are shortened to `<local>/` |

W&B (project `cellfoundry`, numbers only): zero-shot `fcx77vyl`; fine-tuning seed 0 `trt2zzpk`, seed 1 `vzbakjoj`,
seed 2 `kaxf04bc`. The runs are in one personal workspace, so teammates need an invite to open them.
