# Ablation study: cpdino-vitb pipeline v2

30 Dec 2026 · Priyam Jha

We changed one thing at a time in the pipeline, 21 techniques in total, and compared each with the same baseline. None was adopted.

## Baseline and thresholds (Stage 0)

The baseline is cpdino-vitb fine-tuned on 18 porcine bright-field images: 100 epochs, learning rate 1e-5, batch size 1, one random 384 px crop per image and epoch. Its augmentation is a horizontal flip, rotation by ±180° and scaling by 0.75–1.25.

**Miss** is the mean absolute error of the fat % in percentage points (pp), so lower is better. It is measured on 3 check images with fat cells; a fourth check image with almost no fat cells (5) serves as control. **Gain** is the baseline miss minus the miss of the technique.

| Baseline run | Miss (pp) | Dice | F1@0.7 | Control error (pp) |
| --- | --- | --- | --- | --- |
| Seed 0 | 1.310 | 0.878 | 0.660 | 0.074 |
| Seed 1 | 1.715 | 0.873 | 0.668 | 0.003 |
| Seed 2 | 1.601 | 0.873 | 0.677 | 0.074 |
| Average | 1.542 | 0.875 | 0.668 | 0.050 |

Every threshold was fixed before the results it was used for.

| Experiment | Runs | Adopt | Borderline: train 2 more seeds | Reject |
| --- | --- | --- | --- | --- |
| Augmentation | Seed 0 | Gain of at least 0.4 pp | Gain of 0.2–0.4 pp | Gain below 0.2 pp |
| Sampling, preprocessing, training settings | Seed 0 | Miss of 1.10 pp or lower | Miss above 1.10 and up to 1.20 pp | Miss above 1.20 pp |
| Prediction settings | 3 baseline models (same images, seeds 0, 1, 2) | Average gain of at least 0.2 pp, and better for all 3 models | – | Otherwise |
| 4-fold check of a candidate | 4 models (baseline settings, each trained without one group of images) | Average gain of at least 0.2 pp, and better in at least 3 of 4 folds | – | Otherwise |

Three safeguards applied everywhere: the control error may not rise by more than 0.2 pp, Dice may not fall by more than 0.01, and F1@0.7 may not fall by more than 0.025.

## Ablation 1: augmentation (Stage 1)

All 11 extra augmentations were rejected; the best one, gamma, gained only 0.09 pp. Each was added to the baseline augmentation and compared with seed 0 (miss 1.310 pp). Unless noted, it was applied to a crop with probability 0.5.

| Technique | Setting | Miss (pp) | Gain (pp) | Dice | F1@0.7 | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Brightness | Shift by −0.10 to +0.10 | 1.348 | −0.038 | 0.878 | 0.663 | Not adopted |
| Contrast | Factor 0.8–1.25 around the crop mean | 1.340 | −0.030 | 0.879 | 0.664 | Not adopted |
| Gamma | Gamma 0.7–1.4 | 1.221 | +0.089 | 0.876 | 0.663 | Not adopted |
| Illumination gradient | Linear ramp up to ±15% | 1.356 | −0.047 | 0.877 | 0.662 | Not adopted |
| Gaussian blur | Sigma 0.5–1.5 px | 1.714 | −0.404 | 0.877 | 0.662 | Not adopted |
| Gaussian noise | Standard deviation up to 0.03 | 1.377 | −0.067 | 0.878 | 0.666 | Not adopted |
| Colour jitter | Per channel: factor 0.9–1.1, shift ±0.03 | 1.298 | +0.012 | 0.878 | 0.663 | Not adopted |
| Random greyscale | Probability 0.2 | 1.332 | −0.023 | 0.877 | 0.661 | Not adopted |
| Wider scale range | 0.5–1.5 instead of 0.75–1.25, always on | 1.361 | −0.051 | 0.876 | 0.664 | Not adopted |
| Elastic deformation | Sigma 16 px, at most 4 px displacement | 1.352 | −0.043 | 0.878 | 0.660 | Not adopted |
| Shear and stretch | Shear ±0.1, aspect ratio 0.9–1.1 | 1.406 | −0.096 | 0.876 | 0.655 | Not adopted |

Brightness, contrast, gamma, illumination, noise and colour values refer to the normalised crop, where 0 is the 1st and 1 the 99th percentile of the image. The control error stayed between 0.058 and 0.109 pp, so no safeguard failed.

## Ablation 2: sampling, preprocessing and training settings (Stages 2–4)

All 5 techniques missed the 1.10 pp line; enlarging the images came closest with 1.321 pp. Techniques that see the same crops as seed 0 are compared with seed 0 (1.310 pp), the others with the 3-seed average (1.542 pp).

| Technique | Baseline setting | Tested setting | Compared with | Miss (pp) | Gain (pp) | Control error (pp) | Dice | F1@0.7 | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| More crops (sampling) | 1 crop per image and epoch | 4 crops per image and epoch | Average | 2.361 | −0.819 | 0.223 | 0.878 | 0.676 | Not adopted |
| Focus on big-droplet images (sampling) | Each image once per epoch | Positiv\_21, 24 and 25 twice per epoch, same number of steps | Average | 1.630 | −0.088 | 0.065 | 0.877 | 0.675 | Not adopted |
| Larger images (preprocessing) | Original size | Enlarged 1.5 times in training and prediction | Average | 1.321 | +0.221 | 0.062 | 0.882 | 0.671 | Not adopted |
| Light correction (preprocessing) | None | Smooth background light removed in training and prediction | Seed 0 | 1.377 | −0.067 | 0.098 | 0.877 | 0.663 | Not adopted |
| Higher learning rate (training) | 1e-5 | 3e-5, same schedule | Seed 0 | 1.629 | −0.319 | 0.145 | 0.881 | 0.696 | Not adopted |

The higher learning rate gave the best F1@0.7 of these runs but a worse fat %, which is the measure we decide on.

## Ablation 3: prediction settings (Stage 5)

Only the flow threshold of 0.6 passed on the check images, so it became the one candidate. No training was needed: each setting was applied to the 3 baseline models, and the table shows the averages (baseline miss 1.542 pp).

| Technique | Baseline setting | Tested setting | Miss (pp) | Gain (pp) | Control error (pp) | Dice | F1@0.7 | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Cell-probability threshold | 0.0 | −1.0 | 2.159 | −0.617 | 0.064 | 0.851 | 0.611 | Not adopted (Dice and F1 safeguards also failed) |
| Cell-probability threshold | 0.0 | −0.5 | 1.588 | −0.046 | 0.047 | 0.867 | 0.645 | Not adopted |
| Cell-probability threshold | 0.0 | +0.5 | 2.435 | −0.893 | 0.100 | 0.872 | 0.664 | Not adopted |
| Flow threshold | 0.4 | 0.6 | 1.294 | +0.248 | 0.044 | 0.885 | 0.654 | Candidate, then not adopted after the 4-fold check |
| Larger images at prediction only | Original size | Enlarged 1.5 times | 2.067 | −0.525 | 0.052 | 0.866 | 0.662 | Not adopted |

## 4-fold check of the candidate (Stage 6)

The flow threshold of 0.6 did not hold up on more images: the miss rose by 0.056 pp instead of falling by the required 0.2 pp. Four models were trained with the baseline settings on the 22 non-test images, and each predicted only the images it had not seen (20 with fat cells, 2 controls).

| Flow threshold | Miss (pp) | Dice | F1@0.5 | F1@0.7 | Control error (pp) |
| --- | --- | --- | --- | --- | --- |
| 0.4 (baseline) | 2.466 | 0.857 | 0.813 | 0.644 | 0.346 |
| 0.6 | 2.522 | 0.863 | 0.804 | 0.633 | 0.346 |

It was better in 2 of 4 folds (3 were required), with 11 images better and 9 worse. Decision: not adopted.

## Final decision and summary

**The baseline pipeline stays unchanged.** We tested 21 techniques one at a time: 11 augmentations, 2 sampling methods, 2 preprocessing steps, 1 training setting and 5 prediction settings. Twenty did not reach the threshold on the check images, and 17 of the 21 gave no gain at all. The flow threshold of 0.6 was the only one to pass, but the 4-fold check on 20 images did not confirm it. The study has limits: decisions rest on 3 check images and mostly one training run per technique, so a small real improvement could have been missed. The outlines in the training masks also differ in style, some loose and some tight, which may hide small gains. The 6 test images were not used in this study.
