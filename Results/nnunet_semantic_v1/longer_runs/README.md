# nnU-Net longer runs (50 and 100 epochs), validation only

Run on CAIRO, 9 to 16 Nov 2026, same split `porcine_bf_v1` and same setup as the 10-epoch runs in the parent folder, 3 repeats each.
Only score tables, configs and logs are committed. Masks, prediction images and weights are not.

## Validation (3 fat images), |fat % error| in pp, mean ± sd over 3 repeats
| Epochs | Error |
|---|---|
| 10 | 3.14 ± 0.22 (parent README) |
| 50 | 3.17 ± 0.19 (3.35, 2.97, 3.18) |
| 100 | 2.84 ± 0.11 (2.96, 2.76, 2.80) |

100 epochs is 0.30 pp better than 10 epochs, which is under the 0.5 pp improvement rule, so it does not count as an improvement.
The test set was not run for these.

## ignore_masks_v1
`summary.csv` and `config.json` describe the ignore regions: cpsam cells that are mostly not covered by the annotation (`new_frac` 0.1, minimum area 150 px, dilated by 3 px).
Training images got these regions; control images got an empty mask. About 1.7 % of pixels were ignored. The mask images themselves are not committed.
