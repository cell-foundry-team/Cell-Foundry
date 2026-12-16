"""Two ways to improve the fat share on the human 5-fold models, no retraining. Set up before any result.

A  FOREGROUND MAP: fat share = share of pixels with cellprob > t, straight from the model's per-pixel cell probability
   (skips splitting into cells and Cellpose's flow-error filter, which drops masks). t is picked per fold on the CHECK
   (val) images, grid {-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 2}, lowest mean |error|; the HELD-OUT images are scored once.
B  BIAS CORRECTION: subtract the average signed error measured on OTHER folds' held-out images (12 images, never the
   fold's own) from the fold's held-out predictions. Applied to A and to the instance method (niter 2000, flow 0.6,
   cellprob 0), the best prediction setting so far.

Reference = the instance method without correction. Rule (fixed beforehand): a variant counts as better only if the pooled
mean |error| over the 15 held-out images is at least 0.5 pp lower (the seed noise level) and it is lower in at least 4 of 5 folds.
Reported: pooled |error|, signed error, foreground Dice, per fold. Numbers go to W&B unless --no-wandb. No images written.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402

GRID = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True); p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from skimage import io
    a.out.mkdir(parents=True, exist_ok=False)
    rows, picks = [], []
    for f in sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json")):
        rec = load_split(f); k = rec["fold"]
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected one weights file, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)

        def maps(name):
            img = io.imread(find_image(a.group_dir, name))[..., :3]; gt = load_labels(find_gt(a.group_dir, name)) > 0
            _, fl, _ = model.eval(img, batch_size=1, normalize=True, compute_masks=False)
            return fl[2], gt

        val_err = {t: [] for t in GRID}
        for n in rec["splits"]["val"]:
            cp, gt = maps(n)
            for t in GRID:
                val_err[t].append(abs(100 * ((cp > t).mean() - gt.mean())))
        best = min(GRID, key=lambda t: (round(float(np.mean(val_err[t])), 6), abs(t)))
        picks.append({"fold": k, "picked_t": best, "val_err_t0": round(float(np.mean(val_err[0.0])), 3), "val_err_picked": round(float(np.mean(val_err[best])), 3)})
        print(f"fold {k}: picked cellprob>{best} | check |err| t=0 {np.mean(val_err[0.0]):.2f} -> {np.mean(val_err[best]):.2f}", flush=True)
        for n in rec["splits"]["test"]:
            img = io.imread(find_image(a.group_dir, n))[..., :3]; gt = load_labels(find_gt(a.group_dir, n)) > 0
            masks, fl, _ = model.eval(img, batch_size=1, normalize=True, flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)
            for method, pred in (("A_foreground", fl[2] > best), ("instance", masks > 0)):
                rows.append({"fold": k, "image": n, "method": method, "fat_pct_true": round(100 * gt.mean(), 3),
                             "fat_pct_pred": round(100 * pred.mean(), 3), "signed_raw": 100 * (pred.mean() - gt.mean()),
                             "dice": round(float(2 * (gt & pred).sum() / (gt.sum() + pred.sum())), 4)})
        del model
    # B: bias from the other folds' held-out images
    for r in rows:
        others = [x["signed_raw"] for x in rows if x["method"] == r["method"] and x["fold"] != r["fold"]]
        r["bias_from_other_folds"] = round(float(np.mean(others)), 3)
    variants = {}
    for method in ("instance", "A_foreground"):
        for corrected in (False, True):
            name = method + ("+bias" if corrected else "")
            rs = [r for r in rows if r["method"] == method]
            err = [abs(r["signed_raw"] - (r["bias_from_other_folds"] if corrected else 0)) for r in rs]
            sgn = [r["signed_raw"] - (r["bias_from_other_folds"] if corrected else 0) for r in rs]
            fold_means = {k: float(np.mean([e for e, r in zip(err, rs) if r["fold"] == k])) for k in sorted({r["fold"] for r in rs})}
            variants[name] = {"abs_err": float(np.mean(err)), "signed_err": float(np.mean(sgn)),
                              "dice": float(np.mean([r["dice"] for r in rs])), "fold_abs_err": fold_means,
                              "worst_image_abs_err": float(max(err)), "median_abs_err": float(np.median(err))}
    ref = variants["instance"]
    for name, v in variants.items():
        v["better_than_instance"] = bool(ref["abs_err"] - v["abs_err"] >= 0.5 and sum(v["fold_abs_err"][k] < ref["fold_abs_err"][k] for k in ref["fold_abs_err"]) >= 4) if name != "instance" else None
    with (a.out / "heldout_per_image.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (a.out / "picked.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(picks[0])); w.writeheader(); w.writerows(picks)
    (a.out / "summary.json").write_text(json.dumps({"variants": variants, "picks": picks, "grid": GRID, "post_hoc": False}, indent=2), encoding="utf-8")
    print(json.dumps(variants, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_foreground_bias", group="human_bf_v1",
                         job_type="kfold-foreground-bias", tags=["human", "bf", "cpdino-vitb", "kfold"], config={"grid": GRID})
        for name, v in variants.items():
            for m in ("abs_err", "signed_err", "dice", "median_abs_err", "worst_image_abs_err"):
                run.summary[f"heldout_pooled/{name}/{m}"] = v[m]
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
