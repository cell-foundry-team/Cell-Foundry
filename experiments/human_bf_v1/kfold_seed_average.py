"""Seed spread and seed average of the human 5-fold (no new decisions). Set up before any result.

Each runs root holds fold0..fold4, one trained model per fold (one root per seed). For every held-out image each model predicts
with ONE fixed setting, the best one found earlier (cellprob 0, flow 0.6, niter 2000). Reported:
  per seed:      pooled mean |fat-share error| over the 15 held-out images
  spread:        mean and SD of that number over seeds; mean over images of the SD of the predicted fat share across seeds
  seed average:  error of the mean predicted fat share over seeds (a simple ensemble of the fat-share numbers)
Rule (fixed beforehand): the seed average counts as better than the typical single seed only if it is at least 0.5 pp lower
than the mean of the per-seed errors. Numbers go to W&B (project cellfoundry) unless --no-wandb. No images written.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--runs-roots", type=Path, nargs="+", required=True, help="one root per seed, first = seed 0")
    p.add_argument("--group-dir", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from skimage import io
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for f in sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json")):
        rec = load_split(f); k = rec["fold"]
        for si, root in enumerate(a.runs_roots):
            wp = glob.glob(str(root / f"fold{k}" / "*" / "models" / "*"))
            if len(wp) != 1:
                raise SystemExit(f"seed {si} fold {k}: expected one weights file under {root}, found {len(wp)}")
            model = load_cellpose(wp[0], use_gpu=True)
            for n in rec["splits"]["test"]:
                img = io.imread(find_image(a.group_dir, n))[..., :3]; gt = load_labels(find_gt(a.group_dir, n)) > 0
                masks, _, _ = model.eval(img, batch_size=1, normalize=True, flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)
                rows.append({"fold": k, "seed_index": si, "image": n, "fat_pct_true": round(100 * gt.mean(), 3),
                             "fat_pct_pred": round(100 * (masks > 0).mean(), 3)})
            print(f"fold {k} seed {si} done", flush=True)
            del model
    with (a.out / "heldout_per_image_per_seed.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    seeds = sorted({r["seed_index"] for r in rows}); images = sorted({r["image"] for r in rows})
    per_seed = {s: float(np.mean([abs(r["fat_pct_pred"] - r["fat_pct_true"]) for r in rows if r["seed_index"] == s])) for s in seeds}
    avg_err, sds, per_image = [], [], []
    for im in images:
        rs = [r for r in rows if r["image"] == im]
        pred = np.array([r["fat_pct_pred"] for r in sorted(rs, key=lambda r: r["seed_index"])]); t = rs[0]["fat_pct_true"]
        avg_err.append(abs(pred.mean() - t)); sds.append(float(pred.std(ddof=1)))
        per_image.append({"image": im, "true": t, "pred_per_seed": pred.round(2).tolist(), "mean_pred": round(float(pred.mean()), 2),
                          "abs_err_of_mean": round(float(abs(pred.mean() - t)), 2), "sd_across_seeds": round(float(pred.std(ddof=1)), 2)})
    vals = list(per_seed.values())
    s = {"n_seeds": len(seeds), "per_seed_abs_err": per_seed, "per_seed_mean": float(np.mean(vals)), "per_seed_sd": float(np.std(vals, ddof=1)),
         "seed_average_abs_err": float(np.mean(avg_err)), "mean_sd_of_prediction_across_seeds": float(np.mean(sds)),
         "worst_image_abs_err_of_mean": float(max(avg_err)),
         "seed_average_better": bool(np.mean(vals) - np.mean(avg_err) >= 0.5), "per_image": per_image, "setting": "cellprob 0, flow 0.6, niter 2000"}
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in s.items() if k != "per_image"}, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_seed_average", group="human_bf_v1",
                         job_type="kfold-seed-average", tags=["human", "bf", "cpdino-vitb", "kfold"], config={"setting": s["setting"]})
        for k in ("per_seed_mean", "per_seed_sd", "seed_average_abs_err", "mean_sd_of_prediction_across_seeds", "worst_image_abs_err_of_mean"):
            run.summary[f"heldout_pooled/{k}"] = s[k]
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
