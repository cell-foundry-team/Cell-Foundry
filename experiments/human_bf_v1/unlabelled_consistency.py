"""Run the five 5-fold models (seed 0) on UNLABELLED human brightfield images and report how much they agree.

No labels, so no error: this only shows whether the fat share is stable across models (spread) and plausible (range
compared with the 15 labelled images). Setting: cellprob 0, flow 0.6, niter 2000 (same as the seed average).

    cellpose-env/.venv/bin/python experiments/human_bf_v1/unlabelled_consistency.py --splits-dir splits/human_bf_kfold5_v1 \
        --runs-root <runs> --images-dir <data>/human_bf_images_only --out <dir>
Numbers go to W&B (project cellfoundry) unless --no-wandb. No images or masks are written or uploaded.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import load_cellpose, load_split  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--images-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from skimage import io
    files = sorted(a.images_dir.glob("*.tif*"), key=lambda x: x.name)
    folds = sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json"))
    if not files or not folds:
        raise SystemExit(f"found {len(files)} images in {a.images_dir} and {len(folds)} fold files in {a.splits_dir}")
    a.out.mkdir(parents=True, exist_ok=False)
    fat = {f.name: [] for f in files}
    for sf in folds:
        k = load_split(sf)["fold"]
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected one weights file, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)
        for f in files:
            m, _, _ = model.eval(io.imread(f), batch_size=1, normalize=True, flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)
            fat[f.name].append(round(100 * float((m > 0).mean()), 3))
        print(f"fold {k} done", flush=True)
        del model
    rows = [{"image": n, **{f"fold{k}": v for k, v in enumerate(vs)}, "mean": round(float(np.mean(vs)), 2),
             "sd": round(float(np.std(vs)), 2), "range": round(max(vs) - min(vs), 2)} for n, vs in fat.items()]
    with (a.out / "unlabelled_fat_share.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    means = np.array([r["mean"] for r in rows]); sds = np.array([r["sd"] for r in rows])
    s = {"n_images": len(rows), "setting": "cellprob 0, flow 0.6, niter 2000, 5 fold models seed 0",
         "mean_fat_pct": float(means.mean()), "min_fat_pct": float(means.min()), "max_fat_pct": float(means.max()),
         "mean_sd_across_models": float(sds.mean()), "max_sd_across_models": float(sds.max()),
         "n_images_sd_over_3pp": int((sds > 3).sum()), "worst_images": [r["image"] for r in sorted(rows, key=lambda r: -r["sd"])[:5]]}
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_unlabelled_consistency", group="human_bf_v1",
                         job_type="eval", config={"setting": s["setting"], "n_images": s["n_images"]}, tags=["human_bf", "unlabelled"])
        run.log({f"unlabelled/{k}": v for k, v in s.items() if isinstance(v, (int, float))})
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
