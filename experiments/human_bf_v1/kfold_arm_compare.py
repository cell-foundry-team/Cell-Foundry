"""Compare one new 5-fold variant with the plain 5-fold on the 15 held-out images (cellprob 0, flow 0.6, niter 2000, seed 0).
Rule, stated before any result: better only if the pooled mean |fat error| is at least 0.5 pp below the baseline AND lower
in at least 4 of 5 folds. Baseline rows are read from results/kfold5_pigpre/fixed_setting_per_image.csv (arm "plain").
Numbers go to W&B unless --no-wandb. No images written.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from finetune_cpdino import PREPROCESS  # noqa: E402
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "results" / "kfold5_pigpre" / "fixed_setting_per_image.csv"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--splits-dir", "--runs-root", "--group-dir", "--out"):
        p.add_argument(x, type=Path, required=True)
    p.add_argument("--arm", required=True, help="short name, e.g. train12 or clahe")
    p.add_argument("--preprocess", choices=["none", "imes_clahe"], default="none")
    p.add_argument("--only-fold", type=int, default=None,
                   help="score this fold only and write <out>/fold<k>_rows.csv (so its weights can be removed afterwards)")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from cellpose import metrics
    from skimage import io
    folds = sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json"))
    base = {r["image"]: r for r in csv.DictReader(BASELINE.open()) if r["arm"] == "plain"}
    if len(folds) != 5 or len(base) != 15:
        raise SystemExit(f"expected 5 fold files and 15 baseline rows, found {len(folds)} and {len(base)}")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "summary.json").exists():
        raise SystemExit(f"{a.out} already has a summary; not overwriting")
    rows = []
    for sf in folds:
        rec = load_split(sf); k = rec["fold"]
        if a.only_fold is not None and k != a.only_fold:
            continue
        saved = a.out / f"fold{k}_rows.csv"
        if a.only_fold is None and saved.exists():
            for r in csv.DictReader(saved.open()):
                rows.append({**r, "fold": int(r["fold"]), **{c: float(r[c]) for c in ("fat_true", "fat_pred", "err", "baseline_err", "dice", "f1_50")}})
            continue
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected one weights file, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)
        for n in rec["splits"]["test"]:
            gt = load_labels(find_gt(a.group_dir, n))
            img = PREPROCESS[a.preprocess](io.imread(find_image(a.group_dir, n)))
            m, _, _ = model.eval(img, batch_size=1, normalize=True, flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)
            g, q = gt > 0, m > 0
            _, tp, fp, fn = metrics.average_precision(gt, m, threshold=[0.5])
            rows.append({"fold": k, "image": n, "fat_true": round(100 * float(g.mean()), 3), "fat_pred": round(100 * float(q.mean()), 3),
                         "err": round(100 * float(q.mean() - g.mean()), 3), "baseline_err": float(base[n]["err"]),
                         "dice": round(float(2 * (g & q).sum() / (g.sum() + q.sum())), 4),
                         "f1_50": round(float(2 * tp[0] / (2 * tp[0] + fp[0] + fn[0])), 4)})
        print(f"fold {k} done", flush=True)
        del model
        if a.only_fold is not None:
            with saved.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
            return 0
    with (a.out / "heldout_per_image.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    e = np.abs([r["err"] for r in rows]); b = np.abs([r["baseline_err"] for r in rows])
    fold_better = sum(np.mean([abs(r["err"]) for r in rows if r["fold"] == k]) < np.mean([abs(r["baseline_err"]) for r in rows if r["fold"] == k])
                      for k in range(5))
    s = {"arm": a.arm, "setting": "cellprob 0, flow 0.6, niter 2000, seed 0", "abs_err": float(e.mean()), "baseline_abs_err": float(b.mean()),
         "median_abs_err": float(np.median(e)), "worst_abs_err": float(e.max()), "signed_err": float(np.mean([r["err"] for r in rows])),
         "dice": float(np.mean([r["dice"] for r in rows])), "f1_50": float(np.mean([r["f1_50"] for r in rows])),
         "images_better": int((e < b).sum()), "folds_better": int(fold_better),
         "better": bool(b.mean() - e.mean() >= 0.5 and fold_better >= 4)}
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_{a.arm}_compare", group="human_bf_v1",
                         job_type="eval", tags=["human", "bf", "kfold", a.arm], config={"setting": s["setting"]})
        for k2, v in s.items():
            if isinstance(v, (int, float)):
                run.summary[f"{a.arm}/{k2}"] = v
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
