"""Compare the pig-pretrained 5-fold with the plain 5-fold on the 15 held-out images at the fixed setting
cellprob 0, flow 0.6, niter 2000 (seed 0 both). Rule, stated before the result: pig pretraining counts as better only if
the pooled mean |fat error| is at least 0.5 pp lower. Numbers go to W&B unless --no-wandb. No images written.

    ... kfold_pigpre_compare.py --splits-dir splits/human_bf_kfold5_v1 --base-runs <plain runs> --pig-runs <pig runs> \
        --group-dir <data>/Training_human_bf --out <dir>
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--splits-dir", "--base-runs", "--pig-runs", "--group-dir", "--out"):
        p.add_argument(x, type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from cellpose import metrics
    from skimage import io
    folds = sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json"))
    if not folds:
        raise SystemExit(f"no fold files in {a.splits_dir}")
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for sf in folds:
        rec = load_split(sf); k = rec["fold"]
        for arm, root in (("plain", a.base_runs), ("pigpre", a.pig_runs)):
            wp = glob.glob(str(root / f"fold{k}" / "*" / "models" / "*"))
            if len(wp) != 1:
                raise SystemExit(f"{arm} fold {k}: expected one weights file, found {len(wp)}")
            model = load_cellpose(wp[0], use_gpu=True)
            for n in rec["splits"]["test"]:
                gt = load_labels(find_gt(a.group_dir, n))
                m, _, _ = model.eval(io.imread(find_image(a.group_dir, n)), batch_size=1, normalize=True,
                                     flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)
                g, q = gt > 0, m > 0
                _, tp, fp, fn = metrics.average_precision(gt, m, threshold=[0.5])
                rows.append({"fold": k, "arm": arm, "image": n, "fat_true": round(100 * float(g.mean()), 3),
                             "fat_pred": round(100 * float(q.mean()), 3), "err": round(100 * float(q.mean() - g.mean()), 3),
                             "dice": round(float(2 * (g & q).sum() / (g.sum() + q.sum())), 4),
                             "f1_50": round(float(2 * tp[0] / (2 * tp[0] + fp[0] + fn[0])), 4)})
            del model
        print(f"fold {k} done", flush=True)
    with (a.out / "heldout_per_image.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    s = {"setting": "cellprob 0, flow 0.6, niter 2000, seed 0"}
    for arm in ("plain", "pigpre"):
        r = [x for x in rows if x["arm"] == arm]
        e = np.array([x["err"] for x in r])
        s[arm] = {"abs_err": float(np.abs(e).mean()), "signed_err": float(e.mean()), "median_abs_err": float(np.median(np.abs(e))),
                  "worst_abs_err": float(np.abs(e).max()), "dice": float(np.mean([x["dice"] for x in r])),
                  "f1_50": float(np.mean([x["f1_50"] for x in r]))}
    by = {(x["arm"], x["image"]): abs(x["err"]) for x in rows}
    imgs = sorted({x["image"] for x in rows})
    s["images_better_with_pig"] = int(sum(by["pigpre", n] < by["plain", n] for n in imgs))
    s["pig_pretraining_better"] = bool(s["plain"]["abs_err"] - s["pigpre"]["abs_err"] >= 0.5)
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    for n in imgs:
        print(n.split("Training ")[-1], round(by["plain", n], 2), "->", round(by["pigpre", n], 2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_pigpre_compare", group="human_bf_v1",
                         job_type="eval", tags=["human", "bf", "cpdino-vitb", "kfold", "pigpre"], config={"setting": s["setting"]})
        for arm in ("plain", "pigpre"):
            for k2, v in s[arm].items():
                run.summary[f"{arm}/{k2}"] = v
        run.summary["images_better_with_pig"] = s["images_better_with_pig"]
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
