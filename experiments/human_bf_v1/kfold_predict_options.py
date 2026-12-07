"""Prediction-option batch on the human 5-fold models (no retraining).

For each fold: score the 3 CHECK (val) images with every option below, pick one option on the check images only, then
score the 3 HELD-OUT images once with the default and once with the picked option. Option list and picking rule are
fixed in this file before any result.

Options (one change at a time from the default cellprob 0 / flow 0.4 / min_size 15, plus the same change on top of flow 0.6):
  cellprob -1, -2, -3 at flow 0.4 | min_size 500 | niter 2000 | diameter 50 | bsize 512
Picking rule: among options whose check-image F1@0.5 is at most 0.02 below the default's, take the lowest mean |fat error|
(ties: closest to default). Cellpose's `resample` is already True by default, so it is not an option here.

Also reported: the "hybrid" reading (fat share of the picked option, cell-level F1 of the default+min_size 500 option).
Numbers go to W&B (project cellfoundry) unless --no-wandb. No images are written or uploaded.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402

B = dict(flow_threshold=0.4, cellprob_threshold=0.0)
OPTIONS = {"default": {}, "cp-1": dict(cellprob_threshold=-1.0), "cp-2": dict(cellprob_threshold=-2.0), "cp-3": dict(cellprob_threshold=-3.0)}
for tag, base in (("", {}), ("+flow0.6", dict(flow_threshold=0.6))):
    for nm, kw in (("min_size500", dict(min_size=500)), ("niter2000", dict(niter=2000)),
                   ("diam50", dict(diameter=50)), ("bsize512", dict(bsize=512))):
        OPTIONS[nm + tag] = {**base, **kw}
OPTIONS["flow0.6"] = dict(flow_threshold=0.6)


def score(model, group_dir, name, kw) -> dict:
    from cellpose import metrics
    from skimage import io
    img = io.imread(find_image(group_dir, name)); gt = load_labels(find_gt(group_dir, name))
    pred, _, _ = model.eval(img, batch_size=1, normalize=True, **{**B, **kw})
    a, b = gt > 0, pred > 0
    _, tp, fp, fn = metrics.average_precision(gt, pred, threshold=[0.5])
    return dict(image=name, fat_pct_error=round(100 * (b.mean() - a.mean()), 3), fat_pct_abs_error=round(100 * abs(b.mean() - a.mean()), 3),
                fg_dice=round(float(2 * (a & b).sum() / (a.sum() + b.sum())), 4), n_true=int(gt.max()), n_pred=int(pred.max()),
                F1_50=round(float(2 * tp[0] / (2 * tp[0] + fp[0] + fn[0])), 4))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True); p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    val_rows, held_rows, picks = [], [], []
    for f in sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json")):
        rec = load_split(f); k = rec["fold"]
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected one weights file, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)
        agg = {}
        for opt, kw in OPTIONS.items():
            rs = [score(model, a.group_dir, n, kw) for n in rec["splits"]["val"]]
            agg[opt] = {m: float(np.mean([r[m] for r in rs])) for m in ("fat_pct_abs_error", "F1_50", "fg_dice", "n_pred")}
            val_rows.append({"fold": k, "option": opt, **{m: round(v, 4) for m, v in agg[opt].items()}})
            print(f"fold {k} val {opt}: err {agg[opt]['fat_pct_abs_error']:.2f} F1 {agg[opt]['F1_50']:.3f}", flush=True)
        ok = [o for o in OPTIONS if agg[o]["F1_50"] >= agg["default"]["F1_50"] - 0.02]
        pick = min(ok, key=lambda o: (round(agg[o]["fat_pct_abs_error"], 6), o != "default"))
        picks.append({"fold": k, "picked": pick, "val_err_default": round(agg["default"]["fat_pct_abs_error"], 3), "val_err_picked": round(agg[pick]["fat_pct_abs_error"], 3)})
        for tag, opt in (("default", "default"), ("picked", pick), ("strict_ref", "min_size500")):
            for n in rec["splits"]["test"]:
                held_rows.append({"fold": k, "which": tag, "option": opt, **score(model, a.group_dir, n, OPTIONS[opt])})
        print(f"fold {k}: picked {pick}", flush=True)
        del model
    for nm, rows in (("check_scores.csv", val_rows), ("picked.csv", picks), ("heldout_per_image.csv", held_rows)):
        with (a.out / nm).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def pooled(tag, key): return float(np.mean([r[key] for r in held_rows if r["which"] == tag]))
    s = {t: {"abs_err": pooled(t, "fat_pct_abs_error"), "signed_err": pooled(t, "fat_pct_error"), "dice": pooled(t, "fg_dice"),
             "F1@0.5": pooled(t, "F1_50"), "n_pred": pooled(t, "n_pred")} for t in ("default", "picked", "strict_ref")}
    ks = sorted({r["fold"] for r in held_rows})
    fm = lambda t, k: float(np.mean([r["fat_pct_abs_error"] for r in held_rows if r["which"] == t and r["fold"] == k]))
    s["folds_better_than_default"] = sum(fm("picked", k) < fm("default", k) for k in ks)
    s["hybrid"] = {"abs_err_from_picked": s["picked"]["abs_err"], "F1@0.5_from_strict_ref": s["strict_ref"]["F1@0.5"]}
    s["picked_per_fold"] = [(r["fold"], r["picked"]) for r in picks]; s["post_hoc_options"] = False
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_predict_options", group="human_bf_v1",
                         job_type="kfold-predict-options", tags=["human", "bf", "cpdino-vitb", "kfold"], config={"options": OPTIONS})
        for t in ("default", "picked", "strict_ref"):
            for m, v in s[t].items():
                run.summary[f"heldout_pooled/{t}/{m}"] = v
        wandb.log({"check_scores": wandb.Table(columns=list(val_rows[0]), data=[list(r.values()) for r in val_rows]),
                   "picked": wandb.Table(columns=list(picks[0]), data=[list(r.values()) for r in picks])})
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
