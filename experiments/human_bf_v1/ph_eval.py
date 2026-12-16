"""Score human phase-contrast images at two fixed settings: "default" (flow 0.4) main, "flow06" (flow 0.6, niter 2000)
secondary. Nothing is tuned here. --mode fold scores one fold's held-out images with its fine-tuned model; --mode zero scores
all images with the three downloaded models; --mode summary pools everything and adds a trivial reference (predict the mean
annotated fat share of that fold's training images). Numbers go to W&B in summary mode unless --no-wandb."""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_cellpose, load_labels, load_split  # noqa: E402

SETTINGS = {"default": dict(flow_threshold=0.4, cellprob_threshold=0.0),
            "flow06": dict(flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)}


def score(model, tag, names, group_dir, fold):
    from cellpose import metrics
    from skimage import io
    rows = []
    for n in names:
        img = io.imread(find_image(group_dir, n)); gt = load_labels(find_gt(group_dir, n))
        for s, kw in SETTINGS.items():
            m = model.eval(img, batch_size=1, normalize=True, **kw)[0]
            g, q = gt > 0, m > 0
            _, tp, fp, fn = metrics.average_precision(gt, m, threshold=[0.5])
            rows.append({"model": tag, "setting": s, "fold": fold, "image": n, "fat_true": round(100 * float(g.mean()), 3),
                         "fat_pred": round(100 * float(q.mean()), 3), "err": round(100 * float(q.mean() - g.mean()), 3),
                         "dice": round(float(2 * (g & q).sum() / max(g.sum() + q.sum(), 1)), 4),
                         "f1_50": round(float(2 * tp[0] / max(2 * tp[0] + fp[0] + fn[0], 1)), 4)})
    return rows


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["fold", "zero", "summary"], required=True)
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fold", type=int)
    p.add_argument("--runs-root", type=Path)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    splits = {load_split(f)["fold"]: load_split(f) for f in sorted(a.splits_dir.glob("*.json"))}
    if len(splits) != 4:
        raise SystemExit(f"expected 4 fold files in {a.splits_dir}")
    if a.mode == "fold":
        wp = glob.glob(str(a.runs_root / f"fold{a.fold}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {a.fold}: expected one weights file, found {len(wp)}")
        write(a.out / f"fold{a.fold}_rows.csv", score(load_cellpose(wp[0], use_gpu=True), "vitb-ft-ph", splits[a.fold]["splits"]["test"], a.group_dir, a.fold))
        return 0
    names = sorted(splits[0]["fat_share_pct"])
    if a.mode == "zero":
        rows = []
        for tag, src in (("zero-cpsam", "cpsam"), ("zero-vitl", "cpdino"), ("zero-vitb", "cpdino-vitb")):
            rows += score(load_cellpose(src, use_gpu=True), tag, names, a.group_dir, -1)
            print(tag, "done", flush=True)
        write(a.out / "zero_rows.csv", rows)
        return 0
    rows = []
    for f in [a.out / "zero_rows.csv"] + [a.out / f"fold{k}_rows.csv" for k in range(4)]:
        if not f.exists():
            raise SystemExit(f"missing {f}")
        rows += list(csv.DictReader(f.open()))
    summary = {}
    for model, setting in sorted({(r["model"], r["setting"]) for r in rows}):
        r = [x for x in rows if x["model"] == model and x["setting"] == setting]
        e = np.array([float(x["err"]) for x in r])
        summary[f"{model}/{setting}"] = {"n": len(r), "abs_err": float(np.abs(e).mean()), "signed_err": float(e.mean()),
                                         "worst_abs_err": float(np.abs(e).max()), "dice": float(np.mean([float(x["dice"]) for x in r])),
                                         "f1_50": float(np.mean([float(x["f1_50"]) for x in r]))}
    shares = splits[0]["fat_share_pct"]
    triv = [abs(np.mean([shares[t] for t in s["splits"]["train"] + s["splits"]["val"]]) - shares[n]) for s in splits.values() for n in s["splits"]["test"]]
    summary["trivial_mean_of_training"] = {"n": len(triv), "abs_err": float(np.mean(triv))}
    write(a.out / "all_rows.csv", rows)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:24s} " + "  ".join(f"{x} {y:.3f}" if isinstance(y, float) else f"{x} {y}" for x, y in v.items()))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_ph_baseline", group="human_ph_v1", job_type="eval", tags=["human", "ph"])
        for k, v in summary.items():
            for k2, x in v.items():
                run.summary[f"{k}/{k2}"] = x
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
