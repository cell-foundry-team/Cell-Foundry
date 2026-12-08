"""Score PIG-trained models (no human training at all) on the 15 annotated human brightfield images, with the same three
downloaded models without any training as the reference. Seed 0 of each. Each model gets the preprocessing it was trained with.

Two settings, fixed before any result: "default" (cellprob 0, flow 0.4) is the main one; "flow06" (cellprob 0, flow 0.6,
niter 2000) was chosen earlier on human data for another model and is reported as secondary. No threshold is tuned here.
All 15 images are unseen by these models. Scores and masks are saved locally (masks = IMES-derived, never commit or upload);
only numbers go to W&B unless --no-wandb.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from finetune_cpdino import PREPROCESS  # noqa: E402
from split_io import find_gt, find_image, load_cellpose, load_labels, sha256_file  # noqa: E402

SETTINGS = {"default": dict(flow_threshold=0.4, cellprob_threshold=0.0),
            "flow06": dict(flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--pig-cpsam", type=Path, required=True)
    p.add_argument("--pig-vitl", type=Path, required=True, help="trained on IMES CLAHE input")
    p.add_argument("--pig-vitb", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="outside the repo")
    p.add_argument("--limit", type=int, default=None, help="quick test: first N images")
    p.add_argument("--only", default=None, help="quick test: one model name")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    from cellpose import metrics
    from skimage import io

    models = {"pig-cpsam": (str(a.pig_cpsam), "none"), "pig-vitl": (str(a.pig_vitl), "imes_clahe"), "pig-vitb": (str(a.pig_vitb), "none"),
              "zero-cpsam": ("cpsam", "none"), "zero-vitl": ("cpdino", "none"), "zero-vitb": ("cpdino-vitb", "none")}
    if a.only:
        models = {a.only: models[a.only]}
    names = sorted(f.name[: -len("_image.png")] for f in a.group_dir.glob("*_image.png"))[: a.limit]
    if not names or (a.limit is None and len(names) != 15):
        raise SystemExit(f"expected 15 images in {a.group_dir}, found {len(names)}")
    (a.out / "masks").mkdir(parents=True, exist_ok=False)
    rows, weights = [], {}
    for mname, (src, pre) in models.items():
        model = load_cellpose(src, use_gpu=True)
        weights[mname] = {"file": Path(model.pretrained_model).name, "sha256": sha256_file(Path(model.pretrained_model)), "preprocess": pre}
        (a.out / "masks" / mname).mkdir()
        for n in names:
            img = PREPROCESS[pre](io.imread(find_image(a.group_dir, n)))
            gt = load_labels(find_gt(a.group_dir, n))
            for sname, kw in SETTINGS.items():
                m = model.eval(img, batch_size=1, normalize=True, **kw)[0]
                np.savez_compressed(a.out / "masks" / mname / f"{n.split('Training ')[-1]}_{sname}.npz", masks=m)
                g, q = gt > 0, m > 0
                _, tp, fp, fn = metrics.average_precision(gt, m, threshold=[0.5])
                rows.append({"model": mname, "setting": sname, "image": n, "fat_true": round(100 * float(g.mean()), 3),
                             "fat_pred": round(100 * float(q.mean()), 3), "err": round(100 * float(q.mean() - g.mean()), 3),
                             "dice": round(float(2 * (g & q).sum() / (g.sum() + q.sum())), 4),
                             "f1_50": round(float(2 * tp[0] / (2 * tp[0] + fp[0] + fn[0])), 4)})
        print(f"{mname} done", flush=True)
        with (a.out / "per_image.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        del model
    summary = {}
    for mname in models:
        for sname in SETTINGS:
            r = [x for x in rows if x["model"] == mname and x["setting"] == sname]
            e = np.abs([x["err"] for x in r])
            summary[f"{mname}/{sname}"] = {"abs_err": float(e.mean()), "signed_err": float(np.mean([x["err"] for x in r])),
                                           "median_abs_err": float(np.median(e)), "worst_abs_err": float(e.max()),
                                           "dice": float(np.mean([x["dice"] for x in r])), "f1_50": float(np.mean([x["f1_50"] for x in r]))}
    (a.out / "summary.json").write_text(json.dumps({"n_images": len(names), "weights": weights, "results": summary}, indent=2), encoding="utf-8")
    for k, v in summary.items():
        print(f"{k:22s} |err| {v['abs_err']:6.2f}  signed {v['signed_err']:+6.2f}  dice {v['dice']:.3f}  f1 {v['f1_50']:.3f}")
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_pig_transfer_no_human_training", group="human_bf_v1",
                         job_type="eval", tags=["human", "bf", "transfer"], config={"weights": weights, "n_images": len(names)})
        for k, v in summary.items():
            for k2, x in v.items():
                run.summary[f"{k}/{k2}"] = x
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
