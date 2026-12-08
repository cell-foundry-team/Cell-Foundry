"""Two analyses on SAVED predictions of the 15 annotated human images. No model is run.

A  Agreement of the three PIG-trained models (no human training; seed 0 each), as in active_learning_2.0: cells are grouped
   across models at IoU >= 0.30, cells under 150 px are dropped, a group counts how many models found it (3 gold, 2 orange,
   1 red). Differences from al2_run.py: no cell probabilities were saved, so groups are built in a fixed model order
   (cpsam, ViT-L, ViT-B) and the outline is the first member's. Because the images are annotated, it also reports how many
   cells of each level match an annotated cell. Main setting "default"; "flow06" secondary.

B  Does model disagreement show WHICH images have a large error? Target: absolute fat-share error of the baseline
   (ViT-B 5-fold, seed 0, flow 0.6, niter 2000), every image held out. Four signals, none uses the annotation.
   Fixed BEFORE looking: a signal counts as useful only if Spearman rank correlation with the error is >= 0.6, stays >= 0.5
   without Positiv_11, AND the 3 images with the highest signal include at least 2 of the 3 images with the largest error.
   (Known beforehand: Positiv_11 has a large error and a larger-than-usual spread across seeds.) 15 images, 4 signals.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, json, sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, find_image, load_labels  # noqa: E402

RES = Path(__file__).resolve().parent / "results"
MODELS = ["pig-cpsam", "pig-vitl", "pig-vitb"]
MIN_AREA, AGREE_IOU = 150, 0.30
COL = {3: (255, 200, 0), 2: (255, 110, 0), 1: (255, 0, 0)}


def short(n):
    return n.split("Training ")[-1]


def best_iou(region, area, other, other_areas):
    ov = np.bincount(other[region], minlength=len(other_areas))
    ov[0] = 0
    k = int(ov.argmax())
    return (k, ov[k] / (area + other_areas[k] - ov[k])) if ov[k] else (0, 0.0)


def group_cells(masks):
    areas = {m: np.bincount(masks[m].ravel()) for m in MODELS}
    used, groups = set(), []
    for lb in MODELS:
        for j in range(1, len(areas[lb])):
            if areas[lb][j] < MIN_AREA or (lb, j) in used:
                continue
            used.add((lb, j))
            region = masks[lb] == j
            n = 1
            for ob in MODELS:
                if ob == lb:
                    continue
                k, iou = best_iou(region, areas[lb][j], masks[ob], areas[ob])
                if k and iou >= AGREE_IOU and (ob, k) not in used and areas[ob][k] >= MIN_AREA:
                    used.add((ob, k)); n += 1
            groups.append((n, region))
    return groups


def part_a(a, names):
    from PIL import Image, ImageDraw
    from skimage import io
    from skimage.segmentation import find_boundaries
    (a.out / "overlays").mkdir()
    rows = []
    for setting in ("default", "flow06"):
        for n in names:
            masks = {m: np.load(a.masks / m / f"{short(n)}_{setting}.npz")["masks"] for m in MODELS}
            gt = load_labels(find_gt(a.group_dir, n))
            gareas = np.bincount(gt.ravel())
            groups = group_cells(masks)
            cover = {k: np.zeros(gt.shape, bool) for k in (1, 2, 3)}
            row = {"setting": setting, "image": n, **{f"cells_{k}": 0 for k in (1, 2, 3)},
                   **{f"match50_{k}": 0 for k in (1, 2, 3)}, **{f"match30_{k}": 0 for k in (1, 2, 3)}}
            if setting == "default":
                img = io.imread(find_image(a.group_dir, n))[..., :3].copy()
            for k, region in groups:
                _, iou = best_iou(region, int(region.sum()), gt, gareas)
                row[f"cells_{k}"] += 1
                row[f"match50_{k}"] += int(iou >= 0.5)
                row[f"match30_{k}"] += int(iou >= 0.3)
                for lvl in range(1, k + 1):
                    cover[lvl] |= region
                if setting == "default":
                    img[find_boundaries(region, mode="inner")] = COL[k]
            row["fat_true"] = round(100 * float((gt > 0).mean()), 3)
            for k, label in ((1, "any"), (2, "two_plus"), (3, "all3")):
                row[f"fat_{label}"] = round(100 * float(cover[k].mean()), 3)
            rows.append(row)
            if setting == "default":
                p = Image.fromarray(img); d = ImageDraw.Draw(p); d.rectangle([0, 0, p.width, 30], fill=(0, 0, 0))
                d.text((8, 6), f"{short(n)} | pig-trained models, no human training | gold = all 3, orange = 2, red = 1", fill=(255, 255, 255), font_size=18)
                p.save(a.out / "overlays" / f"{short(n)}_agreement.png")
        print(f"agreement {setting} done", flush=True)
    summ = {}
    for setting in ("default", "flow06"):
        r = [x for x in rows if x["setting"] == setting]
        total = sum(x[f"cells_{k}"] for x in r for k in (1, 2, 3))
        s = {}
        for k in (1, 2, 3):
            c = sum(x[f"cells_{k}"] for x in r)
            s[f"found_by_{k}"] = {"cells": c, "share_pct": round(100 * c / total, 1),
                                  "match_annotation_iou50_pct": round(100 * sum(x[f"match50_{k}"] for x in r) / max(c, 1), 1),
                                  "match_annotation_iou30_pct": round(100 * sum(x[f"match30_{k}"] for x in r) / max(c, 1), 1)}
        for label in ("any", "two_plus", "all3"):
            e = np.array([x[f"fat_{label}"] - x["fat_true"] for x in r])
            s[f"fat_{label}"] = {"abs_err": round(float(np.abs(e).mean()), 2), "signed_err": round(float(e.mean()), 2)}
        summ[setting] = s
    return rows, summ


def read(path, key="image", where=None):
    return {r[key]: r for r in csv.DictReader(path.open()) if where is None or where(r)}


def part_b(names):
    base = read(RES / "kfold5_pigpre" / "fixed_setting_per_image.csv", where=lambda r: r["arm"] == "plain")
    cpsam = read(RES / "kfold5_cpsam" / "heldout_per_image.csv")
    default = read(RES / "kfold5_eval" / "heldout_per_image.csv", where=lambda r: r["setting"] == "default")
    seeds = {}
    for r in csv.DictReader((RES / "kfold5_seed_average" / "heldout_per_image_per_seed.csv").open()):
        seeds.setdefault(r["image"], []).append(float(r["fat_pct_pred"]))
    pig = {}
    for r in csv.DictReader((RES / "pig_transfer" / "per_image.csv").open()):
        if r["setting"] == "default" and r["model"] in MODELS:
            pig.setdefault(r["image"], []).append(float(r["fat_pred"]))
    err = np.array([abs(float(base[n]["err"])) for n in names])
    signals = {
        "gap_vitb_vs_cpsam": [abs(float(base[n]["fat_pred"]) - float(cpsam[n]["fat_pred"])) for n in names],
        "spread_across_3_seeds": [float(np.std(seeds[n])) for n in names],
        "gap_default_vs_flow06": [float(base[n]["fat_pred"]) - float(default[n]["fat_pct_pred"]) for n in names],
        "spread_of_3_pig_models": [float(np.std(pig[n])) for n in names],
    }
    keep = np.array([short(n) != "Positiv_11" for n in names])
    worst = set(np.argsort(-err)[:3])
    rng = np.random.default_rng(0)
    out = {}
    for name, v in signals.items():
        v = np.array(v)
        rho = float(spearmanr(v, err).statistic)
        rho_wo = float(spearmanr(v[keep], err[keep]).statistic)
        hits = len(worst & set(np.argsort(-v)[:3]))
        perm = np.array([spearmanr(rng.permutation(v), err).statistic for _ in range(5000)])
        out[name] = {"spearman": round(rho, 3), "spearman_without_positiv11": round(rho_wo, 3), "worst3_caught": hits,
                     "perm_p_one_sided": round(float((1 + (perm >= rho).sum()) / 5001), 4),
                     "useful": bool(rho >= 0.6 and rho_wo >= 0.5 and hits >= 2)}
    table = [{"image": n, "abs_err": round(float(err[i]), 3), **{k: round(float(v[i]), 3) for k, v in signals.items()}} for i, n in enumerate(names)]
    return table, out


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--masks", type=Path, required=True, help="masks/ folder written by transfer_to_human.py")
    p.add_argument("--out", type=Path, required=True, help="outside the repo (overlays contain IMES images)")
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    names = sorted(f.name[: -len("_image.png")] for f in a.group_dir.glob("*_image.png"))
    if len(names) != 15:
        raise SystemExit(f"expected 15 images, found {len(names)}")
    a.out.mkdir(parents=True, exist_ok=False)
    table, flags = part_b(names)
    write_csv(a.out / "flags_per_image.csv", table)
    (a.out / "flags_summary.json").write_text(json.dumps(flags, indent=2), encoding="utf-8")
    print(json.dumps(flags, indent=2), flush=True)
    rows, agree = part_a(a, names)
    write_csv(a.out / "agreement_per_image.csv", rows)
    (a.out / "agreement_summary.json").write_text(json.dumps(agree, indent=2), encoding="utf-8")
    print(json.dumps(agree, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_agreement_and_flags", group="human_bf_v1",
                         job_type="analysis", tags=["human", "bf", "agreement"])
        for s, d in agree.items():
            for k, v in d.items():
                for k2, x in v.items():
                    run.summary[f"agreement/{s}/{k}/{k2}"] = x
        for k, v in flags.items():
            for k2, x in v.items():
                run.summary[f"flags/{k}/{k2}"] = x
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
