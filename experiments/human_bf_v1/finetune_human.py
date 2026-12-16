"""Fine-tune cpdino-vitb on the TRAIN images of the human brightfield split, then score the CHECK (val) images.

Same training settings as v1 (experiments/cpdino_vitb_finetune_v1/scripts/finetune_cpdino.py):
raw input (no CLAHE), Cellpose train_seg, AdamW, lr 1e-5, weight decay 0.1, 100 epochs, batch 1,
384 px crops, one crop per image per epoch, seed handling identical (--seed 0, 1, 2).
Only the device differs: this script runs on an Apple GPU (MPS), because v1 stops without CUDA.
v1 itself is not changed and its helpers are imported.

After training the saved weights are re-loaded (every key checked) and used to predict the check
images. Scores use the same definitions as the zero-shot run on these images:
fat share = share of the image covered by cells, error = predicted - annotated, in percentage
points; foreground Dice; F1 at IoU 0.5 (cellpose.metrics.average_precision).
The TEST images are never read (except with --score-test, which only k-fold files allow).

Outputs (in --out-root/<timestamp>_<label>/):
    models/<label>          fine-tuned weights
    train_config.json       settings, split fingerprint, image lists, versions, timing, weights SHA-256
    losses.csv              train loss per epoch, val loss where Cellpose computes it
    per_image.csv           scores of the check images
    summary.json            mean scores + the W&B URL
Numbers go to W&B (project cellfoundry) unless --no-wandb. Only numbers and file names are logged,
never images, masks or overlays.

    uv run --project cellpose-env python experiments/human_bf_v1/finetune_human.py \
        --split-file <human_bf_v1.json> --group-dir <data>/Training_human_bf --out-root <outside repo> --seed 0
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

V1_SCRIPTS = Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"
sys.path.insert(0, str(V1_SCRIPTS))
from finetune_cpdino import PREPROCESS, SEED_STRIDE, load_subset, numpy_seed_offset  # noqa: E402
from split_io import check_label, find_gt, find_image, load_cellpose, load_labels, load_split, sha256_file, versions  # noqa: E402

BASE_MODEL = "cpdino-vitb"
FLOW_THRESHOLD, CELLPROB_THRESHOLD = 0.4, 0.0      # prediction settings of v1 (predict_split.py)
PREPROCESS_NAME = "none"                          # score_image applies the same preprocessing as training


def color_jitter_copies(imgs, lbls, k: int, rng):
    """k extra copies of every train image with random colour / tone changes (labels reused unchanged).
    Per copy: per-channel gamma 0.7-1.4; 30 % grey (channel mean); 20 % channel shuffle. Cellpose normalises each
    image afterwards, so plain gain and offset would be cancelled; gamma, grey and channel changes are not.
    """
    out_i, out_l = list(imgs), list(lbls)
    for img, lab in zip(imgs, lbls):
        x = img.astype(np.float32) / 255.0
        for _ in range(k):
            y = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4, size=(1, 1, x.shape[-1])).astype(np.float32)
            if rng.random() < 0.3:
                y = np.repeat(y.mean(axis=-1, keepdims=True), x.shape[-1], axis=-1)
            elif rng.random() < 0.2:
                y = y[..., rng.permutation(x.shape[-1])]
            out_i.append((y * 255).astype(np.uint8)); out_l.append(lab)
    return out_i, out_l


def score_image(model, group_dir: Path, name: str) -> dict:
    from cellpose import metrics
    from skimage import io

    img = PREPROCESS[PREPROCESS_NAME](io.imread(find_image(group_dir, name)))
    gt = load_labels(find_gt(group_dir, name))
    pred, _, _ = model.eval(img, batch_size=1, flow_threshold=FLOW_THRESHOLD,
                            cellprob_threshold=CELLPROB_THRESHOLD, normalize=True)
    a, b = gt > 0, pred > 0
    _, tp, fp, fn = metrics.average_precision(gt, pred, threshold=[0.5])
    return dict(image=name, fat_pct_true=round(100 * a.mean(), 3), fat_pct_pred=round(100 * b.mean(), 3),
                fat_pct_error=round(100 * (b.mean() - a.mean()), 3),
                fat_pct_abs_error=round(100 * abs(b.mean() - a.mean()), 3),
                fg_dice=round(float(2 * (a & b).sum() / (a.sum() + b.sum())), 4),
                n_true=int(gt.max()), n_pred=int(pred.max()),
                TP50=int(tp[0]), FP50=int(fp[0]), FN50=int(fn[0]),
                F1_50=round(float(2 * tp[0] / (2 * tp[0] + fp[0] + fn[0])), 4))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-file", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True, help="outside the repo (IMES data stays out of git)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--label", default=None, help="default: cpdino-vitb-ft-raw-human-v1-s<seed>")
    p.add_argument("--n-epochs", type=int, default=100)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--color-aug-copies", type=int, default=0,
                   help="add this many randomly colour/tone-jittered copies of every train image (0 = off, as before). "
                        "Lower --n-epochs to keep the number of training crops equal (9 images x 100 epochs = 5 copies x 20).")
    p.add_argument("--base-weights", type=Path, default=None,
                   help="start from these weights (a Cellpose model file, e.g. a pig-trained cpdino-vitb) instead of the "
                        "downloaded cpdino-vitb; default: unchanged behaviour")
    p.add_argument("--base-model", choices=["cpdino-vitb", "cpsam"], default=BASE_MODEL,
                   help="downloaded model to start from (ignored with --base-weights); cpsam trains on 256 x 256 tiles")
    p.add_argument("--preprocess", choices=["none", "imes_clahe"], default="none", help="applied at training AND scoring")
    p.add_argument("--train-on-check", action="store_true",
                   help="k-fold only: add the check images to training (12 instead of 9). Check scores are then NOT unseen.")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--score-test", action="store_true",
                   help="also score the held-out images (only for k-fold files, name contains 'kfold'); "
                        "never for human_bf_v1, whose test images stay closed")
    a = p.parse_args(argv)
    global PREPROCESS_NAME
    PREPROCESS_NAME = a.preprocess

    import torch
    from cellpose import io as cpio, train

    if not torch.backends.mps.is_available():
        raise SystemExit("No Apple GPU (MPS) found: training on CPU would take far too long.")
    label = check_label(a.label or f"{a.base_model}-ft-raw-human-v1-s{a.seed}")
    split = load_split(a.split_file)
    if split["group_dir_name"] != a.group_dir.name:
        raise SystemExit(f"Split was made for '{split['group_dir_name']}', not '{a.group_dir.name}'.")
    train_names, val_names = split["splits"]["train"], split["splits"]["val"]
    if a.score_test and "kfold" not in split["name"]:
        raise SystemExit(f"--score-test is only allowed for k-fold splits, not '{split['name']}'.")
    if a.train_on_check:
        if "kfold" not in split["name"]:
            raise SystemExit("--train-on-check is only allowed for k-fold splits.")
        train_names = train_names + val_names
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    run_dir = a.out_root / f"{dt.datetime.now():%Y%m%d-%H%M%S}_{label}"
    run_dir.mkdir(parents=True)   # fails if it exists: never overwrite
    cpio.logger_setup()
    fh = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
    logging.getLogger().addHandler(fh)

    print(f"split {split['name']} ({split['fingerprint']}) | train {len(train_names)} | check {len(val_names)} "
          f"| base {a.base_weights.name if a.base_weights else a.base_model} | preprocess {a.preprocess} | epochs {a.n_epochs} | seed {a.seed}", flush=True)
    tr_imgs, tr_lbls, tr_cells = load_subset(train_names, a.group_dir, a.preprocess)
    va_imgs, va_lbls, va_cells = load_subset(val_names, a.group_dir, a.preprocess)
    if a.color_aug_copies:
        tr_imgs, tr_lbls = color_jitter_copies(tr_imgs, tr_lbls, a.color_aug_copies, np.random.default_rng(1000 + a.seed))

    model = load_cellpose(str(a.base_weights) if a.base_weights else a.base_model, use_gpu=True)
    if model.device.type != "mps":
        raise SystemExit(f"Model is on {model.device}, expected the Apple GPU (mps).")
    base_weights = Path(model.pretrained_model)
    bsize = 256 if model.backbone == "sam_vitl" else 384       # Cellpose requires 256 for cpsam
    config = {"args": {k: str(v) for k, v in vars(a).items()}, "label": label,
              "split": {"name": split["name"], "fingerprint": split["fingerprint"], "seed": split["seed"]},
              "train_images": train_names, "val_images": val_names,
              "train_cells": dict(zip(train_names, tr_cells)), "val_cells": dict(zip(val_names, va_cells)),
              "base_weights_sha256": sha256_file(base_weights), "base_start": str(a.base_weights) if a.base_weights else a.base_model, "backbone": model.backbone, "bsize_used": bsize, "check_images_in_training": a.train_on_check,
              "device": "mps (Apple M4 Pro)", "versions": versions(), "test_used": False,
              "train_inputs": len(tr_imgs), "same_as_v1": "raw input, train_seg, AdamW lr 1e-5 wd 0.1, 100 epochs, batch 1, bsize 384, seed shift 100000*seed",
              "started": dt.datetime.now().isoformat(timespec="seconds")}
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    t0 = time.time()
    with numpy_seed_offset(SEED_STRIDE * a.seed):
        weights_path, train_losses, val_losses = train.train_seg(
            model.net, train_data=tr_imgs, train_labels=tr_lbls, test_data=va_imgs, test_labels=va_lbls,
            channel_axis=-1, learning_rate=a.learning_rate, weight_decay=a.weight_decay, n_epochs=a.n_epochs,
            batch_size=1, bsize=bsize, min_train_masks=0, save_path=run_dir, save_every=100, model_name=label)
    seconds = time.time() - t0
    with (run_dir / "losses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        for e, (tl, vl) in enumerate(zip(train_losses, val_losses)):
            w.writerow([e, f"{tl:.5f}", f"{vl:.5f}" if (e == 5 or e % 10 == 0) else ""])

    weights_path = Path(weights_path)
    tuned = load_cellpose(str(weights_path), use_gpu=True)      # re-load check: every key must match
    rows = [score_image(tuned, a.group_dir, n) for n in val_names]
    with (run_dir / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {"fat_pct_abs_error_mean": float(np.mean([r["fat_pct_abs_error"] for r in rows])),
               "fat_pct_error_mean": float(np.mean([r["fat_pct_error"] for r in rows])),
               "fg_dice_mean": float(np.mean([r["fg_dice"] for r in rows])),
               "F1@0.5_mean": float(np.mean([r["F1_50"] for r in rows])),
               "n_pred_mean": float(np.mean([r["n_pred"] for r in rows])),
               "train_minutes": round(seconds / 60, 1), "final_train_loss": float(train_losses[-1])}
    if a.score_test:       # held-out images of this fold, scored once with the v1 prediction settings
        test_names = split["splits"]["test"]
        trows = [score_image(tuned, a.group_dir, n) for n in test_names]
        with (run_dir / "per_image_test.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(trows[0])); w.writeheader(); w.writerows(trows)
        summary.update({"heldout_" + k: float(np.mean([r[c] for r in trows])) for k, c in
                        (("fat_pct_abs_error_mean", "fat_pct_abs_error"), ("fat_pct_error_mean", "fat_pct_error"),
                         ("fg_dice_mean", "fg_dice"), ("F1@0.5_mean", "F1_50"))})
        config["test_used"] = f"held-out images of {split['name']} (k-fold)"
    config.update(weights_file=str(weights_path), weights_sha256=sha256_file(weights_path),
                  train_seconds=round(seconds, 1), seconds_per_epoch=round(seconds / a.n_epochs, 2),
                  peak_rss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30, 2),
                  finished=dt.datetime.now().isoformat(timespec="seconds"))

    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_{label}", group="human_bf_v1", job_type="finetune",
                         tags=["pig" if "porcine" in split["name"] else "human", "bf", a.base_model, "raw" if a.preprocess == "none" else a.preprocess, f"seed{a.seed}"]
                         + (["coloraug"] if a.color_aug_copies else []) + (["pigpre"] if a.base_weights else []) + (["train12"] if a.train_on_check else []),
                         config={k: v for k, v in config.items() if k != "versions"} | {"versions": config["versions"]})
        for e, (tl, vl) in enumerate(zip(train_losses, val_losses)):
            wandb.log({"train/loss": float(tl), **({"val/loss": float(vl)} if (e == 5 or e % 10 == 0) else {})}, step=e)
        for r in rows:
            wandb.log({f"check/{r['image'].split('Training ')[-1]}/fat_pct_error": r["fat_pct_error"]})
        for k, v in summary.items():
            if k.startswith("heldout_"):
                run.summary[k.replace("heldout_", "heldout/")] = v
        for k, v in summary.items():
            if not k.startswith("heldout_"):
                run.summary[f"check/{k}" if k != "train_minutes" else k] = v
        wandb.log({"per_image_table": wandb.Table(columns=list(rows[0]), data=[list(r.values()) for r in rows])})
        summary["wandb_url"] = run.url
        run.finish()
    (run_dir / "train_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{label}: {a.n_epochs} epochs in {seconds / 60:.1f} min | check images: "
          f"|fat error| {summary['fat_pct_abs_error_mean']:.2f} pp, Dice {summary['fg_dice_mean']:.3f}, "
          f"F1@0.5 {summary['F1@0.5_mean']:.3f}", flush=True)
    print("weights:", weights_path, "| W&B:", summary.get("wandb_url", "off"), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
