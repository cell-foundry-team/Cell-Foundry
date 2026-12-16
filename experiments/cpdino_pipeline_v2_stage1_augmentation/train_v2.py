"""Train cpdino-vitb with the pipeline-v2 loop, on the shared split, from a TOML config.

Stage 0 config (configs/stage0_v1_repro.toml) reproduces v1 "FT raw" with our own loop.
Stage 1 configs (configs/stage1_*.toml) add one extra augmentation each (v2_augment.py).

Output (same layout as v1, so v1's predict_split.py can use the model unchanged):
    <out-root>/train/<timestamp>_<label>/
        models/<label>      weights (FP32 state dict)
        train_config.json   resolved config, seed, split, versions, SHA-256 of base and final weights
        losses.csv          train loss per epoch, val loss where computed
        train.log           console log

Usage (PowerShell, one line per argument):
    uv run --project "<repo>\\cellpose-env" python train_v2.py `
        --config configs\\stage0_v1_repro.toml --seed 0 --label cpdino-vitb-v2-stage0-s0 `
        --repo "<repo>" --group-dir "<data>\\Training_porcine_bf" --out-root "<results>\\cpdino_v2"
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import random
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from v2_config import load_config          # noqa: E402
import v2_loop                              # noqa: E402

SPLIT_REL = Path("splits") / "porcine_bf_v1.json"
V1_SCRIPTS_REL = Path("experiments") / "cpdino_vitb_finetune_v1" / "scripts"


def load_subset(names, group_dir: Path, sio):
    """Raw images (H x W x 3, as read by Cellpose) and GT labels (2D int32)."""
    from cellpose import io as cpio

    imgs, lbls = [], []
    for n in names:
        img = cpio.imread(str(sio.find_image(group_dir, n)))
        lab = sio.load_labels(sio.find_gt(group_dir, n))
        if img.shape[:2] != lab.shape:
            raise SystemExit(f"{n}: image {img.shape[:2]} and mask {lab.shape} differ in size")
        imgs.append(img)
        lbls.append(lab)
    return imgs, lbls


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True, help="0, 1, 2: same seeds as v1")
    p.add_argument("--label", required=True, help="model name, e.g. cpdino-vitb-v2-stage0-s0")
    p.add_argument("--repo", type=Path, required=True, help="Cell-Foundry repo (split file + v1 helpers)")
    p.add_argument("--group-dir", type=Path, required=True, help="folder with *_image / *_instances files")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--allow-cpu", action="store_true", help="only for short tests")
    p.add_argument("--max-images", type=int, default=None, help="only for short tests: first N train/val images")
    p.add_argument("--n-epochs", type=int, default=None, help="only for short tests: override n_epochs")
    p.add_argument("--note", default="")
    a = p.parse_args(argv)

    sys.path.insert(0, str(a.repo / V1_SCRIPTS_REL))
    import split_io as sio                  # v1 helpers: split check, file finding, safe model loading

    cfg = load_config(a.config)
    test_run = a.max_images is not None or a.n_epochs is not None
    if a.n_epochs is not None:
        cfg["train"]["n_epochs"] = a.n_epochs
    label = sio.check_label(a.label)
    split = sio.load_split(a.repo / SPLIT_REL)
    if split["group_dir_name"] != a.group_dir.name:
        raise SystemExit(f"Split was made for '{split['group_dir_name']}', not '{a.group_dir.name}'.")
    train_names, val_names = split["splits"]["train"], split["splits"]["val"]
    if a.max_images is not None:
        train_names, val_names = train_names[:a.max_images], val_names[:a.max_images]

    import torch

    if not torch.cuda.is_available() and not a.allow_cpu:
        raise SystemExit("No CUDA GPU found: training on CPU would take far too long.")
    use_gpu = torch.cuda.is_available()
    # same order as v1: seeds -> data -> model (model construction draws from the torch generator)
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    run_dir = a.out_root / "train" / f"{dt.datetime.now():%Y%m%d-%H%M%S}_{label}"
    run_dir.mkdir(parents=True)             # fails if it exists: never overwrite
    log_file = (run_dir / "train.log").open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"split {split['name']} ({split['fingerprint']}) | train {len(train_names)} | val {len(val_names)} "
        f"| config {a.config.name} | seed {a.seed}" + ("  [SHORT TEST RUN]" if test_run else ""))
    tr_imgs, tr_lbls = load_subset(train_names, a.group_dir, sio)
    va_imgs, va_lbls = load_subset(val_names, a.group_dir, sio)

    model = sio.load_cellpose(cfg["model"]["base_model"], use_gpu=use_gpu)
    device = model.device
    base_weights = Path(model.pretrained_model)
    data = v2_loop.prepare_data(tr_imgs, tr_lbls, va_imgs, va_lbls, cfg, device)

    shutil.copy2(a.config, run_dir / "config.toml")
    record = {"label": label, "seed": a.seed, "numpy_seed_offset": v2_loop.SEED_STRIDE * a.seed,
              "config": cfg, "config_file": str(a.config), "note": a.note, "short_test_run": test_run,
              "split": {"name": split["name"], "fingerprint": split["fingerprint"]},
              "train_images": train_names, "val_images": val_names,
              "base_weights": str(base_weights), "base_weights_sha256": sio.sha256_file(base_weights),
              "backbone": model.backbone, "versions": sio.versions(),
              "started": dt.datetime.now().isoformat(timespec="seconds")}
    (run_dir / "train_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    if use_gpu:
        torch.cuda.reset_peak_memory_stats()
    result = v2_loop.train(model.net, data, cfg, a.seed, device, log=log)

    (run_dir / "models").mkdir()
    weights = run_dir / "models" / label
    model.net.save_model(str(weights))
    with (run_dir / "losses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "lr", "train_loss", "val_loss"])
        for e, (lr, tl, vl) in enumerate(zip(result["lr"], result["train_losses"], result["val_losses"])):
            w.writerow([e, f"{lr:.3e}", f"{tl:.5f}", "" if vl != vl else f"{vl:.5f}"])

    sio.load_cellpose(str(weights), use_gpu=use_gpu)      # re-load check: every key must load
    peak = torch.cuda.max_memory_allocated() / 1e9 if use_gpu else None
    record.update(weights_file=str(weights), weights_sha256=sio.sha256_file(weights),
                  train_seconds=round(result["seconds"], 1),
                  seconds_per_epoch=round(result["seconds"] / cfg["train"]["n_epochs"], 2),
                  peak_gpu_gb=None if peak is None else round(peak, 2),
                  final_train_loss=float(result["train_losses"][-1]),
                  extra_aug=result["extra_aug"],
                  finished=dt.datetime.now().isoformat(timespec="seconds"))
    (run_dir / "train_config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    log(f"\ntrained {cfg['train']['n_epochs']} epochs in {result['seconds'] / 60:.1f} min"
        + (f", peak GPU memory {peak:.2f} GB" if peak is not None else ""))
    log(f"weights: {weights}  (re-loaded and checked)")
    log(f"run folder: {run_dir}")
    log_file.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
