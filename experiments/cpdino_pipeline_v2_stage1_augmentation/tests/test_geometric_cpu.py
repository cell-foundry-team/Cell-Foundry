"""Tests for the geometric Stage 1 augmentations 1j (elastic) and 1k (shear) in v2_geometric.py.

CPU, synthetic images, no IMES data, no weights; about a minute. PASS = every line "ok", then "ALL PASSED".

  1. Configs 1j/1k load; only [augment]/[extra_aug] differ from Stage 0.
  2. Crop without deformation (p = 0): bit-identical to Cellpose's crop, same numpy global state after.
  3. Window + recompute WITHOUT deformation (zero_deform): image equals Cellpose's crop; recomputed
     targets agree with Cellpose's interpolated targets (cell-probability agreement, flow direction).
     This checks that the bigger window, the replayed random draws and the recompute are right.
  4. With deformation: the mask really changes, flows stay unit length inside cells, numpy global
     state after the crop equals the baseline's (crop sequence unchanged).
  5. Training loop: 1j and 1k run end to end; applied share follows p; val pass unchanged.

Usage (PowerShell, from this folder):
    uv run --project "<repo>\\cellpose-env" --no-sync python tests\\test_geometric_cpu.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tests"))
import v2_geometric as vg                     # noqa: E402
import v2_loop                                # noqa: E402
from test_augment_cpu import TinyNet, synthetic_set   # noqa: E402
from v2_augment import ExtraAugment           # noqa: E402
from v2_config import load_config             # noqa: E402

FAILED = []
CPU = torch.device("cpu")


def check(cond, msg):
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def data_and_cfg(name):
    cfg = load_config(HERE / "configs" / f"stage1{'j' if name == 'elastic' else 'k'}_{name}.toml")
    cfg["train"].update(bsize=96)
    imgs, lbls = synthetic_set(3, 0)
    d = v2_loop.prepare_data(imgs, lbls, imgs[:1], lbls[:1], cfg, CPU)
    return cfg, d


def baseline_crop(img, lbl, cfg):
    from cellpose.transforms import random_rotate_and_resize
    x, l = random_rotate_and_resize([img], lbls=[lbl], rescale=np.ones(1, "float32"), bsize=cfg["train"]["bsize"],
                                    scale_range=cfg["augment"]["scale_range"], device=CPU)[:2]
    return x[0], l[0]


def test_configs():
    base = load_config(HERE / "configs" / "stage0_v1_repro.toml")
    for f in ("stage1j_elastic.toml", "stage1k_shear.toml"):
        cfg = load_config(HERE / "configs" / f)
        same = all(cfg[k] == base[k] for k in ("model", "data", "train", "val_loss"))
        check(same and ExtraAugment(cfg).geometric, f"{f}: loads, geometric, only [augment]/[extra_aug] differ")


def test_crops():
    for name in ("elastic", "shear"):
        cfg, d = data_and_cfg(name)
        img, lab = d["train_data"][0], d["train_labels"][0]
        lbl, mask = lab[1:], lab[0]
        bs = cfg["train"]["bsize"]

        # 2. p = 0 -> Cellpose's own crop
        cfg0 = copy.deepcopy(cfg)
        cfg0["extra_aug"]["p"] = 0.0
        np.random.seed(5)
        xb, lb = baseline_crop(img, lbl, cfg)
        st_b = np.random.get_state()[1].copy()
        np.random.seed(5)
        xg, lg = vg.geometric_batch(ExtraAugment(cfg0), [img], [lbl], [mask], cfg0, CPU, np.random.default_rng(1))
        check(torch.equal(xg[0], xb) and torch.equal(lg[0], lb) and np.array_equal(np.random.get_state()[1], st_b),
              f"{name}: p = 0 -> identical to Cellpose's crop, same numpy state after")

        # 3. zero deformation: window + replay + recompute reproduce Cellpose's crop
        agree, cos, img_err = [], [], []
        for s in range(20):
            np.random.seed(100 + s)
            xb, lb = baseline_crop(img, lbl, cfg)
            st_b = np.random.get_state()[1].copy()
            np.random.seed(100 + s)
            xz, lz, _ = vg.deformed_crop(img, mask, bs, cfg["augment"]["scale_range"], name, cfg["extra_aug"],
                                         np.random.default_rng(s), CPU, zero_deform=True)
            if not np.array_equal(np.random.get_state()[1], st_b):
                FAILED.append(f"{name}: numpy state differs after replay (seed {s})")
            img_err.append(float((xz - xb).abs().max()))
            cell_b, cell_z = lb[0] > 0.5, lz[0] > 0.5
            agree.append(float((cell_b == cell_z).float().mean()))
            both = cell_b & cell_z
            if both.sum() > 50:
                fb, fz = lb[1:, both], lz[1:, both]
                c = (fb * fz).sum(0) / (fb.norm(dim=0) * fz.norm(dim=0) + 1e-8)
                cos.append(float(c.median()))
        # not bit-identical: the bigger window changes the normalised grid coordinates -> float32 rounding (~1e-5)
        check(max(img_err) < 1e-4, f"{name}: zero deformation, image = Cellpose's crop up to float rounding "
                                   f"(max diff {max(img_err):.1e} < 1e-4), "
                                   "numpy state equal after every crop")
        check(min(agree) > 0.97, f"{name}: zero deformation, cell/background agreement min {min(agree):.3f} (> 0.97)")
        check(len(cos) >= 10 and float(np.median(cos)) > 0.95,
              f"{name}: zero deformation, recomputed vs Cellpose flow direction: median cosine {np.median(cos):.3f} "
              f"over {len(cos)} crops (> 0.95)")

        # 4. real deformation
        changed, unit = [], []
        for s in range(10):
            np.random.seed(200 + s)
            baseline_crop(img, lbl, cfg)
            st_b = np.random.get_state()[1].copy()
            np.random.seed(200 + s)
            xz, lz, _ = vg.deformed_crop(img, mask, bs, cfg["augment"]["scale_range"], name, cfg["extra_aug"],
                                         np.random.default_rng(s), CPU, zero_deform=True)
            np.random.seed(200 + s)
            xd, ld, info = vg.deformed_crop(img, mask, bs, cfg["augment"]["scale_range"], name, cfg["extra_aug"],
                                            np.random.default_rng(s), CPU)
            if not np.array_equal(np.random.get_state()[1], st_b):
                FAILED.append(f"{name}: numpy state differs after deformation (seed {s})")
            changed.append(float(((lz[0] > 0.5) != (ld[0] > 0.5)).float().mean()))
            inside = ld[0] > 0.5
            if inside.sum() > 50:
                unit.append(float(ld[1:, inside].norm(dim=0).median()))
        check(min(changed) > 0 and torch.isfinite(xd).all() and xd.shape == xz.shape,
              f"{name}: deformation changes the mask (changed pixels {min(changed):.3f}..{max(changed):.3f}), "
              "shapes kept, values finite")
        check(len(unit) > 0 and abs(np.median(unit) - 1) < 0.05, f"{name}: recomputed flows unit length inside cells "
              f"(median |flow| {np.median(unit):.3f})")
        print(f"      e.g. drawn values: {info}")


def test_loop():
    for name in ("elastic", "shear"):
        cfg, d = data_and_cfg(name)
        cfg["train"].update(n_epochs=12, bsize=64)
        cfg["extra_aug"]["margin"] = 32.0
        torch.manual_seed(0)
        res = v2_loop.train(TinyNet(), copy.deepcopy(d), cfg, 0, CPU, log=lambda m: None)
        ea = res["extra_aug"]
        check(ea["crops_seen"] == 36 and 0 < ea["crops_applied"] < 36 and np.isfinite(res["train_losses"]).all(),
              f"{name}: 12 epochs end to end, applied {ea['crops_applied']}/36 crops at p = 0.5, losses finite")
        base = copy.deepcopy(cfg)
        base["augment"]["extra"] = "none"
        base.pop("extra_aug")
        torch.manual_seed(0)
        res0 = v2_loop.train(TinyNet(), copy.deepcopy(d), base, 0, CPU, log=lambda m: None)
        v, v0 = res["val_losses"], res0["val_losses"]
        check(np.array_equal(np.isnan(v), np.isnan(v0)), f"{name}: val loss at the same epochs as the baseline")


def main():
    for t in (test_configs, test_crops, test_loop):
        print(f"\n--- {t.__name__}")
        t()
    print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
