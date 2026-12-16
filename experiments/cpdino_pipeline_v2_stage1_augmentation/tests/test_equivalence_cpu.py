"""Equivalence test: does the v2 loop do exactly what v1 did (Cellpose train_seg + numpy seed offset)?

Runs both on the CPU (deterministic) with a small setting: 2 training images, 1 val image,
12 epochs (so val-loss passes at epochs 0, 5, 10 are included), 64 px crops, seed 1, starting from
the SAME weights. Then compares the per-epoch train losses and every final weight.
PASS = identical losses and identical weights (bit for bit).

The 64 px crops and 12 epochs only keep the CPU run short; the code path is the one used for real
runs (384 px, 100 epochs, GPU). Exact equality is expected only on the CPU: on a GPU tiny
floating-point differences between runs are normal.

Usage:
    python tests/test_equivalence_cpu.py --repo "<repo>" --group-dir "<data>\\Training_porcine_bf" `
        [--base-model cpdino-vitb]
    --base-model: a built-in name or a weights file; default cpdino-vitb (downloaded once by Cellpose).
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import v2_loop                                   # noqa: E402
from train_v2 import load_subset, SPLIT_REL, V1_SCRIPTS_REL   # noqa: E402

SEED, N_EPOCHS, BSIZE, N_TRAIN, N_VAL = 1, 12, 64, 2, 1
CFG = {"data": {"normalize": "cellpose_default"},
       "train": {"n_epochs": N_EPOCHS, "learning_rate": 1e-5, "weight_decay": 0.1, "batch_size": 1,
                 "bsize": BSIZE, "crops_per_image": 1, "min_train_masks": 0, "precision": "fp32"},
       "augment": {"engine": "cellpose", "scale_range": 0.5}}


def build(base_model, sio):
    """Seed torch, then build the model exactly as both scripts do (CPU)."""
    random.seed(SEED)
    torch.manual_seed(SEED)
    return sio.load_cellpose(base_model, use_gpu=False)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--base-model", default="cpdino-vitb")
    a = p.parse_args()
    sys.path.insert(0, str(a.repo / V1_SCRIPTS_REL))
    import split_io as sio
    from finetune_cpdino import numpy_seed_offset, SEED_STRIDE    # v1's seed shift
    from cellpose import train

    split = sio.load_split(a.repo / SPLIT_REL)["splits"]
    tr_imgs, tr_lbls = load_subset(split["train"][:N_TRAIN], a.group_dir, sio)
    va_imgs, va_lbls = load_subset(split["val"][:N_VAL], a.group_dir, sio)
    print(f"images: train {split['train'][:N_TRAIN]}, val {split['val'][:N_VAL]}")

    # --- A: v1 = Cellpose train_seg inside numpy_seed_offset (same call as finetune_cpdino.py) ---
    model_a = build(a.base_model, sio)
    with tempfile.TemporaryDirectory() as tmp, numpy_seed_offset(SEED_STRIDE * SEED):
        file_a, losses_a, _ = train.train_seg(
            model_a.net, train_data=[i.copy() for i in tr_imgs], train_labels=[l.copy() for l in tr_lbls],
            test_data=[i.copy() for i in va_imgs], test_labels=[l.copy() for l in va_lbls],
            channel_axis=-1, learning_rate=1e-5, weight_decay=0.1, n_epochs=N_EPOCHS, batch_size=1,
            bsize=BSIZE, min_train_masks=0, save_path=tmp, save_every=100, model_name="a")
        state_a = torch.load(file_a, map_location="cpu", weights_only=True)   # FP32 weights v1 saved

    # --- B: v2 loop ---
    model_b = build(a.base_model, sio)
    data = v2_loop.prepare_data(tr_imgs, tr_lbls, va_imgs, va_lbls, CFG, model_b.device)
    res = v2_loop.train(model_b.net, data, CFG, SEED, model_b.device, log=lambda m: None)
    state_b = model_b.net.state_dict()             # FP32 weights v2 saves
    base = build(a.base_model, sio).net.state_dict()

    loss_diff = float(np.max(np.abs(np.asarray(losses_a) - res["train_losses"])))
    if set(state_a) != set(state_b):
        raise SystemExit("A and B have different weight names")
    w_diff = max(float((state_a[k] - state_b[k]).abs().max()) for k in state_a)
    changed = float((state_a["out.weight"] - base["out.weight"].float()).abs().max())
    print(f"train losses A: {np.round(losses_a, 5).tolist()}")
    print(f"train losses B: {np.round(res['train_losses'], 5).tolist()}")
    print(f"max |loss A - loss B| = {loss_diff:.3e}")
    print(f"max |weight A - weight B| over {len(state_a)} tensors = {w_diff:.3e}")
    print(f"(training changed the weights: max change of out.weight = {changed:.3e})")

    # negative control: the same loop with a different seed must NOT match (shows the test can fail)
    model_c = build(a.base_model, sio)
    data_c = v2_loop.prepare_data(tr_imgs, tr_lbls, va_imgs, va_lbls, CFG, model_c.device)
    res_c = v2_loop.train(model_c.net, data_c, CFG, SEED + 1, model_c.device, log=lambda m: None)
    ctrl_diff = float(np.max(np.abs(np.asarray(losses_a) - res_c["train_losses"])))
    print(f"negative control (v2 with seed {SEED + 1}): max |loss diff| = {ctrl_diff:.3e} (must be > 0)")
    ok = loss_diff == 0.0 and w_diff == 0.0 and changed > 0 and ctrl_diff > 0
    print("PASS: v2 loop == v1 train_seg" if ok else "FAIL: v2 loop differs from v1 train_seg")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
