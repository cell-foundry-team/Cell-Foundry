"""Training loop for pipeline v2 (Stage 0: same maths and same random numbers as Cellpose train_seg).

Why our own loop: Cellpose's train_seg (4.2.1.1) fixes the augmentation (crop, rotation, scale,
flip), re-seeds numpy every epoch and has no hooks for sampling, intensity augmentation or other
preprocessing. This loop does the same work step by step, so later stages can change one piece at
a time. In Stage 0 it reuses Cellpose's own building blocks, so that seed k here draws the same
crops as seed k in v1:

    data preparation   cellpose.train._process_train_test  (flows, diameters, 1-99 % normalisation)
    augmentation       cellpose.transforms.random_rotate_and_resize
                       + optional Stage 1 extra augmentation (v2_augment.py, training crops only)
    loss               cellpose.train._loss_fn_seg          (flow MSE + cell-probability BCE)

Random numbers (must stay in this order for an exact match with v1):
    numpy  np.random.seed(epoch + offset) at the start of every epoch; np.random.seed(42 + offset)
           before each val-loss pass. offset = 100000 * seed (v1: numpy_seed_offset).
    torch  seeded once before the model is built; the network draws layer drops (training) and a
           dummy torch.randn output on every forward pass (training AND val), so the val passes
           must happen at the same epochs as in v1.
    extra  Stage 1 augmentations use their own generator (v2_augment.ExtraAugment.epoch_rng), so
           they never change the numpy or torch sequences above. With extra = "none" the loop is
           exactly the Stage 0 loop.
"""

from __future__ import annotations

import time
from importlib.metadata import PackageNotFoundError, version as package_version

import numpy as np
import torch

from v2_augment import ExtraAugment
from v2_geometric import geometric_batch

REQUIRED_CELLPOSE = "4.2.1.1"   # the private functions above were checked in this version only


def check_cellpose_version(required: str = REQUIRED_CELLPOSE) -> str:
    """Stop unless the installed Cellpose is exactly `required`.

    This loop calls Cellpose's PRIVATE functions (_process_train_test, _loss_fn_seg). Private means
    they can change or disappear in any release without notice, and the Stage 0 equivalence was
    proven for 4.2.1.1 only. A plain `assert` is not used because `python -O` skips asserts.
    """
    try:
        installed = package_version("cellpose")
    except PackageNotFoundError:
        raise RuntimeError("Cellpose is not installed in this environment; pipeline v2 needs "
                           f"cellpose=={required} (use the cellpose-env environment).") from None
    if installed != required:
        raise RuntimeError(f"Pipeline v2 needs cellpose=={required}, but {installed} is installed. "
                           "v2_loop.py uses Cellpose's private _process_train_test and _loss_fn_seg, "
                           "which were only checked in that version. Use the cellpose-env environment, "
                           "or re-run the Stage 0 equivalence test before changing the version.")
    return installed


check_cellpose_version()   # runs on import, so train_v2.py and the equivalence test are both covered

SEED_STRIDE = 100_000      # same as v1: runs with different seeds never share an epoch seed
VAL_SEED = 42              # Cellpose's fixed seed for the val-loss crops


def lr_schedule_cellpose(learning_rate: float, n_epochs: int) -> np.ndarray:
    """Learning rate per epoch, identical to Cellpose 4.2.1.1 train_seg.

    epochs 0-9: linear warm-up from 0 to learning_rate (epoch 0 = 0, so it does not learn);
    then constant; for n_epochs > 99 the last 50 epochs are replaced by 10 blocks of 5 epochs,
    each half the previous one (for n_epochs > 300: last 100 epochs, blocks of 10).
    """
    lr = np.linspace(0, learning_rate, 10)
    lr = np.append(lr, learning_rate * np.ones(max(0, n_epochs - 10)))
    if n_epochs > 300:
        lr = lr[:-100]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(10))
    elif n_epochs > 99:
        lr = lr[:-50]
        for _ in range(10):
            lr = np.append(lr, lr[-1] / 2 * np.ones(5))
    return lr


def val_loss_epochs_cellpose(n_epochs: int) -> list[int]:
    """Epochs at which Cellpose computes the val loss: epoch 5 and every 10th epoch."""
    return [e for e in range(n_epochs) if e == 5 or e % 10 == 0]


def prepare_data(train_imgs, train_lbls, val_imgs, val_lbls, cfg: dict, device):
    """Flows, diameters and normalisation exactly as Cellpose train_seg prepares them.

    Images are H x W x 3 (channel_axis = -1), labels 2D int. Returns a dict with the prepared
    train/val lists (images: 3 x H x W float32, normalised; labels: [mask, cellprob, flowY, flowX]).
    """
    from cellpose import models, train

    if cfg["data"]["normalize"] != "cellpose_default":
        raise NotImplementedError(cfg["data"]["normalize"])
    normalize_params = dict(models.normalize_default)
    normalize_params["normalize"] = True
    out = train._process_train_test(
        train_data=train_imgs, train_labels=train_lbls,
        test_data=val_imgs, test_labels=val_lbls,
        load_files=True, min_train_masks=cfg["train"]["min_train_masks"],
        compute_flows=False, channel_axis=-1,
        normalize_params=normalize_params, device=device)
    (tr_data, tr_labels, _, _, _, diam_train, va_data, va_labels, _, _, _, _, normed) = out
    if not normed:
        raise RuntimeError("Cellpose did not normalise the training data (unexpected).")
    return {"train_data": tr_data, "train_labels": tr_labels, "diam_train": diam_train,
            "val_data": va_data, "val_labels": va_labels}


def _batch_loss(net, imgs, lbls, cfg, device, extra=None, rng=None, masks=None):
    """Augment one batch, run the network, return the Cellpose segmentation loss.

    extra/rng: Stage 1 extra augmentation and its generator; None for the val-loss pass.
    masks: instance masks of the batch (needed only by the geometric augmentations 1j/1k).
    """
    from cellpose.train import _loss_fn_seg
    from cellpose.transforms import random_rotate_and_resize

    if extra is not None and extra.geometric:
        x, lbl = geometric_batch(extra, imgs, lbls, masks, cfg, device, rng)   # flows recomputed
    else:
        rsc = np.ones(len(imgs), "float32")  # rescale=False in v1 -> no diameter-based resizing
        x, lbl = random_rotate_and_resize(imgs, lbls=lbls, rescale=rsc, bsize=cfg["train"]["bsize"],
                                          scale_range=cfg["augment"]["scale_range"], device=device)[:2]
        if extra is not None:
            x = extra(x, rng)                # after normalisation + crop; flows are not changed
    with torch.autocast(device_type=device.type, dtype=net.dtype):
        y = net(x)[0]
    if y.shape[1] != 3:
        raise RuntimeError(f"expected 3 output channels (flows + cellprob), got {y.shape[1]}")
    return _loss_fn_seg(lbl, y, device), len(x)


def train(net, data: dict, cfg: dict, seed: int, device, log=print) -> dict:
    """Train `net` in place. Returns per-epoch train loss, val loss (NaN where not computed), time."""
    tc = cfg["train"]
    if tc["precision"] != "fp32" or cfg["augment"]["engine"] != "cellpose" or tc["crops_per_image"] != 1:
        raise NotImplementedError("Stage 0 implements only fp32, cellpose augmentation, 1 crop per image.")

    offset = SEED_STRIDE * seed
    n_epochs, batch_size = tc["n_epochs"], tc["batch_size"]
    tr_data, tr_labels = data["train_data"], data["train_labels"]
    va_data, va_labels = data["val_data"], data["val_labels"]
    nimg, nimg_val = len(tr_data), (len(va_data) if va_data is not None else 0)

    net.dtype = torch.float32       # Cellpose loads bf16; train_seg trains in FP32 (setter converts)
    net.diam_labels.data = torch.Tensor([data["diam_train"].mean()]).to(device)
    lr = lr_schedule_cellpose(tc["learning_rate"], n_epochs)
    val_epochs = set(val_loss_epochs_cellpose(n_epochs))
    optimizer = torch.optim.AdamW(net.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    extra = ExtraAugment(cfg)

    train_losses = np.zeros(n_epochs)
    val_losses = np.full(n_epochs, np.nan)
    t0 = time.time()
    for epoch in range(n_epochs):
        np.random.seed(epoch + offset)
        aug_rng = extra.epoch_rng(seed, epoch)                  # own stream, see module docstring
        order = np.random.permutation(np.arange(nimg))          # 1 crop per image, random order
        for group in optimizer.param_groups:
            group["lr"] = lr[epoch]
        net.train()
        for k in range(0, nimg, batch_size):
            inds = order[k:k + batch_size]
            imgs = [tr_data[i] for i in inds]
            lbls = [tr_labels[i][1:] for i in inds]             # drop the mask, keep cellprob + flows
            masks = [tr_labels[i][0] for i in inds] if extra.geometric else None
            loss, n = _batch_loss(net, imgs, lbls, cfg, device, extra, aug_rng, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses[epoch] += loss.item() * n
        train_losses[epoch] /= nimg

        if epoch in val_epochs and nimg_val:
            np.random.seed(VAL_SEED + offset)
            vorder = np.random.permutation(np.arange(nimg_val))
            total = 0.0
            for k in range(0, nimg_val, batch_size):
                with torch.no_grad():
                    net.eval()
                    inds = vorder[k:k + batch_size]
                    loss, n = _batch_loss(net, [va_data[i] for i in inds],
                                          [va_labels[i][1:] for i in inds], cfg, device)
                    total += loss.item() * n
            val_losses[epoch] = total / nimg_val
            log(f"epoch {epoch:3d}  train {train_losses[epoch]:.4f}  val {val_losses[epoch]:.4f}  "
                f"lr {lr[epoch]:.2e}  {time.time() - t0:.0f}s")
    if extra.active:
        log(f"extra augmentation '{extra.name}': applied to {extra.n_applied} of {extra.n_seen} training crops "
            f"({100 * extra.n_applied / max(1, extra.n_seen):.1f} %, p = {extra.params['p']})")
    return {"train_losses": train_losses, "val_losses": val_losses, "seconds": time.time() - t0, "lr": lr,
            "extra_aug": {"name": extra.name, "params": extra.params,
                          "crops_seen": extra.n_seen, "crops_applied": extra.n_applied}}
