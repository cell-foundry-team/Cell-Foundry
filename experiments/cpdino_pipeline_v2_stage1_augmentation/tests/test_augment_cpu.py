"""Tests for the Stage 1 extra augmentations (v2_augment.py) and their hook in v2_loop.py.

No IMES data and no model weights needed: synthetic images, a tiny stand-in network, CPU only.
Runs in about a minute. PASS = every check prints "ok" and the script ends with "ALL PASSED".

What is checked:
  1. Configs: Stage 0 config still loads (extra resolves to "none"); every Stage 1 config loads;
     broken configs are refused.
  2. Each augmentation: p = 0 leaves the crop unchanged; p = 1 changes it as its formula says;
     the applied share matches p; shape, dtype and value ranges are right.
  3. Random numbers: the augmentation never changes numpy's global generator or torch's generator;
     same seed + epoch -> same result, other epoch -> other result.
  4. Training loop: extra = "none" and extra with p = 0 give bit-identical weights (the extra
     generator does not disturb anything); with p = 1 the network sees the SAME crops (same position,
     angle, flip, scale) as the baseline, only the intensities differ; the val-loss pass is never
     augmented.

Usage (PowerShell, from this folder):
    uv run --project "<repo>\\cellpose-env" python tests\\test_augment_cpu.py
"""

from __future__ import annotations

import copy
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import v2_augment as va                      # noqa: E402
import v2_loop                               # noqa: E402
from v2_config import load_config            # noqa: E402

FAILED = []


def check(cond: bool, msg: str) -> None:
    print(("ok    " if cond else "FAIL  ") + msg)
    if not cond:
        FAILED.append(msg)


def cfg_for(name: str, **params) -> dict:
    cfg = {"augment": {"extra": name}}
    if name != "none":
        cfg["extra_aug"] = params
    errors = va.validate(cfg)
    if errors:
        raise ValueError(errors)
    return cfg


def crop_batch(seed: int = 0, b: int = 2, c: int = 3, h: int = 64, w: int = 80) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand((b, c, h, w), generator=g) * 1.2 - 0.1       # values a bit outside 0..1 too


# ----------------------------------------------------------------------------- 1. configs
def test_configs() -> None:
    cfg0 = load_config(HERE / "configs" / "stage0_v1_repro.toml")
    check(cfg0["augment"]["extra"] == "none" and "extra_aug" not in cfg0, "Stage 0 config: extra resolves to 'none'")
    names = []
    for f in sorted((HERE / "configs").glob("stage1*.toml")):
        cfg = load_config(f)
        names.append(cfg["augment"]["extra"])
        diff = {k for k in ("model", "data", "train", "val_loss") if cfg[k] != cfg0[k]}
        check(not diff, f"{f.name}: loads, only [augment]/[extra_aug] differ from Stage 0")
    check(sorted(names) == sorted(["brightness", "contrast", "gamma", "illumination", "blur", "noise",
                                   "colour", "greyscale", "none", "elastic", "shear"]),
          f"Stage 1 configs cover 1a-1k: {names}")
    bad = {
        "unknown name": ('extra = "sharpen"', ""),
        "elastic without its parameters": ('extra = "elastic"', "[extra_aug]\np = 0.5\n"),
        "missing parameter": ('extra = "brightness"', "[extra_aug]\np = 0.5\n"),
        "p out of range": ('extra = "brightness"', "[extra_aug]\np = 1.5\ndelta = 0.1\n"),
        "unknown parameter": ('extra = "greyscale"', "[extra_aug]\np = 0.2\nstrength = 1\n"),
        "params without extra": ('extra = "none"', "[extra_aug]\np = 0.5\n"),
        "sigma_low > sigma_high": ('extra = "blur"', "[extra_aug]\np = 0.5\nsigma_low = 1.5\nsigma_high = 0.5\n"),
    }
    base = (HERE / "configs" / "stage0_v1_repro.toml").read_text(encoding="utf-8")
    for label, (line, section) in bad.items():
        text = base.replace('scale_range = 0.5 ', f'{line}\nscale_range = 0.5 ') + "\n" + section
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.toml"
            p.write_text(text, encoding="utf-8")
            try:
                load_config(p)
                refused = False
            except SystemExit:
                refused = True
        check(refused, f"broken config refused: {label}")


# ----------------------------------------------------------------------------- 2. each augmentation
SETTINGS = {
    "brightness": {"delta": 0.10},
    "contrast": {"low": 0.8, "high": 1.25},
    "gamma": {"low": 0.7, "high": 1.4},
    "illumination": {"max_strength": 0.15},
    "blur": {"sigma_low": 0.5, "sigma_high": 1.5},
    "noise": {"max_std": 0.03},
    "colour": {"gain": 0.10, "offset": 0.03},
    "greyscale": {},
}


def test_each() -> None:
    x = crop_batch()
    for name, params in SETTINGS.items():
        rng = np.random.default_rng(7)
        off = va.ExtraAugment(cfg_for(name, p=0.0, **params))(x, rng)
        check(torch.equal(off, x), f"{name}: p = 0 leaves the crop unchanged")
        on = va.ExtraAugment(cfg_for(name, p=1.0, **params))(x, np.random.default_rng(7))
        check(on.shape == x.shape and on.dtype == x.dtype and torch.isfinite(on).all()
              and not torch.equal(on, x), f"{name}: p = 1 changes the crop (shape/dtype kept, finite)")

        aug = va.ExtraAugment(cfg_for(name, p=0.3, **params))
        rng = np.random.default_rng(3)
        for _ in range(1000):
            aug(x[:1], rng)
        check(aug.n_seen == 1000 and abs(aug.n_applied / 1000 - 0.3) < 0.05,
              f"{name}: applied to {aug.n_applied}/1000 crops at p = 0.3")

    # formula checks (p = 1, many crops)
    xs = crop_batch(b=1)
    one = lambda name, seed, **kw: va.ExtraAugment(cfg_for(name, p=1.0, **{**SETTINGS[name], **kw}))(
        xs, np.random.default_rng(seed))[0]
    d = [float((one("brightness", s) - xs[0]).mean()) for s in range(300)]
    shifts = [(one("brightness", s) - xs[0]) for s in range(5)]
    check(all(float(t.max() - t.min()) < 1e-6 for t in shifts) and max(map(abs, d)) <= 0.1
          and max(d) > 0.08 and min(d) < -0.08, f"brightness: one constant shift per crop, range {min(d):.3f}..{max(d):.3f}")

    k = []
    for s in range(300):
        y = one("contrast", s)
        m = xs[0].mean()
        k.append(float(((y - m) / (xs[0] - m)).median()))
    check(0.8 <= min(k) and max(k) <= 1.25 and float(one("contrast", 0).mean() - xs[0].mean()) ** 2 < 1e-10,
          f"contrast: factor {min(k):.3f}..{max(k):.3f}, crop mean kept")

    t = torch.linspace(-0.5, 1.5, 201).view(1, 1, 1, 201).expand(1, 3, 1, 201).contiguous()
    gy = va.ExtraAugment(cfg_for("gamma", p=1.0, **SETTINGS["gamma"]))(t, np.random.default_rng(1))[0, 0, 0]
    outside = (t[0, 0, 0] < 0) | (t[0, 0, 0] > 1)
    check(torch.allclose(gy[outside], t[0, 0, 0][outside]) and bool((gy[1:] >= gy[:-1]).all())
          and abs(float(gy[100]) - 0.5) > 1e-3, "gamma: values outside 0..1 unchanged, curve monotonic and continuous")

    r = va._ramp(64, 80, 0.7, "cpu", torch.float32)
    check(abs(float(r.max()) - 1) < 1e-5 and abs(float(r.min()) + 1) < 1e-5, "illumination: ramp spans exactly -1..+1")
    flat = torch.ones(1, 3, 64, 80)
    ill = [va.ExtraAugment(cfg_for("illumination", p=1.0, **SETTINGS["illumination"]))(flat, np.random.default_rng(s))[0]
           for s in range(200)]
    check(max(float(i.max()) for i in ill) <= 1.15 + 1e-5 and min(float(i.min()) for i in ill) >= 0.85 - 1e-5,
          "illumination: a flat crop stays within 1 +- 0.15")

    b = one("blur", 0)
    check(abs(float(b.mean() - xs[0].mean())) < 0.01 and float(b.std()) < float(xs[0].std()),
          "blur: mean kept, contrast of noise reduced")
    impulse = torch.zeros(1, 1, 41, 41)
    impulse[0, 0, 20, 20] = 1
    k1 = va._gaussian_blur(impulse[0], 1.5)[0]
    var = float((k1 * (torch.arange(41) - 20.0).view(1, -1) ** 2).sum())
    check(abs(float(k1.sum()) - 1) < 1e-5 and abs(var - 1.5 ** 2) < 0.02, f"blur: kernel sums to 1, variance {var:.3f} = sigma^2 2.25")

    stds = [float((one("noise", s) - xs[0]).std()) for s in range(200)]
    check(max(stds) <= 0.03 * 1.05 and max(stds) > 0.025, f"noise: per-crop std {min(stds):.4f}..{max(stds):.4f} (max 0.03)")

    flatc = torch.full((1, 3, 8, 8), 0.5)
    vals = torch.stack([va.ExtraAugment(cfg_for("colour", p=1.0, **SETTINGS["colour"]))(flatc, np.random.default_rng(s))[0, :, 0, 0]
                        for s in range(300)])
    check(float(vals.min()) >= 0.5 * 0.9 - 0.03 - 1e-6 and float(vals.max()) <= 0.5 * 1.1 + 0.03 + 1e-6
          and float((vals[:, 0] - vals[:, 1]).abs().max()) > 0.02, "colour: per-channel gain/offset in range, channels differ")

    gr = one("greyscale", 0)
    check(torch.equal(gr[0], gr[1]) and torch.equal(gr[1], gr[2]) and torch.allclose(gr[0], xs[0].mean(0)),
          "greyscale: all channels equal to the channel mean")


# ----------------------------------------------------------------------------- 3. random numbers
def test_rng_isolation() -> None:
    x = crop_batch()
    np.random.seed(123)
    torch.manual_seed(123)
    np_state, torch_state = np.random.get_state()[1].copy(), torch.get_rng_state().clone()
    for name, params in SETTINGS.items():
        aug = va.ExtraAugment(cfg_for(name, p=0.5, **params))
        rng = aug.epoch_rng(seed=1, epoch=4)
        for _ in range(20):
            aug(x, rng)
    check(np.array_equal(np.random.get_state()[1], np_state) and torch.equal(torch.get_rng_state(), torch_state),
          "no augmentation touches numpy's global or torch's generator")
    a = va.ExtraAugment(cfg_for("noise", p=1.0, max_std=0.03))
    y1 = a(x, a.epoch_rng(0, 5))
    y2 = a(x, a.epoch_rng(0, 5))
    y3 = a(x, a.epoch_rng(0, 6))
    y4 = a(x, a.epoch_rng(1, 5))
    check(torch.equal(y1, y2) and not torch.equal(y1, y3) and not torch.equal(y1, y4),
          "same seed + epoch -> identical; other epoch or seed -> different")


# ----------------------------------------------------------------------------- 4. training loop
class TinyNet(torch.nn.Module):
    """Stand-in for the Cellpose network: the attributes v2_loop.train uses, a 3-channel output."""

    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)
        self.diam_labels = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self._dtype = torch.float32

    @property
    def dtype(self):
        return self._dtype

    @dtype.setter
    def dtype(self, value):
        self._dtype = value
        self.to(value)

    def forward(self, x):
        return self.conv(x), None


def synthetic_set(n: int, seed: int):
    """n images 160 x 200 x 3 uint8 with round 'cells' and matching instance masks."""
    rng = np.random.default_rng(seed)
    imgs, lbls = [], []
    yy, xx = np.mgrid[:160, :200]
    for _ in range(n):
        img = np.full((160, 200, 3), 200, np.float32) + rng.normal(0, 5, (160, 200, 3))
        lab = np.zeros((160, 200), np.int32)
        for k in range(1, 9):
            cy, cx, r = rng.integers(20, 140), rng.integers(20, 180), rng.integers(8, 15)
            disk = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r) & (lab == 0)
            lab[disk] = k
            img[disk] -= rng.uniform(40, 80, 3)
        imgs.append(np.clip(img, 0, 255).astype(np.uint8))
        lbls.append(lab)
    return imgs, lbls


def run(cfg: dict, data: dict, seed: int, record: list | None = None):
    torch.manual_seed(seed)
    net = TinyNet()
    orig = v2_loop._batch_loss
    if record is not None:
        def spy(net_, imgs, lbls, cfg_, device, extra=None, rng=None, masks=None):
            from cellpose.transforms import random_rotate_and_resize
            state = np.random.get_state()
            x, _ = random_rotate_and_resize(imgs, lbls=lbls, rescale=np.ones(len(imgs), "float32"),
                                            bsize=cfg_["train"]["bsize"],
                                            scale_range=cfg_["augment"]["scale_range"], device=device)[:2]
            np.random.set_state(state)                    # replay: the real call draws the same numbers
            record.append((x.clone(), extra is not None))
            return orig(net_, imgs, lbls, cfg_, device, extra, rng, masks)
        v2_loop._batch_loss = spy
    try:
        res = v2_loop.train(net, copy.deepcopy(data), cfg, seed, torch.device("cpu"), log=lambda m: None)
    finally:
        v2_loop._batch_loss = orig
    return res, {k: v.clone() for k, v in net.state_dict().items()}


def test_loop() -> None:
    base = load_config(HERE / "configs" / "stage0_v1_repro.toml")
    base["train"].update(n_epochs=12, bsize=64)          # 12 epochs: val passes at 0, 5, 10 included
    tr_i, tr_l = synthetic_set(3, 0)
    va_i, va_l = synthetic_set(1, 1)
    data = v2_loop.prepare_data(tr_i, tr_l, va_i, va_l, base, torch.device("cpu"))

    def variant(name, p):
        cfg = copy.deepcopy(base)
        cfg["augment"]["extra"] = name
        if name != "none":
            cfg["extra_aug"] = {"p": p, "delta": 0.10}
        return cfg

    rec_none, rec_p1 = [], []
    res_none, w_none = run(variant("none", 0), data, seed=1, record=rec_none)
    res_p0, w_p0 = run(variant("brightness", 0.0), data, seed=1)
    res_p1, w_p1 = run(variant("brightness", 1.0), data, seed=1, record=rec_p1)
    res_s2, _ = run(variant("none", 0), data, seed=2)

    same = all(torch.equal(w_none[k], w_p0[k]) for k in w_none)
    check(same and np.array_equal(res_none["train_losses"], res_p0["train_losses"]),
          "extra 'none' and brightness p = 0: bit-identical losses and weights")
    check(res_p0["extra_aug"]["crops_seen"] == 36 and res_p0["extra_aug"]["crops_applied"] == 0
          and res_p1["extra_aug"]["crops_applied"] == 36 and res_none["extra_aug"]["crops_seen"] == 0,
          f"crop counters: p0 {res_p0['extra_aug']}, p1 applied {res_p1['extra_aug']['crops_applied']}/36")
    check(not all(torch.equal(w_none[k], w_p1[k]) for k in w_none), "brightness p = 1 changes the trained weights")
    check(not np.array_equal(res_none["train_losses"], res_s2["train_losses"]), "negative control: seed 2 differs from seed 1")

    tr_none = [x for x, is_train in rec_none if is_train]
    tr_p1 = [x for x, is_train in rec_p1 if is_train]
    check(len(tr_none) == len(tr_p1) == 36 and all(torch.equal(a, b) for a, b in zip(tr_none, tr_p1)),
          "with p = 1 the training crops before the extra step are identical to the baseline (same position/angle/flip/scale)")
    n_val = sum(1 for _, is_train in rec_p1 if not is_train)
    check(n_val == 3 and len(rec_p1) == 39,
          f"val-loss passes (epochs 0, 5, 10: {n_val} crops) run without the extra augmentation")

def main() -> int:
    for t in (test_configs, test_each, test_rng_isolation, test_loop):
        print(f"\n--- {t.__name__}")
        t()
    print("\nALL PASSED" if not FAILED else f"\n{len(FAILED)} FAILED: {FAILED}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
