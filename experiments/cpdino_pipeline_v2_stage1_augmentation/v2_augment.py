"""Extra training augmentations for pipeline v2, Stage 1 (one augmentation per variant).

The Stage 0 augmentation (Cellpose random_rotate_and_resize: 384 px crop, rotation -180..180 deg,
scale, h-flip) stays unchanged. A variant adds exactly ONE extra augmentation from this module,
named in the config:

    [augment]
    extra = "brightness"          # or "none" (= Stage 0); missing key also means "none"

    [extra_aug]                   # every parameter written out; checked by validate()
    p = 0.5
    delta = 0.10

Where it acts: on the crop that random_rotate_and_resize returns, i.e. AFTER Cellpose's percentile
normalisation (1st -> 0, 99th -> 1). Brightness/contrast applied before that normalisation would be
removed by it exactly, so they must come after it. Training crops only; the val-loss pass is never
augmented. Flow targets are not touched: photometric changes do not move any cell.

Random numbers: the module has its OWN generator, numpy.random.default_rng([AUG_STREAM, seed, epoch]),
created fresh every epoch. It never touches numpy's global generator (crops, angles, flips, image
order) or torch's generator (layer drop). So for a given seed the baseline and every photometric
variant see exactly the same crops in the same order; only the extra augmentation differs.
Every crop draws the same number of random values whether or not the augmentation is applied.

Implemented (photometric, act on the crop): brightness, contrast, gamma, illumination, blur, noise,
colour, greyscale. 1i (wider scale range) needs no code: set [augment] scale_range = 1.0.
Implemented (geometric, flows recomputed; see v2_geometric.py): elastic (1j), shear (1k).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

AUG_STREAM = 1      # tag that separates this generator from every other random stream

# name -> {parameter: (low, high)} allowed range. Every parameter must be given in the config.
PARAMS = {
    "none": {},
    "brightness": {"p": (0, 1), "delta": (0, 1)},                       # x + b, b ~ U(-delta, delta)
    "contrast": {"p": (0, 1), "low": (0.1, 1), "high": (1, 10)},        # m + c (x - m), c ~ U(low, high)
    "gamma": {"p": (0, 1), "low": (0.1, 1), "high": (1, 10)},           # ln g ~ U(ln low, ln high)
    "illumination": {"p": (0, 1), "max_strength": (0, 0.9)},           # x (1 + g r), g ~ U(0, max)
    "blur": {"p": (0, 1), "sigma_low": (0.1, 10), "sigma_high": (0.1, 10)},   # Gaussian, sigma ~ U
    "noise": {"p": (0, 1), "max_std": (0, 1)},                         # x + N(0, s^2), s ~ U(0, max)
    "colour": {"p": (0, 1), "gain": (0, 0.9), "offset": (0, 1)},        # per channel
    "greyscale": {"p": (0, 1)},                                         # all channels <- channel mean
    # geometric (v2_geometric.py): margin = extra border around the crop for the flow recompute
    "elastic": {"p": (0, 1), "sigma": (1, 64), "max_disp": (0, 32), "margin": (16, 256)},
    "shear": {"p": (0, 1), "shear": (0, 0.5), "aniso": (0, 0.5), "margin": (16, 256)},
}
PLANNED: set = set()
GEOMETRIC = {"elastic", "shear"}


def validate(cfg: dict) -> list[str]:
    """Check [augment] extra and [extra_aug]. Returns a list of error messages (empty = valid).

    Also fills in cfg["augment"]["extra"] = "none" if the key is missing, so the resolved value
    is what train_config.json records.
    """
    errors = []
    name = cfg.setdefault("augment", {}).setdefault("extra", "none")
    params = cfg.get("extra_aug")
    if name in PLANNED:
        return [f"[augment] extra = {name!r} is planned (Stage 1j/1k) but not implemented yet"]
    if name not in PARAMS:
        return [f"[augment] extra = {name!r} is not implemented (allowed: {sorted(PARAMS)})"]
    if name == "none":
        if params:
            errors.append("[extra_aug] given but [augment] extra = 'none'")
        return errors
    if not isinstance(params, dict):
        return [f"[augment] extra = {name!r} needs an [extra_aug] section with {sorted(PARAMS[name])}"]
    for key, (lo, hi) in PARAMS[name].items():
        if key not in params:
            errors.append(f"missing [extra_aug] {key} (needed for {name})")
            continue
        v = params[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (lo <= v <= hi):
            errors.append(f"[extra_aug] {key} = {v!r} outside the allowed range {lo}..{hi}")
    for key in params:
        if key not in PARAMS[name]:
            errors.append(f"unknown key [extra_aug] {key} for {name}")
    if not errors:
        for key in params:
            params[key] = float(params[key])
        if name in ("contrast", "gamma") and params["low"] > params["high"]:
            errors.append(f"[extra_aug] low > high for {name}")
        if name == "blur" and params["sigma_low"] > params["sigma_high"]:
            errors.append("[extra_aug] sigma_low > sigma_high for blur")
    return errors


class ExtraAugment:
    """One extra photometric augmentation, applied to training crops (B x C x H x W, normalised).

    Usage in the training loop:
        aug = ExtraAugment(cfg)                # once per run
        rng = aug.epoch_rng(seed, epoch)       # once per epoch
        x = aug(x, rng)                        # after random_rotate_and_resize, training only
    `aug.n_seen` / `aug.n_applied` count crops, as a check that the probability works.
    """

    def __init__(self, cfg: dict):
        self.name = cfg["augment"].get("extra", "none")
        self.params = dict(cfg.get("extra_aug") or {})
        if self.name not in PARAMS:
            raise ValueError(f"unknown extra augmentation {self.name!r}")
        self.n_seen = 0
        self.n_applied = 0

    @property
    def active(self) -> bool:
        return self.name != "none"

    @property
    def geometric(self) -> bool:
        """True for 1j/1k: the crop is built in v2_geometric.geometric_batch, not in __call__."""
        return self.name in GEOMETRIC

    def draw_apply(self, rng: np.random.Generator) -> bool:
        """Geometric variants: decide (and count) whether this crop gets the deformation."""
        self.n_seen += 1
        apply = rng.random() < self.params["p"]
        self.n_applied += int(apply)
        return apply

    @staticmethod
    def epoch_rng(seed: int, epoch: int) -> np.random.Generator:
        """Own generator for one epoch; independent of numpy's global state and of torch."""
        return np.random.default_rng([AUG_STREAM, seed, epoch])

    def __call__(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        if not self.active:
            return x
        if self.geometric:
            raise RuntimeError("geometric augmentations run in v2_geometric.geometric_batch, not here")
        out = torch.empty_like(x)
        for n in range(x.shape[0]):
            out[n] = self._one(x[n], rng)
        return out

    # ---------------------------------------------------------------- one crop (C x H x W)
    def _one(self, img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        p = self.params
        apply = rng.random() < p["p"]          # always drawn first
        name = self.name
        c, h, w = img.shape
        self.n_seen += 1

        # draw every parameter for this crop, applied or not (fixed number of draws per crop)
        if name == "brightness":
            b = rng.uniform(-p["delta"], p["delta"])
        elif name == "contrast":
            k = rng.uniform(p["low"], p["high"])
        elif name == "gamma":
            g = math.exp(rng.uniform(math.log(p["low"]), math.log(p["high"])))
        elif name == "illumination":
            theta = rng.uniform(0, 2 * math.pi)
            s = rng.uniform(0, p["max_strength"])
        elif name == "blur":
            sigma = rng.uniform(p["sigma_low"], p["sigma_high"])
        elif name == "noise":
            s = rng.uniform(0, p["max_std"])
            z = rng.standard_normal((c, h, w), dtype=np.float32)
        elif name == "colour":
            gains = rng.uniform(1 - p["gain"], 1 + p["gain"], size=c)
            offsets = rng.uniform(-p["offset"], p["offset"], size=c)
        # greyscale: no parameters

        if not apply:
            return img
        self.n_applied += 1
        if name == "brightness":
            return img + b
        if name == "contrast":
            m = img.mean()
            return m + k * (img - m)
        if name == "gamma":
            clipped = img.clamp(0, 1)
            return clipped.pow(g) + (img - clipped)        # only the 0..1 range is curved; continuous
        if name == "illumination":
            return img * (1 + s * _ramp(h, w, theta, img.device, img.dtype))
        if name == "blur":
            return _gaussian_blur(img, sigma)
        if name == "noise":
            return img + s * torch.from_numpy(z).to(img.device, img.dtype)
        if name == "colour":
            g_t = torch.as_tensor(gains, device=img.device, dtype=img.dtype).view(c, 1, 1)
            o_t = torch.as_tensor(offsets, device=img.device, dtype=img.dtype).view(c, 1, 1)
            return img * g_t + o_t
        if name == "greyscale":
            return img.mean(dim=0, keepdim=True).expand(c, h, w).clone()
        raise AssertionError(name)


def _ramp(h: int, w: int, theta: float, device, dtype) -> torch.Tensor:
    """Linear ramp over the crop in direction theta, exactly -1 at one corner and +1 at the opposite."""
    v = torch.linspace(-1, 1, h, device=device, dtype=dtype).view(h, 1)
    u = torch.linspace(-1, 1, w, device=device, dtype=dtype).view(1, w)
    r = u * math.cos(theta) + v * math.sin(theta)
    return r / (abs(math.cos(theta)) + abs(math.sin(theta)))


def _gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur per channel, kernel radius ceil(3 sigma), reflect padding."""
    c = img.shape[0]
    radius = max(1, math.ceil(3 * sigma))
    t = torch.arange(-radius, radius + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    x = img.unsqueeze(0)                                                   # 1 x C x H x W
    x = F.pad(x, (radius, radius, 0, 0), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = F.pad(x, (0, 0, radius, radius), mode="reflect")
    x = F.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x[0]
