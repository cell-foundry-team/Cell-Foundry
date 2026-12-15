"""Stage 1j / 1k: geometric extra augmentations whose flow targets must be recomputed.

Rotation, equal scaling and flips (Cellpose's random_rotate_and_resize) move the precomputed flow
arrows exactly. Elastic warps (1j) and shear / unequal x-y scaling (1k) do not: after them, a
cell's arrows no longer point along its own "heat" path to its centre. So for a crop that gets one
of these, this module

  1. replays EXACTLY the random draws of random_rotate_and_resize for that image (scale, angle,
     flip, translation; same order, same numpy global generator), so the crop sequence of the
     baseline is unchanged, and builds the same affine crop on a larger window
     (bsize + 2 * margin, same centre);
  2. applies the same affine to the image (bilinear) and to the INSTANCE MASK (nearest);
  3. deforms both (image bilinear, mask nearest) with the extra augmentation;
  4. recomputes the flow targets from the deformed mask with Cellpose's own
     dynamics.masks_to_flows_gpu (same function that made the original targets);
  5. cuts the central bsize x bsize crop. With margin >= the largest cell diameter, every cell
     visible in the central crop lies fully inside the window, so its recomputed centre is right.

A crop that does NOT get the augmentation (probability 1 - p) goes through Cellpose's own
random_rotate_and_resize, bit-identical to the baseline. The numpy global state after each image
is the same in both paths (checked in tests/test_geometric_cpu.py).

Cell probability target: mask > 0 of the deformed mask (Cellpose's own crop interpolates the
binary map bilinearly; the loss thresholds it at 0.5, so both are "inside a cell").
"""

from __future__ import annotations

import math

import fastremap
import numpy as np
import torch
import torch.nn.functional as tF

GEOMETRIC = {"elastic", "shear"}


def _replay_crop_params(img_shape, bsize: int, scale_range: float):
    """Draw scale, angle, flip, translations exactly as random_rotate_and_resize does (rescale = 1)."""
    yx = (bsize, bsize)
    scale = (1 - scale_range / 2) + scale_range * np.random.rand()
    scale *= 1.0 / 1.0                                   # rescale = 1 in our loop
    angle = np.float32(360 * np.random.rand() - 180)
    Ly, Lx = img_shape[-2:]
    dyx = np.maximum(0, np.array([Ly * scale - yx[0], Lx * scale - yx[1]])).astype("float32")
    flip = np.random.rand() > 0.5
    translations = list(dyx * np.random.rand(2).astype("float32") * 1 - dyx * 0.5)
    return scale, angle, flip, translations


def _affine_window(img, mask, scale, angle, flip, translations, out: int, device):
    """Cellpose's affine crop on an out x out window (same centre as the bsize crop)."""
    from torchvision.transforms import functional as F
    from torchvision.transforms import _functional_tensor as F_t

    Ly, Lx = img.shape[-2:]
    matrix = F._get_inverse_affine_matrix(np.zeros(2, "float32"), angle, translations, scale,
                                          np.zeros(2, "float32"))
    theta = torch.tensor(matrix, device=device).reshape(1, 2, 3)
    grid = F_t._gen_affine_grid(theta, w=Lx, h=Ly, ow=out, oh=out)
    im = torch.from_numpy(img).unsqueeze(0).to(device)
    m = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    if flip:
        im, m = F_t.hflip(im), F_t.hflip(m)
    im = F_t._apply_grid_transform(im, grid, "bilinear", fill=0)[0]
    m = F_t._apply_grid_transform(m, grid, "nearest", fill=0)[0, 0]
    return im, m


def _sampling_grid(name: str, params: dict, size: int, rng: np.random.Generator, device):
    """Grid (1 x size x size x 2, normalised) for the extra deformation, and the drawn values."""
    c = (size - 1) / 2
    ys, xs = torch.meshgrid(torch.arange(size, device=device, dtype=torch.float32),
                            torch.arange(size, device=device, dtype=torch.float32), indexing="ij")
    if name == "elastic":
        z = torch.from_numpy(rng.standard_normal((2, size, size), dtype=np.float32)).to(device)
        d = _blur(z, params["sigma"])
        d = d * (params["max_disp"] / d.abs().amax().clamp_min(1e-12))
        sx, sy = xs + d[1], ys + d[0]
        info = {"max_disp": float(d.abs().amax())}
    elif name == "shear":
        k = rng.uniform(-params["shear"], params["shear"])
        r = rng.uniform(1 - params["aniso"], 1 + params["aniso"])            # y/x scale ratio
        ax, ay = 1 / math.sqrt(r), math.sqrt(r)                              # area kept
        u, v = xs - c, ys - c
        sx, sy = c + ax * u + k * v, c + ay * v
        info = {"shear": float(k), "ratio": float(r)}
    else:
        raise ValueError(name)
    grid = torch.stack(((2 * sx + 1) / size - 1, (2 * sy + 1) / size - 1), dim=-1).unsqueeze(0)
    return grid, info


def _blur(z: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of each channel of a C x H x W tensor (reflect padding)."""
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=z.device, dtype=z.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    c = z.shape[0]
    x = tF.pad(z.unsqueeze(0), (r, r, 0, 0), mode="reflect")
    x = tF.conv2d(x, k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    x = tF.pad(x, (0, 0, r, r), mode="reflect")
    x = tF.conv2d(x, k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)
    return x[0]


def deformed_crop(img, mask, bsize: int, scale_range: float, name: str, params: dict,
                  rng: np.random.Generator, device, zero_deform: bool = False):
    """One training crop with the geometric extra augmentation applied (numpy global draws replayed).

    Returns image (C x bsize x bsize) and label (3 x bsize x bsize: cellprob, flowY, flowX).
    zero_deform=True skips step 3 (test only: must reproduce Cellpose's crop).
    """
    from cellpose.dynamics import masks_to_flows_gpu

    m = int(params["margin"])
    out = bsize + 2 * m
    scale, angle, flip, tr = _replay_crop_params(img.shape, bsize, scale_range)
    im, mk = _affine_window(img, mask, scale, angle, flip, tr, out, device)
    grid, info = _sampling_grid(name, params, out, rng, device)          # drawn even if zero_deform
    if not zero_deform:
        im = tF.grid_sample(im.unsqueeze(0), grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)[0]
        mk = tF.grid_sample(mk[None, None], grid, mode="nearest", padding_mode="zeros",
                            align_corners=False)[0, 0]
    mk_np = fastremap.renumber(mk.round().to(torch.int64).cpu().numpy(), in_place=True)[0]
    flows = masks_to_flows_gpu(mk_np.astype(int), device=device)[0]       # 2 x out x out, unit length
    lbl = torch.cat((torch.from_numpy((mk_np > 0).astype(np.float32))[None],
                     torch.from_numpy(np.asarray(flows, dtype=np.float32))), dim=0).to(device)
    s = slice(m, m + bsize)
    return im[:, s, s], lbl[:, s, s], info


def geometric_batch(extra, imgs, lbls, masks, cfg: dict, device, rng: np.random.Generator):
    """Batch version: per image, Cellpose's own crop (not applied) or deformed_crop (applied)."""
    from cellpose.transforms import random_rotate_and_resize

    bsize, sr = cfg["train"]["bsize"], cfg["augment"]["scale_range"]
    xs, ls = [], []
    for img, lbl, mask in zip(imgs, lbls, masks):
        apply = extra.draw_apply(rng)
        if apply:
            x, l, _ = deformed_crop(img, mask, bsize, sr, extra.name, extra.params, rng, device)
        else:
            x, l = random_rotate_and_resize([img], lbls=[lbl], rescale=np.ones(1, "float32"),
                                            bsize=bsize, scale_range=sr, device=device)[:2]
            x, l = x[0], l[0]
        xs.append(x)
        ls.append(l)
    return torch.stack(xs), torch.stack(ls)
