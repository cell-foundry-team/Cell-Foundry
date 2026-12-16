"""Demo: image(s) in -> fat share (percentage of the image covered by predicted cells) and an outline picture.

    cellpose-env/.venv/bin/python experiments/human_bf_v1/fat_percent.py --weights <model file> --out <folder> image1.tiff [image2 ...]

Setting: cellprob 0, flow 0.6, niter 2000 (chosen on the human brightfield data). With a ViT-B model fine-tuned on 9 human
brightfield images, the error on 15 held-out images was about 3 pp on average and up to 17 pp on one image with hazy areas.
That figure does NOT carry over to other cell types, microscopes or phase-contrast images. A research demo, not a measurement tool.
"""
from __future__ import annotations

import argparse, csv, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import load_cellpose  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="folder outside the repo (the pictures contain the input images)")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args(argv)
    out = a.out.resolve()
    if any(d.exists() and d.samefile(REPO) for d in [out, *out.parents]):
        raise SystemExit("--out is inside the repo; the pictures contain image data. Use a folder outside it.")
    missing = [str(f) for f in a.images if not f.is_file()]
    if missing:
        raise SystemExit(f"not found: {missing}")
    from PIL import Image, ImageDraw
    from skimage import io
    from skimage.segmentation import find_boundaries
    out.mkdir(parents=True, exist_ok=True)
    model = load_cellpose(str(a.weights), use_gpu=not a.cpu)
    rows = []
    for f in a.images:
        img = io.imread(f)
        img = np.stack([img] * 3, axis=-1) if img.ndim == 2 else img[..., :3]
        if img.dtype != np.uint8:
            lo, hi = np.percentile(img, (0.5, 99.5))
            img = (np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
        masks = model.eval(img, batch_size=1, normalize=True, flow_threshold=0.6, cellprob_threshold=0.0, niter=2000)[0]
        fat = 100 * float((masks > 0).mean())
        pic = img.copy(); pic[find_boundaries(masks, mode="inner")] = (255, 0, 0)
        p_ = Image.fromarray(pic); d = ImageDraw.Draw(p_); d.rectangle([0, 0, p_.width, 34], fill=(0, 0, 0))
        d.text((10, 7), f"{f.name}   fat share {fat:.1f} %   cells {int(masks.max())}", fill=(255, 255, 255), font_size=20)
        p_.save(out / f"{f.stem}_fat.png")
        rows.append({"image": f.name, "fat_share_pct": round(fat, 2), "cells": int(masks.max())})
        print(f"{f.name}: fat share {fat:.1f} %  ({int(masks.max())} cells)", flush=True)
    with (out / "fat_percent.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
