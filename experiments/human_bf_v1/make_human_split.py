"""Make the fixed train / val / test split of the human brightfield images (9 / 3 / 3).

Images are split as WHOLE images (no crops), so no part of a test image can leak into training.
All 15 annotated human images are differentiated ("Positiv"), so there is no control image and
no name rule to stratify on. Instead the split is stratified by fat share (the share of the
image covered by annotated cells, read from the masks):

    stratum      rule                                  train  val  test
    low_fat      the 5 images with the lowest share      3     1     1
    mid_fat      the next 5                              3     1     1
    high_fat     the 5 images with the highest share     3     1     1
                                                 total   9     3     3

Within a stratum the images are assigned at random with a fixed seed (not hand-picked), so each
subset gets a mix of low and high fat share. "val" = development check set. "test" = use ONCE,
at the end. No result on the human images existed when this was written.

The JSON has the same layout as splits/porcine_bf_v1.json, so split_io.load_split() in
experiments/cpdino_vitb_finetune_v1/scripts reads it and re-checks the fingerprint.

The script stops if the folder does not hold exactly 15 images, each with one mask.
By default it only PRINTS the split. Add --write to save it (an existing file is never overwritten).

Usage (needs numpy, tifffile, scikit-image: use the cellpose-env):
    uv run --project cellpose-env python experiments/human_bf_v1/make_human_split.py \
        --group-dir "<data>/Training_human_bf"
    ... --write --out splits/human_bf_v1.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from split_io import find_gt, load_labels  # noqa: E402  (shared helpers: same mask reader as the scorer)

SPLIT_NAME = "human_bf_v1"
N_IMAGES = 15
IMAGE_EXTS = (".png", ".tif", ".tiff", ".jpg", ".jpeg")
# stratum -> (train, val, test); strata are filled in this order, lowest fat share first
PLAN = {"low_fat": (3, 1, 1), "mid_fat": (3, 1, 1), "high_fat": (3, 1, 1)}


def find_images(group_dir: Path) -> list[str]:
    """Names (without '_image' and extension) of all '<name>_image.<ext>' files, sorted."""
    names = sorted(p.stem[: -len("_image")] for p in group_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.stem.endswith("_image"))
    if len(names) != len(set(names)):
        raise SystemExit("Two image files share one name (different extensions?). Fix the folder first.")
    return names


def fat_share_pct(group_dir: Path, name: str) -> float:
    """Percent of the image covered by annotated cells."""
    labels = load_labels(find_gt(group_dir, name))
    return round(100.0 * float((labels > 0).mean()), 3)


def make_split(shares: dict[str, float], seed: int):
    """Return {split: [names]} and {stratum: {split: [names]}}."""
    per = sum(PLAN["low_fat"])
    if len(shares) != per * len(PLAN):
        raise SystemExit(f"Found {len(shares)} images, expected {per * len(PLAN)}. "
                         "The folder changed: check it before splitting.")
    order = sorted(shares, key=lambda n: (shares[n], n))     # name breaks ties -> reproducible
    rng = random.Random(seed)
    split = {"train": [], "val": [], "test": []}
    detail: dict[str, dict[str, list[str]]] = {}
    for i, (s, (n_tr, n_va, n_te)) in enumerate(PLAN.items()):
        members = order[i * per:(i + 1) * per]
        rng.shuffle(members)
        parts = {"train": members[:n_tr], "val": members[n_tr:n_tr + n_va], "test": members[n_tr + n_va:]}
        detail[s] = {k: sorted(v) for k, v in parts.items()}
        for k, v in parts.items():
            split[k] += v
    return {k: sorted(v) for k, v in split.items()}, detail


def fingerprint(split: dict[str, list[str]]) -> str:
    """Same definition as make_split.py / split_io.py."""
    return hashlib.sha256(json.dumps(split, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-dir", type=Path, required=True, help="folder with the *_image.* and *_instances.* files")
    p.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    p.add_argument("--write", action="store_true", help="save the split as JSON (default: only print)")
    p.add_argument("--out", type=Path, default=None, help=f"JSON path (default: ./{SPLIT_NAME}.json)")
    a = p.parse_args(argv)

    if not a.group_dir.is_dir():
        raise SystemExit(f"Not a folder: {a.group_dir}")
    names = find_images(a.group_dir)
    if len(names) != N_IMAGES:
        raise SystemExit(f"Found {len(names)} images in {a.group_dir}, expected {N_IMAGES}.")
    shares = {n: fat_share_pct(a.group_dir, n) for n in names}   # stops if a mask is missing or not 2D
    split, detail = make_split(shares, a.seed)

    print(f"split {SPLIT_NAME} | {len(names)} images | seed {a.seed} | fingerprint {fingerprint(split)}")
    for s, parts in detail.items():
        vals = [shares[n] for k in parts for n in parts[k]]
        print(f"\n[{s}]  fat share {min(vals):.1f} to {max(vals):.1f} %")
        for k in ("train", "val", "test"):
            print(f"  {k:<5} ({len(parts[k])}): " + ", ".join(f"{n.split('Training ')[-1]} ({shares[n]:.1f} %)" for n in parts[k]))
    print("\ntotals: " + ", ".join(f"{k} {len(v)}" for k, v in split.items()))
    for k, v in split.items():
        print(f"  {k:<5} mean fat share {sum(shares[n] for n in v) / len(v):.1f} %")

    if not a.write:
        print("\n(not saved; add --write to save the JSON)")
        return 0
    out = a.out or Path.cwd() / f"{SPLIT_NAME}.json"
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting.")
    out.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "name": SPLIT_NAME, "seed": a.seed, "fingerprint": fingerprint(split),
        "group_dir_name": a.group_dir.name, "n_images": len(names),
        "plan": {s: dict(zip(("train", "val", "test"), c)) for s, c in PLAN.items()},
        "splits": split, "strata": detail, "fat_share_pct": shares,
        "note": "Whole-image split by fat-share tercile. val = development check set; test = use once at the end.",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "script": Path(__file__).name,
    }
    out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nsaved to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
