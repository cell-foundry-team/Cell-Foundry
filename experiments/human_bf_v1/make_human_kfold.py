"""Make a 5-fold split of the 15 annotated human brightfield images (whole images).

Every image is HELD OUT exactly once. In each fold:

    held-out ("test")   3 images, one from each fat-share group (low / mid / high)
    check ("val")       the held-out images of the NEXT fold (one per group): used ONLY to choose
                        prediction settings; never in this fold's train or held-out set
    train               the remaining 9, three per group (as many as the 9 / 3 / 3 split)

Groups = the 15 images sorted by fat share (share of the image covered by annotated cells, read from the
masks) and cut into three groups of five. Assignment within a group is random with a fixed seed.

Each fold is a JSON with the same layout as splits/human_bf_v1.json (name human_bf_kfold5_v1_f<k>), so
split_io.load_split reads it. A fold's file is named *_kfold*: finetune_human.py scores the held-out
images only for such files.

NOTE: this uses ALL 15 images, including the 3 images that human_bf_v1 keeps as its test set
(Positiv 17, 8, 11). No result had been produced on them when this was written. After a 5-fold there is
no untouched human test set left. Use --exclude-test-of <human_bf_v1.json> to run a 4-fold over the
12 other images instead (3 held-out, 9 train per fold, nothing from the human_bf_v1 test set).

By default it only PRINTS. Add --write --out-dir <dir> to save the files (existing files are never overwritten).

    uv run --project cellpose-env python experiments/human_bf_v1/make_human_kfold.py \
        --group-dir "<data>/Training_human_bf" [--write --out-dir splits/human_bf_kfold5_v1]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_human_split import N_IMAGES, fat_share_pct, find_images  # noqa: E402


def fingerprint(split: dict[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps(split, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def make_folds(shares: dict[str, float], seed: int) -> list[dict[str, list[str]]]:
    """One {train, val, test} dict per fold. Needs a multiple of 3 images, at least 12."""
    n = len(shares)
    if n % 3 or n < 12:
        raise SystemExit(f"{n} images: need a multiple of 3 and at least 12.")
    k, per = n // 3, n // 3
    order = sorted(shares, key=lambda x: (shares[x], x))
    groups = [order[i * per:(i + 1) * per] for i in range(3)]          # low, mid, high
    rng = random.Random(seed)
    for g in groups:
        rng.shuffle(g)
    held_out = [[g[f] for g in groups] for f in range(k)]             # one low, one mid, one high per fold
    folds = []
    for f in range(k):
        test = held_out[f]
        val = held_out[(f + 1) % k]                                    # the next fold's held-out images
        train = [x for x in order if x not in test and x not in val]
        folds.append({"train": sorted(train), "val": sorted(val), "test": sorted(test)})
    # each image held out once; no image twice inside a fold
    held = [x for fo in folds for x in fo["test"]]
    assert sorted(held) == sorted(shares), "every image must be held out exactly once"
    for fo in folds:
        allx = fo["train"] + fo["val"] + fo["test"]
        assert len(allx) == len(set(allx)), "an image appears twice in one fold"
    return folds


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-test-of", type=Path, default=None,
                   help="a split JSON (human_bf_v1.json): leave its test images out and run a 4-fold on the rest")
    p.add_argument("--write", action="store_true")
    p.add_argument("--out-dir", type=Path, default=None)
    a = p.parse_args(argv)

    names = find_images(a.group_dir)
    if len(names) != N_IMAGES:
        raise SystemExit(f"Found {len(names)} images, expected {N_IMAGES}.")
    excluded: list[str] = []
    if a.exclude_test_of:
        excluded = json.loads(a.exclude_test_of.read_text(encoding="utf-8"))["splits"]["test"]
        names = [n for n in names if n not in excluded]
    shares = {n: fat_share_pct(a.group_dir, n) for n in names}
    folds = make_folds(shares, a.seed)
    k = len(folds)
    base = f"human_bf_kfold{k}_v1"

    print(f"{base} | {len(names)} images | seed {a.seed} | {k} folds"
          + (f" | excluded (human_bf_v1 test): {', '.join(x.split('Training ')[-1] for x in excluded)}" if excluded else
             " | uses ALL images, including the human_bf_v1 test images"))
    for f, fo in enumerate(folds):
        print(f"\nfold {f}  fingerprint {fingerprint(fo)}")
        for s in ("train", "val", "test"):
            print(f"  {s:<5} ({len(fo[s])}): " + ", ".join(f"{x.split('Training ')[-1]} ({shares[x]:.0f}%)" for x in fo[s]))
        print(f"  mean fat share  train {sum(shares[x] for x in fo['train']) / len(fo['train']):.1f}  "
              f"val {sum(shares[x] for x in fo['val']) / 3:.1f}  held-out {sum(shares[x] for x in fo['test']) / 3:.1f}")
    if not a.write:
        print("\n(not saved; add --write --out-dir <dir>)")
        return 0
    if a.out_dir is None:
        raise SystemExit("--write needs --out-dir")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f, fo in enumerate(folds):
        out = a.out_dir / f"{base}_f{f}.json"
        if out.exists():
            raise SystemExit(f"{out} already exists; not overwriting.")
        rec = {"name": f"{base}_f{f}", "seed": a.seed, "fingerprint": fingerprint(fo),
               "group_dir_name": a.group_dir.name, "n_images": len(names), "fold": f, "n_folds": k,
               "splits": fo, "fat_share_pct": {x: shares[x] for s in fo.values() for x in s},
               "excluded_test_of_human_bf_v1": [x for x in excluded],
               "note": "val = used only to choose prediction settings; test = the held-out images of this fold.",
               "created": dt.datetime.now().isoformat(timespec="seconds"), "script": Path(__file__).name}
        out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"\nsaved {k} files to {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
