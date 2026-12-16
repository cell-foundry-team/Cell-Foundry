"""Human PHASE-CONTRAST: copy the single-channel images as 3-channel PNGs (outside the repo) and make 4 folds.

The three Incucyte frames are one well at three time points, so they are always held out TOGETHER (fold 0). The VID3860 wells
are spread over folds 1-3 by fat share. VID3860_B6 is left out: its instance file has 18 layers, not one label image.
Layout per fold: test = held out; val = next fold's test (added to training with --train-on-check); train = the rest.

    ... make_human_ph_folds.py --source <data>/Training_human_ph --rgb-dir <outside repo>/Training_human_ph_rgb --out-dir splits/human_ph_kfold4_v1
"""
from __future__ import annotations

import argparse, datetime as dt, json, shutil, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from make_human_kfold import fingerprint  # noqa: E402
from split_io import find_gt, find_image, load_labels  # noqa: E402

LEFT_OUT = "VID3860_B6_2_19d12h00m"


def main(argv=None) -> int:
    from skimage import io
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("--source", "--rgb-dir", "--out-dir"):
        p.add_argument(x, type=Path, required=True)
    a = p.parse_args(argv)
    names = sorted(f.name[: -len("_image.tif")] for f in a.source.glob("*_image.tif"))
    names = [n for n in names if n != LEFT_OUT]
    a.rgb_dir.mkdir(parents=True, exist_ok=False)
    a.out_dir.mkdir(parents=True, exist_ok=False)
    shares = {}
    for n in names:
        im = io.imread(find_image(a.source, n))
        if im.ndim != 2:
            raise SystemExit(f"{n}: expected a single-channel image, got {im.shape}")
        io.imsave(a.rgb_dir / f"{n}_image.png", np.stack([im] * 3, axis=-1), check_contrast=False)
        gt = find_gt(a.source, n)
        shutil.copy2(gt, a.rgb_dir / gt.name)
        shares[n] = round(100 * float((load_labels(gt) > 0).mean()), 3)
    inc = [n for n in names if "Incucyte" in n]
    vid = sorted((n for n in names if n not in inc), key=lambda n: shares[n])
    if len(inc) != 3 or len(vid) != 7:
        raise SystemExit(f"expected 3 Incucyte and 7 VID3860 images, got {len(inc)} and {len(vid)}")
    tests = [inc, [vid[0], vid[3], vid[6]], [vid[1], vid[4]], [vid[2], vid[5]]]
    for k, test in enumerate(tests):
        val = tests[(k + 1) % 4]
        splits = {"train": sorted(set(names) - set(test) - set(val)), "val": sorted(val), "test": sorted(test)}
        rec = {"name": f"human_ph_kfold4_v1_f{k}", "seed": 0, "fingerprint": fingerprint(splits), "fold": k, "n_folds": 4,
               "group_dir_name": a.rgb_dir.name, "n_images": len(names), "splits": splits,
               "fat_share_pct": shares, "left_out": [LEFT_OUT], "created": dt.datetime.now().isoformat(timespec="seconds"),
               "script": Path(__file__).name}
        (a.out_dir / f"human_ph_kfold4_v1_f{k}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        print(f"fold {k}: test {[(n[-22:], shares[n]) for n in test]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
