"""Evaluate a human 5-fold run: choose prediction settings on each fold's CHECK images, then score the HELD-OUT images.

Per fold (weights from finetune_human.py --score-test, one run folder per fold under --runs-root/fold<k>/):
  1. predict the 3 check (val) images with every setting of the grid below
  2. choose the setting with the lowest mean |fat-share error| on the check images (ties: closest to default)
  3. predict the 3 held-out images ONCE with the default (cellprob 0.0, flow 0.4) and with the chosen setting
The held-out images are never used to choose anything.

Grid, fixed before any k-fold result: cellprob in {-1, -0.5, 0} x flow in {0.4, 0.6, 0.8}.

Decision rule (proposed, fixed before the result; to be agreed with the team): the tuned setting is accepted only if,
over all held-out images pooled, mean |fat-share error| is >= 0.2 pp better than the default, it is better in at
least 4 of 5 folds (fold mean), mean Dice is not worse and mean F1@0.5 is not worse by more than 0.02.
Otherwise the default setting is kept.

Outputs in --out: folds.csv (per fold: chosen setting, check-image error), heldout_per_image.csv, summary.json.
Numbers go to W&B (project cellfoundry) unless --no-wandb. No images are written or uploaded.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from finetune_human import score_image  # noqa: E402  (same metrics as the training script)
from split_io import load_cellpose, load_split  # noqa: E402

GRID = [(cp, fl) for cp in (-1.0, -0.5, 0.0) for fl in (0.4, 0.6, 0.8)]
DEFAULT = (0.0, 0.4)


def score_with(model, group_dir, name, cp, fl) -> dict:
    import finetune_human as fh
    fh.FLOW_THRESHOLD, fh.CELLPROB_THRESHOLD = fl, cp          # score_image reads these module settings
    return score_image(model, group_dir, name)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True, help="folder with human_bf_kfold<k>_v1_f<i>.json")
    p.add_argument("--runs-root", type=Path, required=True, help="folder with fold0/, fold1/, ... (each holds one run)")
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)

    files = sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json"))
    if not files:
        raise SystemExit(f"No fold files in {a.splits_dir}")
    a.out.mkdir(parents=True, exist_ok=False)
    fold_rows, held_rows = [], []
    for f in files:
        rec = load_split(f)
        k = rec["fold"]
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected exactly one weights file under {a.runs_root}/fold{k}, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)
        val_scores = {}
        for cp, fl in GRID:
            rows = [score_with(model, a.group_dir, n, cp, fl) for n in rec["splits"]["val"]]
            val_scores[(cp, fl)] = float(np.mean([r["fat_pct_abs_error"] for r in rows]))
        best = min(GRID, key=lambda s: (round(val_scores[s], 6), abs(s[0] - DEFAULT[0]) + abs(s[1] - DEFAULT[1])))
        fold_rows.append({"fold": k, "chosen_cellprob": best[0], "chosen_flow": best[1],
                          "val_abs_err_default": round(val_scores[DEFAULT], 3), "val_abs_err_chosen": round(val_scores[best], 3)})
        for tag, (cp, fl) in (("default", DEFAULT), ("tuned", best)):
            for n in rec["splits"]["test"]:
                r = score_with(model, a.group_dir, n, cp, fl)
                held_rows.append({"fold": k, "setting": tag, "cellprob": cp, "flow": fl, **r})
        print(f"fold {k}: chosen cellprob {best[0]}, flow {best[1]} | check |err| {val_scores[DEFAULT]:.2f} -> {val_scores[best]:.2f}", flush=True)
        del model

    for name, rows in (("folds.csv", fold_rows), ("heldout_per_image.csv", held_rows)):
        with (a.out / name).open("w", newline="", encoding="utf-8") as fh_:
            w = csv.DictWriter(fh_, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def pooled(tag, key):
        return float(np.mean([r[key] for r in held_rows if r["setting"] == tag]))
    def fold_mean(tag, k, key="fat_pct_abs_error"):
        return float(np.mean([r[key] for r in held_rows if r["setting"] == tag and r["fold"] == k]))
    ks = sorted({r["fold"] for r in held_rows})
    s = {tag: {"abs_err": pooled(tag, "fat_pct_abs_error"), "signed_err": pooled(tag, "fat_pct_error"),
               "dice": pooled(tag, "fg_dice"), "F1@0.5": pooled(tag, "F1_50")} for tag in ("default", "tuned")}
    better_folds = sum(fold_mean("tuned", k) < fold_mean("default", k) for k in ks)
    gain = s["default"]["abs_err"] - s["tuned"]["abs_err"]
    accept = (gain >= 0.2 and better_folds >= max(1, round(0.8 * len(ks))) and s["tuned"]["dice"] >= s["default"]["dice"]
              and s["default"]["F1@0.5"] - s["tuned"]["F1@0.5"] <= 0.02)
    summary = {"pooled": s, "gain_pp": round(gain, 3), "folds_better": f"{better_folds}/{len(ks)}", "tuned_setting_accepted": bool(accept),
               "chosen_per_fold": [(r["fold"], r["chosen_cellprob"], r["chosen_flow"]) for r in fold_rows],
               "grid": GRID, "n_heldout_images": len({(r["fold"], r["image"]) for r in held_rows})}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_eval", group="human_bf_v1", job_type="kfold-eval",
                         tags=["human", "bf", "cpdino-vitb", "kfold"], config={"grid": GRID, "default": DEFAULT, "held_out_only_for_scoring": True})
        for tag in ("default", "tuned"):
            for k, v in s[tag].items():
                run.summary[f"heldout_pooled/{tag}/{k}"] = v
        run.summary["gain_pp"] = gain; run.summary["tuned_setting_accepted"] = bool(accept)
        wandb.log({"folds": wandb.Table(columns=list(fold_rows[0]), data=[list(r.values()) for r in fold_rows]),
                   "heldout_per_image": wandb.Table(columns=list(held_rows[0]), data=[list(r.values()) for r in held_rows])})
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
