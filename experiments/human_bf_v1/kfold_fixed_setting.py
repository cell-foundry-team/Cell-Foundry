"""Score the 5-fold HELD-OUT images with ONE fixed prediction setting (same weights as kfold_eval.py).

POST-HOC: the setting is named after the first 5-fold result was seen, so this is a follow-up question, not a pre-set test.
The default-setting rows are read from the earlier heldout_per_image.csv (same weights, same images).

    cellpose-env/.venv/bin/python experiments/human_bf_v1/kfold_fixed_setting.py --splits-dir splits/human_bf_kfold5_v1 \
        --runs-root <runs> --group-dir <data>/Training_human_bf --earlier <runs>/eval/heldout_per_image.csv \
        --cellprob 0 --flow 0.6 --out <dir>
Numbers go to W&B (project cellfoundry) unless --no-wandb. No images are written or uploaded.
"""
from __future__ import annotations

import argparse, csv, datetime as dt, glob, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpdino_vitb_finetune_v1" / "scripts"))
from kfold_eval import score_with  # noqa: E402
from split_io import load_cellpose, load_split  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--splits-dir", type=Path, required=True)
    p.add_argument("--runs-root", type=Path, required=True)
    p.add_argument("--group-dir", type=Path, required=True)
    p.add_argument("--earlier", type=Path, required=True, help="heldout_per_image.csv from kfold_eval.py")
    p.add_argument("--cellprob", type=float, required=True)
    p.add_argument("--flow", type=float, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for f in sorted(a.splits_dir.glob("human_bf_kfold*_v1_f*.json")):
        rec = load_split(f); k = rec["fold"]
        wp = glob.glob(str(a.runs_root / f"fold{k}" / "*" / "models" / "*"))
        if len(wp) != 1:
            raise SystemExit(f"fold {k}: expected one weights file, found {len(wp)}")
        model = load_cellpose(wp[0], use_gpu=True)
        for n in rec["splits"]["test"]:
            rows.append({"fold": k, "setting": "fixed", "cellprob": a.cellprob, "flow": a.flow, **score_with(model, a.group_dir, n, a.cellprob, a.flow)})
        print(f"fold {k} done", flush=True)
        del model
    with (a.out / "heldout_per_image.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    old = [r for r in csv.DictReader(a.earlier.open()) if r["setting"] == "default"]
    def m(rs, key): return float(np.mean([float(r[key]) for r in rs]))
    keys = {"abs_err": "fat_pct_abs_error", "signed_err": "fat_pct_error", "dice": "fg_dice", "F1@0.5": "F1_50", "n_pred": "n_pred"}
    s = {"default": {k: m(old, v) for k, v in keys.items()}, "fixed": {k: m(rows, v) for k, v in keys.items()}}
    ks = sorted({r["fold"] for r in rows})
    s["folds_better"] = sum(m([r for r in rows if r["fold"] == k], "fat_pct_abs_error") < m([r for r in old if int(r["fold"]) == k], "fat_pct_abs_error") for k in ks)
    s["setting"] = {"cellprob": a.cellprob, "flow": a.flow}; s["post_hoc"] = True
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_kfold_fixed_cp{a.cellprob}_flow{a.flow}", group="human_bf_v1",
                         job_type="kfold-fixed-setting", tags=["human", "bf", "cpdino-vitb", "kfold", "post-hoc"], config=s["setting"])
        for tag in ("default", "fixed"):
            for k, v in s[tag].items():
                run.summary[f"heldout_pooled/{tag}/{k}"] = v
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
