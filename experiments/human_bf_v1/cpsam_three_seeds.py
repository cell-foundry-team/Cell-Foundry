"""cpsam vs ViT-B on the 15 held-out human images, THREE seeds each (flow 0.6, niter 2000). Compares the mean of the per-seed
errors. Same bar as before: cpsam counts as better only if that mean is at least 0.5 pp lower AND the per-fold mean is lower in
at least 4 of 5 folds. This check was added AFTER seeing cpsam seed 0 (2.84 pp), which must be said when quoting it."""
from __future__ import annotations

import argparse, csv, datetime as dt, json, sys
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed1", type=Path, required=True)
    p.add_argument("--seed2", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-wandb", action="store_true")
    a = p.parse_args(argv)
    cps = {}
    for s, f in enumerate((RES / "kfold5_cpsam" / "heldout_per_image.csv", a.seed1, a.seed2)):
        for r in csv.DictReader(f.open()):
            cps[(s, r["image"])] = (int(r["fold"]), abs(float(r["err"])))
    vit = {}
    for r in csv.DictReader((RES / "kfold5_seed_average" / "heldout_per_image_per_seed.csv").open()):
        vit[(int(r["seed_index"]), r["image"])] = (int(r["fold"]), abs(float(r["fat_pct_pred"]) - float(r["fat_pct_true"])))
    if len(cps) != 45 or len(vit) != 45:
        raise SystemExit(f"expected 45 rows each, got cpsam {len(cps)} and ViT-B {len(vit)}")
    s = {}
    for name, d in (("cpsam", cps), ("vitb", vit)):
        per_seed = [float(np.mean([v[1] for (sd, _), v in d.items() if sd == k])) for k in range(3)]
        s[name] = {"per_seed": [round(x, 3) for x in per_seed], "mean": float(np.mean(per_seed)), "sd": float(np.std(per_seed)),
                   "per_fold": [float(np.mean([v[1] for v in d.values() if v[0] == f])) for f in range(5)]}
    s["folds_better"] = int(sum(c < v for c, v in zip(s["cpsam"]["per_fold"], s["vitb"]["per_fold"])))
    s["gain_pp"] = s["vitb"]["mean"] - s["cpsam"]["mean"]
    s["cpsam_better"] = bool(s["gain_pp"] >= 0.5 and s["folds_better"] >= 4)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    print(json.dumps(s, indent=2))
    if not a.no_wandb:
        import wandb
        run = wandb.init(project="cellfoundry", name=f"{dt.date.today()}_human_bf_cpsam_three_seeds", group="human_bf_v1", job_type="eval", tags=["human", "bf", "cpsam"])
        for k in ("cpsam", "vitb"):
            run.summary[f"{k}/mean"] = s[k]["mean"]; run.summary[f"{k}/sd"] = s[k]["sd"]
        run.summary["gain_pp"] = s["gain_pp"]; run.summary["folds_better"] = s["folds_better"]
        run.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
