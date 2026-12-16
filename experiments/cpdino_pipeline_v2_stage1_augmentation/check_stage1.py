"""Stage 1 decision: apply the single-seed decision rule to ONE scorer output.

Input: per_image.csv from ONE score_masks_v2.py run that scored the baseline, the baseline rerun and
all variants together, so every model is scored by exactly the same code.

Rule (fixed 13 Dec 2026 before any Stage 1 result; README "Decision rule"), per variant vs baseline,
seed 0, on the check images:
    d = baseline mean |fat % error| - variant mean |fat % error|  over the differentiated images
        (positive = variant better)
    safeguards: control |fat % error| not worse by > 0.2 pp; mean Dice over the differentiated images
                not lower by > 0.01 and mean F1@0.7 not lower by > 0.025 (noise tolerances, fixed
                13 Dec before any Stage 1 score: about 2 SD of a single-run difference, from the
                Stage 0 seeds: Dice SD 0.0032, F1@0.7 SD 0.0087, x sqrt(2) x 2. A 1-SD tolerance
                was tried first and rejected: Stage 0 seeds 1 and 2 would already fail it against
                seed 0, i.e. pure seed noise would reject a variant)
    ACCEPT      d >= 0.4 and all safeguards hold
    BORDERLINE  0.2 <= d < 0.4 and all safeguards hold  -> train seeds 1 and 2, apply the 3-seed rule
    REJECT      otherwise
Means are computed here from the per-image values (3 decimals), not from summary.csv (2 decimals).

Same-seed noise: |rerun - baseline| in mean |fat % error| is printed. It is a measurement, not a
decision; a gap >= 0.2 pp (half the accept threshold) is flagged for discussion before any verdict
is used (plan doc 5.3).

Usage (PowerShell):
    uv run --project "<repo>\\cellpose-env" python check_stage1.py --per-image "<rescore run>\\per_image.csv" `
        --baseline cpdino-vitb-v2-stage0-s0 --rerun cpdino-vitb-v2-stage0rerun-s0 `
        --variant-prefix cpdino-vitb-v2-stage1 [--out "<rescore run>\\stage1_decisions.csv"]
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

ACCEPT, BORDER, CONTROL_TOL = 0.4, 0.2, 0.2
DICE_TOL, F1_TOL = 0.01, 0.025
NOISE_FLAG = 0.2
N_DIFF, N_CTRL = 3, 1          # check images: 3 differentiated + 1 control


def load(per_image: Path) -> dict[str, dict]:
    """model -> {'diff': [rows], 'ctrl': [rows]} from per_image.csv."""
    out: dict[str, dict] = {}
    with per_image.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = out.setdefault(r["model"], {"differentiated": [], "control": []})
            if r["condition"] not in m:
                raise SystemExit(f"unknown condition {r['condition']!r} for {r['model']}")
            m[r["condition"]].append(r)
    return out


def stats(model: str, rows: dict) -> dict:
    d, c = rows["differentiated"], rows["control"]
    if len(d) != N_DIFF or len(c) != N_CTRL:
        raise SystemExit(f"{model}: expected {N_DIFF} differentiated + {N_CTRL} control images, "
                         f"found {len(d)} + {len(c)}")
    mean = lambda key: st.mean(float(r[key]) for r in d)
    return {"abs": mean("fat_pct_abs_error"), "signed": mean("fat_pct_error"), "dice": mean("fg_dice"),
            "f1_07": mean("F1@0.7"), "ctrl_abs": float(c[0]["fat_pct_abs_error"]),
            "images": sorted(r["image"] for r in d + c)}


def verdict(base: dict, var: dict) -> tuple[str, float, list[str]]:
    d = round(base["abs"] - var["abs"], 6)          # rounded: 0.4 must count as 0.4, not 0.39999...
    fails = []
    if var["ctrl_abs"] - base["ctrl_abs"] > CONTROL_TOL:
        fails.append(f"control worse by {var['ctrl_abs'] - base['ctrl_abs']:.3f} pp (> {CONTROL_TOL})")
    if round(base["dice"] - var["dice"], 6) > DICE_TOL:
        fails.append(f"Dice lower by {base['dice'] - var['dice']:.4f} (> {DICE_TOL})")
    if round(base["f1_07"] - var["f1_07"], 6) > F1_TOL:
        fails.append(f"F1@0.7 lower by {base['f1_07'] - var['f1_07']:.4f} (> {F1_TOL})")
    if d >= ACCEPT and not fails:
        return "ACCEPT", d, fails
    if d >= BORDER and not fails:
        return "BORDERLINE", d, fails
    return "REJECT", d, fails


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per-image", type=Path, required=True, help="per_image.csv of ONE scorer run")
    p.add_argument("--baseline", required=True, help="baseline model label")
    p.add_argument("--rerun", default=None, help="baseline rerun label (same settings and seed)")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--variant-prefix", help="all models whose label starts with this")
    g.add_argument("--variants", nargs="+", help="exact variant labels")
    p.add_argument("--out", type=Path, default=None, help="optional CSV with one row per variant")
    a = p.parse_args(argv)

    data = load(a.per_image)
    need = [a.baseline] + ([a.rerun] if a.rerun else [])
    variants = a.variants or sorted(m for m in data if m.startswith(a.variant_prefix) and m not in need)
    missing = [m for m in need + variants if m not in data]
    if missing or not variants:
        raise SystemExit(f"not in {a.per_image.name}: {missing or 'no variants'}; models there: {sorted(data)}")
    s = {m: stats(m, data[m]) for m in need + variants}
    for m in need + variants:
        if s[m]["images"] != s[a.baseline]["images"]:
            raise SystemExit(f"{m}: scored images differ from the baseline's")

    b = s[a.baseline]
    print(f"scorer output: {a.per_image}")
    print(f"baseline {a.baseline}: mean |fat % err| {b['abs']:.3f} pp (signed {b['signed']:+.3f}), "
          f"control {b['ctrl_abs']:.3f}, Dice {b['dice']:.4f}, F1@0.7 {b['f1_07']:.4f}")
    noise = None
    if a.rerun:
        r = s[a.rerun]
        noise = abs(r["abs"] - b["abs"])
        flag = "  <-- FLAG: >= 0.2 pp, discuss the thresholds before using any verdict" if noise >= NOISE_FLAG else ""
        print(f"rerun    {a.rerun}: mean |fat % err| {r['abs']:.3f} pp -> same-seed gap {noise:.3f} pp{flag}")
        print(f"         (rerun: control {r['ctrl_abs']:.3f}, Dice {r['dice']:.4f}, F1@0.7 {r['f1_07']:.4f})")

    print(f"\n{'variant':45s} {'|err|':>7s} {'gain':>7s} {'ctrl':>6s} {'Dice':>7s} {'F1@0.7':>7s}  verdict")
    rows = []
    for m in variants:
        v = s[m]
        res, d, fails = verdict(b, v)
        print(f"{m:45s} {v['abs']:7.3f} {d:+7.3f} {v['ctrl_abs']:6.3f} {v['dice']:7.4f} {v['f1_07']:7.4f}  {res}"
              + (f"  ({'; '.join(fails)})" if fails else ""))
        rows.append({"variant": m, "abs_err": round(v["abs"], 4), "signed_err": round(v["signed"], 4),
                     "gain_pp": round(d, 4), "control_abs_err": round(v["ctrl_abs"], 4),
                     "dice": round(v["dice"], 4), "f1_07": round(v["f1_07"], 4), "verdict": res,
                     "failed_safeguards": "; ".join(fails), "baseline": a.baseline,
                     "baseline_abs_err": round(b["abs"], 4),
                     "same_seed_gap_pp": None if noise is None else round(noise, 4)})
    print(f"\ngain = baseline |err| - variant |err| (positive = better). ACCEPT >= {ACCEPT} pp, "
          f"BORDERLINE {BORDER}-{ACCEPT} pp (-> seeds 1, 2), else REJECT; safeguards: control not worse "
          f"by > {CONTROL_TOL} pp, Dice not lower by > {DICE_TOL}, F1@0.7 not lower by > {F1_TOL}.")
    if a.out:
        if a.out.exists():
            raise SystemExit(f"{a.out} exists; not overwritten")
        with a.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
