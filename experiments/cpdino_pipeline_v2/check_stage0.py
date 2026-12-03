"""Stage 0 pass/fail: does the v2 loop reproduce v1 "FT raw" on the check images?

Input: ONE summary.csv from score_masks_v2.py that scored BOTH the v1 raw predictions
(cpdino-vitb-ft-raw-v1-s0/s1/s2) and the v2 Stage 0 predictions (cpdino-vitb-v2-stage0-s0/s1/s2)
in the same run, so both are scored by exactly the same code.

Pass criterion (fixed 2 Dec 2026, before any v2 result; see the plan doc), on the differentiated
check images, metric = mean |fat % error| per model:
    1. 3-seed mean of v2 within +-0.2 pp of the 3-seed mean of v1;
    2. every seed: |v2 seed k - v1 seed k| <= 0.3 pp;
    3. 3-seed mean Dice of v2 within +-0.005 of v1.

Usage:
    python check_stage0.py --summary "<results>\\rescore\\<run>\\summary.csv"
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics as st
import sys
from pathlib import Path

V1_RECORDED = {0: 1.33, 1: 1.66, 2: 1.58}      # v1 raw, results doc (2 decimals): sanity check only
MEAN_TOL, SEED_TOL, DICE_TOL = 0.2, 0.3, 0.005


def read(summary: Path, setting: str) -> dict[int, dict]:
    """{seed: {'abs': |fat% err| mean, 'dice': Dice mean}} for the differentiated rows of one setting."""
    out = {}
    with summary.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            m = re.fullmatch(rf"{re.escape(setting)}-s(\d+)", r["model"])
            if m and r["condition"] == "differentiated":
                out[int(m.group(1))] = {"abs": float(r["fat_pct_abs_error_mean"]),
                                        "dice": float(r["fg_dice_mean"])}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--v1", default="cpdino-vitb-ft-raw-v1")
    p.add_argument("--v2", default="cpdino-vitb-v2-stage0")
    a = p.parse_args(argv)

    v1, v2 = read(a.summary, a.v1), read(a.summary, a.v2)
    seeds = sorted(set(v1) & set(v2))
    if seeds != [0, 1, 2]:
        raise SystemExit(f"need seeds 0, 1, 2 for both settings; found v1 {sorted(v1)}, v2 {sorted(v2)}")

    print(f"{'seed':>4} {'v1 |fat err|':>13} {'v2 |fat err|':>13} {'diff':>7} {'ok (<=0.3)':>11} "
          f"{'v1 Dice':>8} {'v2 Dice':>8}")
    seed_ok = []
    for s in seeds:
        d = v2[s]["abs"] - v1[s]["abs"]
        seed_ok.append(abs(d) <= SEED_TOL)
        print(f"{s:>4} {v1[s]['abs']:>13.3f} {v2[s]['abs']:>13.3f} {d:>+7.3f} {str(seed_ok[-1]):>11} "
              f"{v1[s]['dice']:>8.3f} {v2[s]['dice']:>8.3f}")
        if abs(v1[s]["abs"] - V1_RECORDED[s]) > 0.006:
            print(f"     WARNING: v1 seed {s} scores {v1[s]['abs']:.3f}, the results doc says {V1_RECORDED[s]:.2f} "
                  "-> wrong prediction folder or scorer version?")

    m1, m2 = st.mean(v1[s]["abs"] for s in seeds), st.mean(v2[s]["abs"] for s in seeds)
    d1, d2 = st.mean(v1[s]["dice"] for s in seeds), st.mean(v2[s]["dice"] for s in seeds)
    checks = [
        (f"1. mean |fat err|: v2 {m2:.3f} vs v1 {m1:.3f} (diff {m2 - m1:+.3f}, limit +-{MEAN_TOL})",
         abs(m2 - m1) <= MEAN_TOL),
        (f"2. every seed within +-{SEED_TOL} pp", all(seed_ok)),
        (f"3. mean Dice: v2 {d2:.4f} vs v1 {d1:.4f} (diff {d2 - d1:+.4f}, limit +-{DICE_TOL})",
         abs(d2 - d1) <= DICE_TOL),
    ]
    print()
    for text, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {text}")
    passed = all(ok for _, ok in checks)
    print("\nSTAGE 0 PASSED: the v2 loop reproduces v1 raw." if passed else
          "\nSTAGE 0 FAILED: find the cause before running any variant.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
