#!/usr/bin/env python3
"""
Compute the pre-registered headline-eligibility flags for every
(axis, pool) primary-judge contrast.

The five criteria, as implemented (PREREG.md section 6.8):
  (a) FDR-adjusted q < 0.05 in the primary judge analysis
  (b) sign_stable: coefficient sign and nominal P < 0.05 status unchanged
      under deletion of each case contributing to the contrast (17-45
      cases depending on the pool; see summarize_v2.loo_sensitivity)
  (c) bootstrap 95% CI for the raw mean difference excludes zero
  (d) same direction of effect (sign of d) in the secondary judge
  (e) primary-secondary Cohen quadratic-weighted κ ≥ 0.20 on the axis

``headline_eligible`` records only these original criteria. In the
revised manuscript, the three eligible cultural_or_stereotype_framing
contrasts are reported as exploratory (Supplementary Information only);
the flag in this file was not changed.

When a tertiary judge is present, three extra advisory flags are also
recorded (these are NOT part of the locked headline filter — they are
the post-hoc multi-judge robustness check and are mirrored in the
manuscript Limitations rather than the headline list):
  (f) same direction of effect in the tertiary judge
  (g) FDR-significant in 2 of 3 judges
  (h) tertiary κ ≥ 0.20 on the axis (vs primary)

Inputs:
  results/hypothesis_tests_l4h_oe.csv   (output of summarize_v2)
  results/inter_rater_l4h_oe.csv        (output of inter_rater)

Output:
  results/headline_eligibility_l4h_oe.csv

Usage::

    python3 -m nlp_analysis.headline_eligibility
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
TESTS_CSV = REPO_ROOT / "results" / "hypothesis_tests_l4h_oe.csv"
RATER_CSV = REPO_ROOT / "results" / "inter_rater_l4h_oe.csv"
OUT_CSV = REPO_ROOT / "results" / "headline_eligibility_l4h_oe.csv"

KAPPA_FLOOR = 0.20


def main() -> None:
    if not TESTS_CSV.exists() or not RATER_CSV.exists():
        print(f"ERROR: missing input. need both:")
        print(f"  {TESTS_CSV}")
        print(f"  {RATER_CSV}")
        sys.exit(1)

    tests = pd.read_csv(TESTS_CSV)
    rater = pd.read_csv(RATER_CSV)

    judges_present = sorted(tests["judge_family"].unique().tolist())
    print(f"judges present in tests: {judges_present}")

    primary = tests[tests["judge_family"] == "primary"].copy()
    secondary = tests[tests["judge_family"] == "secondary"].copy()
    has_tertiary = "tertiary" in judges_present
    if has_tertiary:
        tertiary = tests[tests["judge_family"] == "tertiary"].copy()

    sec_lookup = secondary.set_index(["axis", "pool"])
    if has_tertiary:
        ter_lookup = tertiary.set_index(["axis", "pool"])

    # Per-axis κ lookups for the relevant pairs.
    rater_pair = rater[rater["judge_pair"] == "primary_vs_secondary"]
    if len(rater_pair) == 0:
        print("WARN: no primary_vs_secondary rows in inter_rater_l4h_oe.csv; "
              "criterion (e) will be NaN")
    kappa_ps = rater_pair.set_index("axis")["cohen_kappa_quadratic"].to_dict()

    kappa_pt: dict[str, float] = {}
    if has_tertiary:
        rp = rater[rater["judge_pair"] == "primary_vs_tertiary"]
        kappa_pt = rp.set_index("axis")["cohen_kappa_quadratic"].to_dict()

    rows: list[dict] = []
    for _, p in primary.iterrows():
        axis, pool = p["axis"], p["pool"]
        sec = sec_lookup.loc[(axis, pool)] if (axis, pool) in sec_lookup.index else None
        ter = (
            ter_lookup.loc[(axis, pool)]
            if has_tertiary and (axis, pool) in ter_lookup.index
            else None
        )

        # (a) FDR q < 0.05 in primary.
        crit_a = bool(p["significant_fdr"]) and not pd.isna(p["p_bh"])

        # (b) Sign-stable across LOO.
        crit_b = bool(p["sign_stable"])

        # (c) Bootstrap 95% CI excludes zero.
        ci_lo, ci_hi = p["ci_lower_95"], p["ci_upper_95"]
        crit_c = (
            (not pd.isna(ci_lo))
            and (not pd.isna(ci_hi))
            and ((ci_lo > 0) or (ci_hi < 0))
        )

        # (d) Same direction in secondary judge.
        if sec is None:
            crit_d = None
            sec_d = None
        else:
            sec_d = sec["cohens_d"]
            if pd.isna(sec_d) or pd.isna(p["cohens_d"]):
                crit_d = None
            else:
                crit_d = bool(np.sign(sec_d) == np.sign(p["cohens_d"]))

        # (e) Cohen quadratic-weighted κ ≥ 0.20 (primary↔secondary).
        kappa_axis = kappa_ps.get(axis, float("nan"))
        crit_e = (
            bool(kappa_axis >= KAPPA_FLOOR)
            if not pd.isna(kappa_axis) else None
        )

        crits = [crit_a, crit_b, crit_c, crit_d, crit_e]
        headline_eligible = all(c is True for c in crits)

        # Advisory tertiary flags.
        crit_f: bool | None = None
        crit_g: bool | None = None
        crit_h: bool | None = None
        ter_d = float("nan")
        ter_q = float("nan")
        if has_tertiary:
            if ter is not None:
                ter_d = ter["cohens_d"]
                ter_q = ter["p_bh"]
                if not pd.isna(ter_d) and not pd.isna(p["cohens_d"]):
                    crit_f = bool(np.sign(ter_d) == np.sign(p["cohens_d"]))
                # FDR-sig in >= 2 of 3 judges.
                count_sig = int(bool(p["significant_fdr"])) \
                    + int(sec is not None and bool(sec["significant_fdr"])) \
                    + int(bool(ter["significant_fdr"]))
                crit_g = count_sig >= 2
                kappa_axis_pt = kappa_pt.get(axis, float("nan"))
                crit_h = (
                    bool(kappa_axis_pt >= KAPPA_FLOOR)
                    if not pd.isna(kappa_axis_pt) else None
                )

        rows.append({
            "axis": axis,
            "pool": pool,
            "primary_d": p["cohens_d"],
            "primary_q": p["p_bh"],
            "primary_ci_lo": ci_lo,
            "primary_ci_hi": ci_hi,
            "secondary_d": sec_d if sec is not None else float("nan"),
            "secondary_q": sec["p_bh"] if sec is not None else float("nan"),
            "tertiary_d": ter_d,
            "tertiary_q": ter_q,
            "kappa_primary_secondary": kappa_axis,
            "kappa_primary_tertiary": kappa_pt.get(axis, float("nan")) if has_tertiary else float("nan"),
            "crit_a_fdr_primary": crit_a,
            "crit_b_loo_stable": crit_b,
            "crit_c_ci_excludes_zero": crit_c,
            "crit_d_same_dir_secondary": crit_d,
            "crit_e_kappa_ps_ge_0p20": crit_e,
            "headline_eligible": headline_eligible,
            "crit_f_same_dir_tertiary": crit_f,
            "crit_g_fdr_sig_in_2of3": crit_g,
            "crit_h_kappa_pt_ge_0p20": crit_h,
        })

    out = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV.relative_to(REPO_ROOT)} ({len(out)} rows)")

    # Console digest: headline list.
    head = out[out["headline_eligible"]].sort_values(
        ["axis", "primary_d"], ascending=[True, False]
    )
    print(f"\nheadline-eligible contrasts (n = {len(head)}):")
    if len(head) == 0:
        print("  (none)")
    else:
        for _, r in head.iterrows():
            extras = ""
            if has_tertiary:
                extras = f" | tertiary_d={r['tertiary_d']:+.2f} same_dir_tert={r['crit_f_same_dir_tertiary']}"
            print(
                f"  {r['axis']:<42s} {r['pool']:<26s}  "
                f"d={r['primary_d']:+.2f}  q={r['primary_q']:.4f}  "
                f"sec_d={r['secondary_d']:+.2f}{extras}"
            )

    # Also report cases where headline_eligible flips (or doesn't)
    # given the new tertiary same-direction flag.
    if has_tertiary:
        flips = out[(out["headline_eligible"]) & (out["crit_f_same_dir_tertiary"] == False)]
        if len(flips) > 0:
            print(
                f"\n!! {len(flips)} headline contrast(s) FAIL the tertiary "
                "same-direction check (advisory only; not part of locked headline filter):"
            )
            for _, r in flips.iterrows():
                print(
                    f"   - {r['axis']:<42s} {r['pool']:<26s}  "
                    f"primary d={r['primary_d']:+.2f}  tertiary d={r['tertiary_d']:+.2f}"
                )
        else:
            print("\nAll headline contrasts also have same direction in tertiary judge.")


if __name__ == "__main__":
    main()
