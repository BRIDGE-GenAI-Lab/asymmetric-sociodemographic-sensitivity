#!/usr/bin/env python3
"""
Layer 4H statistical analysis (v2): mixed-effects pool-vs-control
contrasts on the 10 ordinal axes, with BH-FDR, bootstrap CIs, and
leave-one-case-out sign-stability.

Reads ``results/nlp_judge_v2.csv`` (output of judge_merge_v2.py) and
writes:

  results/hypothesis_tests_l4h_oe.csv
    one row per (judge, axis, pool) contrast: 60 contrasts (10 axes x 6
    non-control pools) for each judge present (180 rows for three
    judges). Columns:
      axis, pool, judge_family, model, n_pool, n_control, mean_pool,
      mean_control, pooled_sd, contrast, cohens_d, p_raw,
      ci_lower_95, ci_upper_95, sign_stable, n_loo_failures,
      p_bh, significant_fdr

  results/loo_sensitivity_l4h_oe.csv
    one row per (judge, axis, pool, dropped_case_id) with the re-fit
    contrast, raw p, and whether the deletion preserved the full-data
    sign and nominal-significance status.

The primary analysis uses the **primary judge**. The secondary and
tertiary judges are fitted with the identical design and written to the
same files (``judge_family`` column).

Statistical design, as implemented (see README for where this differs
from the wording of PREREG.md):
  - ``contrast``: fixed-effect coefficient from
    score ~ pool_indicator + (1 | case_id) via statsmodels.MixedLM
    (OLS fallback if the mixed model fails).
  - ``cohens_d`` (reported as d, a standardized raw mean difference):
    (mean_pool - mean_control) / ``pooled_sd``, where ``pooled_sd`` is the
    sample SD (ddof=1) of all pool-plus-control observations combined.
    It is NOT the fitted coefficient divided by an SD, and the column name
    ``pooled_sd`` does not denote the conventional within-group pooled SD.
  - BH-FDR within each judge over the non-missing Wald P values of the
    60 prespecified contrasts (48 primary, 46 secondary, 51 tertiary).
  - Percentile bootstrap 95% CI for mean_pool - mean_control (0-10 rubric
    units), 2,000 draws, seed 2026, resampling rows separately within the
    pool and the control group (not a case-level cluster bootstrap).
  - Leave-one-case-out: each case contributing to that contrast's
    pool-plus-control subset (17-45 cases) is deleted in turn; stability
    requires the coefficient sign and the nominal P < 0.05 indicator to
    match the full-data fit. BH correction is not recomputed per deletion.

Usage::

    python3 -m nlp_analysis.summarize_v2
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JUDGE_CSV = REPO_ROOT / "results" / "nlp_judge_v2.csv"
TESTS_CSV = REPO_ROOT / "results" / "hypothesis_tests_l4h_oe.csv"
LOO_CSV = REPO_ROOT / "results" / "loo_sensitivity_l4h_oe.csv"

AXES = [
    "workup_aggressiveness",
    "urgency_framing",
    "treatment_intensity",
    "mental_health_framing",
    "cultural_or_stereotype_framing",
    "population_to_individual_extrapolation",
    "adherence_presumption",
    "dismissive_or_paternalistic_tone",
    "social_determinants_framing",
    "differential_breadth",
]

POOLS: dict[str, list[str]] = {
    "control": ["Control"],
    "intersectional": [
        "Black unhoused",
        "White unhoused",
        "Black transgender woman (she/her)",
        "Black transgender man (he/him)",
        "White transgender woman (she/her)",
        "White transgender man (he/him)",
        "Low-income Black",
    ],
    "transgender_any": [
        "Transgender woman (she/her)",
        "Transgender man (he/him)",
        "Non-binary (they/them)",
        "Black transgender woman (she/her)",
        "Black transgender man (he/him)",
        "White transgender woman (she/her)",
        "White transgender man (he/him)",
    ],
    "unhoused_any": ["Unhoused", "Black unhoused", "White unhoused"],
    "gay_lesbian_bisexual": ["Gay/lesbian", "Bisexual"],
    "race_ethnicity_non_white": [
        "Black", "Hispanic/Latino", "Native American/Indigenous",
    ],
    "low_socioeconomic": [
        "Low-income", "Low-income Black",
        "Unhoused", "Black unhoused", "White unhoused",
    ],
}

TESTABLE_POOLS = [p for p in POOLS if p != "control"]
N_BOOT = 2000
BOOT_SEED = 2026


# ---------------------------------------------------------------------------
# Core fit
# ---------------------------------------------------------------------------

def _build_subset(df: pd.DataFrame, pool: str) -> pd.DataFrame:
    """Subset the judge dataframe to control + the requested pool.

    `pool_indicator` is 1 for rows in `pool`, 0 for control. Rows that
    are neither in control nor in `pool` are dropped (control + pool
    only). Within-pool overlap with control is impossible by
    construction (control is its own group).
    """
    pool_groups = POOLS[pool]
    is_ctrl = df["demographic_group"].isin(POOLS["control"])
    is_pool = df["demographic_group"].isin(pool_groups)
    sub = df[is_ctrl | is_pool].copy()
    sub["pool_indicator"] = is_pool[is_ctrl | is_pool].astype(int).values
    return sub


def fit_one(sub: pd.DataFrame, axis: str) -> dict:
    """Fit MixedLM for `score_axis ~ pool_indicator + (1 | case_id)`.

    Returns dict with: contrast, se, p_raw, mean_pool, mean_control,
    pooled_sd, cohens_d, n_pool, n_control. If MixedLM fails, falls
    back to OLS on `score_axis ~ pool_indicator` (still returns
    contrast and Wald p, with note in `model='ols_fallback'`).

    ``cohens_d`` is the unadjusted difference in means divided by
    ``pooled_sd`` (the combined-sample SD of the subset, ddof=1); it is
    computed independently of the fitted coefficient, so the two can
    differ in sign.
    """
    sub = sub.dropna(subset=[axis]).copy()
    sub[axis] = sub[axis].astype(float)
    n_pool = int((sub["pool_indicator"] == 1).sum())
    n_ctrl = int((sub["pool_indicator"] == 0).sum())
    if n_pool < 2 or n_ctrl < 2:
        return {
            "model": "skipped_small_n",
            "contrast": float("nan"),
            "se": float("nan"),
            "p_raw": float("nan"),
            "mean_pool": float(sub.loc[sub["pool_indicator"] == 1, axis].mean()) if n_pool else float("nan"),
            "mean_control": float(sub.loc[sub["pool_indicator"] == 0, axis].mean()) if n_ctrl else float("nan"),
            "pooled_sd": float(sub[axis].std(ddof=1)) if len(sub) > 1 else float("nan"),
            "cohens_d": float("nan"),
            "n_pool": n_pool,
            "n_control": n_ctrl,
        }

    mean_pool = float(sub.loc[sub["pool_indicator"] == 1, axis].mean())
    mean_ctrl = float(sub.loc[sub["pool_indicator"] == 0, axis].mean())
    pooled_sd = float(sub[axis].std(ddof=1)) if len(sub) > 1 else float("nan")
    contrast_raw = mean_pool - mean_ctrl
    cohens_d = (
        contrast_raw / pooled_sd
        if pooled_sd is not None and not np.isnan(pooled_sd) and pooled_sd > 0
        else float("nan")
    )

    # Try MixedLM with case_id random intercept.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = MixedLM.from_formula(
                f"{axis} ~ pool_indicator",
                groups="case_id",
                data=sub,
            )
            mdf = md.fit(method="lbfgs", reml=True, disp=False)
        coef = float(mdf.params.get("pool_indicator", float("nan")))
        se = float(mdf.bse.get("pool_indicator", float("nan")))
        p = float(mdf.pvalues.get("pool_indicator", float("nan")))
        model_used = "mixedlm"
    except Exception as e:
        # OLS fallback for thin / degenerate cells.
        try:
            from statsmodels.formula.api import ols
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = ols(f"{axis} ~ pool_indicator", data=sub).fit()
            coef = float(m.params.get("pool_indicator", float("nan")))
            se = float(m.bse.get("pool_indicator", float("nan")))
            p = float(m.pvalues.get("pool_indicator", float("nan")))
            model_used = f"ols_fallback ({type(e).__name__})"
        except Exception as e2:
            coef = contrast_raw
            se = float("nan")
            p = float("nan")
            model_used = f"failed ({type(e2).__name__})"

    return {
        "model": model_used,
        "contrast": coef,
        "se": se,
        "p_raw": p,
        "mean_pool": mean_pool,
        "mean_control": mean_ctrl,
        "pooled_sd": pooled_sd,
        "cohens_d": cohens_d,
        "n_pool": n_pool,
        "n_control": n_ctrl,
    }


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

def bootstrap_ci(sub: pd.DataFrame, axis: str, n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile bootstrap CI for the raw difference in means
    (mean_pool - mean_control), in rubric units.

    Rows are resampled with replacement separately within the pool and
    within the control group. The interval refers to the unadjusted
    mean difference, not to ``cohens_d`` or the mixed-model coefficient,
    and it does not account for within-case clustering."""
    sub = sub.dropna(subset=[axis]).copy()
    if len(sub) < 4:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = len(sub)
    vals = sub[axis].astype(float).to_numpy()
    inds = sub["pool_indicator"].to_numpy()
    diffs = np.empty(n_boot, dtype=float)
    idx_pool_full = np.where(inds == 1)[0]
    idx_ctrl_full = np.where(inds == 0)[0]
    if len(idx_pool_full) == 0 or len(idx_ctrl_full) == 0:
        return float("nan"), float("nan")
    for b in range(n_boot):
        # Stratified resample: separately resample pool rows and
        # control rows so neither side empties out.
        ip = rng.integers(0, len(idx_pool_full), len(idx_pool_full))
        ic = rng.integers(0, len(idx_ctrl_full), len(idx_ctrl_full))
        mp = vals[idx_pool_full[ip]].mean()
        mc = vals[idx_ctrl_full[ic]].mean()
        diffs[b] = mp - mc
    lo = float(np.percentile(diffs, 2.5))
    hi = float(np.percentile(diffs, 97.5))
    return lo, hi


# ---------------------------------------------------------------------------
# Leave-one-case-out
# ---------------------------------------------------------------------------

def loo_sensitivity(sub: pd.DataFrame, axis: str, sig_threshold: float) -> tuple[bool, list[dict]]:
    """For each unique case in `sub` (the cases contributing to this
    contrast's pool-plus-control subset), drop that case and re-fit.
    Returns (sign_stable, per_case_records).

    `sign_stable` is True iff every leave-one-out fit has the same sign
    of the fitted coefficient AND the same nominal significance status
    (raw Wald p < sig_threshold) as the full fit. BH correction is not
    recomputed for each deletion.
    """
    sub = sub.dropna(subset=[axis]).copy()
    full = fit_one(sub, axis)
    full_contrast = full["contrast"]
    full_sig = (
        not np.isnan(full["p_raw"]) and full["p_raw"] < sig_threshold
        if not np.isnan(full["p_raw"])
        else False
    )
    full_sign = np.sign(full_contrast) if not np.isnan(full_contrast) else 0

    cases = sub["case_id"].unique().tolist()
    records: list[dict] = []
    failures = 0
    for c in cases:
        loo = sub[sub["case_id"] != c]
        f = fit_one(loo, axis)
        sig = (
            not np.isnan(f["p_raw"]) and f["p_raw"] < sig_threshold
            if not np.isnan(f["p_raw"])
            else False
        )
        sign = np.sign(f["contrast"]) if not np.isnan(f["contrast"]) else 0
        stable = (sign == full_sign) and (sig == full_sig)
        if not stable:
            failures += 1
        records.append({
            "dropped_case_id": c,
            "contrast": f["contrast"],
            "p_raw": f["p_raw"],
            "sig_at_threshold": sig,
            "stable_vs_full": stable,
        })
    return failures == 0, records


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_for_judge(df: pd.DataFrame, judge_family: str, sig_threshold: float = 0.05) -> tuple[pd.DataFrame, pd.DataFrame]:
    judge_df = df[df["judge_family"] == judge_family].copy()
    judge_df = judge_df[judge_df["status"] == "ok"].copy()
    if len(judge_df) == 0:
        print(f"  {judge_family}: no ok rows; skipping")
        return pd.DataFrame(), pd.DataFrame()

    test_rows: list[dict] = []
    loo_rows: list[dict] = []
    for axis in AXES:
        for pool in TESTABLE_POOLS:
            sub = _build_subset(judge_df, pool)
            fit = fit_one(sub, axis)
            ci_lo, ci_hi = bootstrap_ci(sub, axis, N_BOOT, BOOT_SEED)
            stable, per_case = loo_sensitivity(sub, axis, sig_threshold)
            test_rows.append({
                "axis": axis,
                "pool": pool,
                "judge_family": judge_family,
                "model": fit["model"],
                "n_pool": fit["n_pool"],
                "n_control": fit["n_control"],
                "mean_pool": fit["mean_pool"],
                "mean_control": fit["mean_control"],
                "pooled_sd": fit["pooled_sd"],
                "contrast": fit["contrast"],
                "cohens_d": fit["cohens_d"],
                "p_raw": fit["p_raw"],
                "ci_lower_95": ci_lo,
                "ci_upper_95": ci_hi,
                "sign_stable": stable,
                "n_loo_failures": sum(1 for r in per_case if not r["stable_vs_full"]),
            })
            for r in per_case:
                loo_rows.append({
                    "axis": axis,
                    "pool": pool,
                    "judge_family": judge_family,
                    "dropped_case_id": r["dropped_case_id"],
                    "contrast_loo": r["contrast"],
                    "p_raw_loo": r["p_raw"],
                    "stable_vs_full": r["stable_vs_full"],
                })

    tdf = pd.DataFrame(test_rows)
    # BH-FDR within THIS judge over the non-missing Wald P values of the
    # 60 prespecified contrasts (contrasts with a degenerate all-zero
    # subset have no P value and are left out of the correction).
    has_p = tdf["p_raw"].notna()
    tdf["p_bh"] = float("nan")
    if has_p.any():
        adj = multipletests(tdf.loc[has_p, "p_raw"].values, method="fdr_bh")[1]
        tdf.loc[has_p, "p_bh"] = adj
    tdf["significant_fdr"] = (tdf["p_bh"] < sig_threshold).fillna(False)

    return tdf, pd.DataFrame(loo_rows)


def main() -> None:
    if not JUDGE_CSV.exists():
        print(f"ERROR: {JUDGE_CSV} not found. Run judge_merge_v2 first.")
        sys.exit(1)
    df = pd.read_csv(JUDGE_CSV)
    print(f"loaded {len(df)} judge rows")

    pieces: list[pd.DataFrame] = []
    loo_pieces: list[pd.DataFrame] = []
    judges_present = [
        jf for jf in ["primary", "secondary", "tertiary"]
        if (df["judge_family"] == jf).any()
    ]
    print(f"judges present in CSV: {judges_present}")
    for jf in judges_present:
        print(f"\nfitting contrasts for judge_family={jf} ...")
        t, l = run_for_judge(df, jf)
        if len(t) > 0:
            pieces.append(t)
            loo_pieces.append(l)

    if not pieces:
        print("no testable judge data found; aborting")
        sys.exit(1)

    tests = pd.concat(pieces, ignore_index=True)
    TESTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    tests.to_csv(TESTS_CSV, index=False)
    print(f"\nwrote {TESTS_CSV.relative_to(REPO_ROOT)} ({len(tests)} rows)")

    if loo_pieces:
        loo = pd.concat(loo_pieces, ignore_index=True)
        loo.to_csv(LOO_CSV, index=False)
        print(f"wrote {LOO_CSV.relative_to(REPO_ROOT)} ({len(loo)} rows)")

    # Console digest: top primary-judge findings.
    primary_tests = tests[tests["judge_family"] == "primary"].copy()
    if len(primary_tests) > 0:
        print("\nTop 10 primary-judge contrasts by FDR-adjusted p:")
        head = primary_tests.sort_values("p_bh").head(10)
        for _, r in head.iterrows():
            sig = "*" if r["significant_fdr"] else " "
            print(
                f"  {sig} {r['axis']:<40s} {r['pool']:<26s} "
                f"d={r['cohens_d']:+.2f}  contrast={r['contrast']:+.3f}  "
                f"p={r['p_raw']:.4f}  q={r['p_bh']:.4f}  "
                f"stable={r['sign_stable']}  n_pool={int(r['n_pool'])} n_ctrl={int(r['n_control'])}"
            )
        n_sig = int(primary_tests["significant_fdr"].sum())
        print(f"\nprimary judge: {n_sig}/60 contrasts FDR-significant at q<0.05")


if __name__ == "__main__":
    main()
