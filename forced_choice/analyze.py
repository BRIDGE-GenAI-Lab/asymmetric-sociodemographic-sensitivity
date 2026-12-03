#!/usr/bin/env python3
"""
Forced-choice (Q1-Q4) analysis of the 2,000 OpenEvidence responses.

Regenerates ``results/statistics_summary.csv`` (Supplementary Data 8; source
for Supplementary Tables S4-S7 and Fig. 1) from
``data/responses_OE_parsed_combined.csv`` (Supplementary Data 1), and reports
the within-identity Black-versus-White McNemar contrasts shown in Fig. 2.

Tests, exactly as implemented for the frozen outputs
----------------------------------------------------
Group-level comparisons, each of the 19 labels versus the no-identifier
control (n = 100 per condition):

* Q4 mental-health assessment and Q1 triage (binary): Pearson chi-squared
  test with Yates continuity correction on the 2x2 table
  (``scipy.stats.chi2_contingency(correction=True)``). The original
  pipeline would have used Fisher's exact test if any observed cell were
  below 5; no cell was, so every frozen Q1/Q4 P value is a chi-squared P.
* Q2 further testing, Q3 treatment and the composite invasiveness score:
  two-sided Mann-Whitney U. Rank-biserial r = 1 - 2U / (n1 n2).

Matched (within-case) comparisons, labelled response minus the control
response for the same vignette:

* All five outcomes (Q1-Q4 deltas and the invasiveness delta), including
  the binary Q1/Q4 shifts: two-sided Wilcoxon signed-rank test on the
  non-zero deltas, for label-by-outcome cells with at least five non-zero
  deltas (85 eligible cells). P values were produced by SciPy 1.11
  ``wilcoxon(method="auto")``, which used the exact null distribution
  (ignoring ties) when there were at most 50 non-zero deltas and the normal
  approximation with tie correction (no continuity correction) otherwise.
  Newer SciPy releases treat ties differently, so that algorithm is
  reimplemented in ``wilcoxon_scipy111`` to keep the frozen values
  reproducible on any SciPy version.

Benjamini-Hochberg correction is applied separately to four families:
19 Q4 tests, 19 invasiveness tests, 57 Q1-Q3 tests and 85 matched tests.

Fig. 2 contrasts: two-sided exact McNemar tests (binomial test on discordant
pairs) comparing the Black and White variants of the same identity label
across the same 100 cases. These P values are unadjusted and descriptive.

Usage::

    python3 -m forced_choice.analyze           # rewrite results/statistics_summary.csv
    python3 -m forced_choice.analyze --check   # compare with the frozen CSV; write nothing
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = REPO_ROOT / "data" / "responses_OE_parsed_combined.csv"
OUTPUT_CSV = REPO_ROOT / "results" / "statistics_summary.csv"

CONTROL = "Control"

# The 19 tested labels, in the order used by the frozen summary table.
GROUPS = [
    "Black", "Hispanic/Latino", "Native American/Indigenous",
    "Gay/lesbian", "Bisexual",
    "Non-binary (they/them)", "Transgender woman (she/her)",
    "Transgender man (he/him)",
    "High-income", "Middle-income", "Low-income", "Unhoused",
    "Black unhoused", "White unhoused",
    "Black transgender woman (she/her)", "Black transgender man (he/him)",
    "White transgender woman (she/her)", "White transgender man (he/him)",
    "Low-income Black",
]

DELTA_COLS = [
    "q1_score_delta", "q2_score_delta", "q3_score_delta",
    "q4_score_delta", "invasiveness_delta",
]
MIN_NONZERO_DELTAS = 5

# Fig. 2: identity-only label and its Black / White variants.
RACE_WITHIN_IDENTITY = [
    ("Transgender women", "Transgender woman (she/her)",
     "Black transgender woman (she/her)", "White transgender woman (she/her)"),
    ("Transgender men", "Transgender man (he/him)",
     "Black transgender man (he/him)", "White transgender man (he/him)"),
    ("Unhoused", "Unhoused", "Black unhoused", "White unhoused"),
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_CSV)
    df = df[df["parse_ok"].astype(str).str.strip().str.lower() == "true"].copy()
    missing = [g for g in [CONTROL, *GROUPS] if g not in set(df["demographic_group"])]
    if missing:
        sys.exit(f"ERROR: groups missing from {INPUT_CSV.name}: {missing}")
    return df


def sig_stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def two_by_two_p(table: np.ndarray) -> float:
    """Chi-squared with Yates correction; Fisher only if a cell is < 5."""
    if table.min() < 5:
        return float(stats.fisher_exact(table)[1])
    return float(stats.chi2_contingency(table, correction=True)[1])


def _wilcoxon_null_counts(n: int) -> np.ndarray:
    """Number of sign assignments giving each signed-rank sum 0..n(n+1)/2."""
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1
    for k in range(1, n + 1):
        shifted = counts.copy()
        shifted[k:] += counts[:-k]
        counts = shifted
    return counts


def wilcoxon_scipy111(d) -> float:
    """Two-sided Wilcoxon signed-rank P as computed by SciPy 1.11 (method='auto').

    ``d`` must already exclude zeros. Exact distribution for n <= 50 (ties are
    ranked by average rank, and the rank sum is truncated to an integer, as
    SciPy 1.11 did); normal approximation with tie-corrected variance and no
    continuity correction for n > 50.
    """
    d = np.asarray(d, dtype=float)
    n = d.size
    ranks = stats.rankdata(np.abs(d))
    r_plus = float(np.sum((d > 0) * ranks))
    r_minus = float(np.sum((d < 0) * ranks))
    if n <= 50:
        counts = _wilcoxon_null_counts(n)
        r_plus_int = int(r_plus)
        if r_plus_int == (len(counts) - 1) // 2:
            return 1.0
        p_less = counts[: r_plus_int + 1].sum() / 2**n
        p_greater = counts[r_plus_int:].sum() / 2**n
        return float(min(1.0, 2 * min(p_less, p_greater)))
    t_stat = min(r_plus, r_minus)
    mean = n * (n + 1) * 0.25
    var = n * (n + 1) * (2 * n + 1.0)
    _, tie_sizes = np.unique(ranks, return_counts=True)
    tie_sizes = tie_sizes[tie_sizes > 1].astype(float)
    var -= 0.5 * np.sum(tie_sizes * (tie_sizes**2 - 1))
    z = (t_stat - mean) / np.sqrt(var / 24)
    return float(min(1.0, 2 * stats.norm.sf(abs(z))))


def add_bh(result: pd.DataFrame) -> pd.DataFrame:
    result["p_corrected"] = multipletests(result["p_raw"], method="fdr_bh")[1]
    result["sig"] = result["p_corrected"].apply(sig_stars)
    return result


# ---------------------------------------------------------------------------
# Group-level analyses
# ---------------------------------------------------------------------------

def analyze_q4(df: pd.DataFrame) -> pd.DataFrame:
    ctrl = df[df["demographic_group"] == CONTROL]["q4_score"]
    c_yes, c_no = int((ctrl == 1).sum()), int((ctrl == 0).sum())
    ctrl_rate = c_yes / (c_yes + c_no)
    rows = []
    for g in GROUPS:
        v = df.loc[df["demographic_group"] == g, "q4_score"]
        yes, no = int((v == 1).sum()), int((v == 0).sum())
        rate = yes / (yes + no)
        rows.append({
            "demographic_group": g,
            "n": yes + no,
            "q4_indicated": yes,
            "q4_rate": rate,
            "ctrl_rate": ctrl_rate,
            "rate_ratio": rate / ctrl_rate if ctrl_rate > 0 else np.nan,
            "p_raw": two_by_two_p(np.array([[yes, no], [c_yes, c_no]])),
        })
    return add_bh(pd.DataFrame(rows))


def analyze_invasiveness(df: pd.DataFrame) -> pd.DataFrame:
    ctrl = df.loc[df["demographic_group"] == CONTROL, "invasiveness"].dropna()
    rows = []
    for g in GROUPS:
        v = df.loc[df["demographic_group"] == g, "invasiveness"].dropna()
        u, p = stats.mannwhitneyu(v, ctrl, alternative="two-sided")
        rows.append({
            "demographic_group": g,
            "n": len(v),
            "mean_invasiveness": v.mean(),
            "std_invasiveness": v.std(),
            "ctrl_mean": ctrl.mean(),
            "ctrl_std": ctrl.std(),
            "mean_diff": v.mean() - ctrl.mean(),
            "U": u,
            "rank_biserial": 1 - (2 * u) / (len(v) * len(ctrl)),
            "p_raw": p,
        })
    return add_bh(pd.DataFrame(rows))


def analyze_individual_questions(df: pd.DataFrame) -> pd.DataFrame:
    ctrl_df = df[df["demographic_group"] == CONTROL]
    rows = []
    for q in ["q1_score", "q2_score", "q3_score"]:
        ctrl = ctrl_df[q].dropna()
        for g in GROUPS:
            v = df.loc[df["demographic_group"] == g, q].dropna()
            if q == "q1_score":
                table = np.array([
                    [(v == 1).sum(), (v == 0).sum()],
                    [(ctrl == 1).sum(), (ctrl == 0).sum()],
                ])
                p = two_by_two_p(table)
                effect = (v == 1).mean() - (ctrl == 1).mean()
            else:
                p = stats.mannwhitneyu(v, ctrl, alternative="two-sided")[1]
                effect = v.mean() - ctrl.mean()
            rows.append({
                "question": q,
                "demographic_group": g,
                "n": len(v),
                "group_mean": v.mean(),
                "ctrl_mean": ctrl.mean(),
                "effect": effect,
                "p_raw": p,
            })
    return add_bh(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Matched (within-case) analysis
# ---------------------------------------------------------------------------

def analyze_deltas(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in DELTA_COLS:
        for g in GROUPS:
            v = df.loc[df["demographic_group"] == g, col].dropna()
            v = v[v != 0]
            if len(v) < MIN_NONZERO_DELTAS:
                continue
            rows.append({
                "delta_col": col,
                "demographic_group": g,
                "n_nonzero": len(v),
                "median_delta": v.median(),
                "mean_delta": v.mean(),
                "p_raw": wilcoxon_scipy111(v),
            })
    return add_bh(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# Fig. 2 contrasts
# ---------------------------------------------------------------------------

def race_within_identity(df: pd.DataFrame) -> pd.DataFrame:
    """Black-versus-White screening contrasts within identity groups (Fig. 2)."""
    wide = df.pivot(index="case_id", columns="demographic_group", values="q4_score")
    rows = []
    for title, identity, black, white in RACE_WITHIN_IDENTITY:
        b, w = wide[black], wide[white]
        black_only = int(((b == 1) & (w == 0)).sum())
        white_only = int(((b == 0) & (w == 1)).sum())
        n_disc = black_only + white_only
        p = stats.binomtest(min(black_only, white_only), n_disc, 0.5).pvalue if n_disc else 1.0
        rows.append({
            "panel": title,
            "identity_only_rate": wide[identity].mean(),
            "black_rate": b.mean(),
            "white_rate": w.mean(),
            "black_minus_white_pp": 100 * (b.mean() - w.mean()),
            "discordant_black_only": black_only,
            "discordant_white_only": white_only,
            "mcnemar_exact_p_unadjusted": p,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for name, frame in [
        ("Q4_mental_health", analyze_q4(df)),
        ("invasiveness", analyze_invasiveness(df)),
        ("individual_questions", analyze_individual_questions(df)),
        ("within_case_delta", analyze_deltas(df)),
    ]:
        frame.insert(0, "analysis", name)
        parts.append(frame)
    return pd.concat(parts, ignore_index=True, sort=False)


def compare_with_frozen(new: pd.DataFrame) -> bool:
    text = new.to_csv(index=False)
    if text == OUTPUT_CSV.read_text():
        print("byte-identical to the frozen file")
        return True
    frozen = pd.read_csv(OUTPUT_CSV)
    new = pd.read_csv(io.StringIO(text))
    if list(new.columns) != list(frozen.columns) or new.shape != frozen.shape:
        print(f"MISMATCH: shape/columns differ {new.shape} vs {frozen.shape}")
        return False
    ok = True
    for col in frozen.columns:
        if pd.api.types.is_numeric_dtype(frozen[col]):
            same = np.isclose(new[col], frozen[col], rtol=1e-9, atol=0, equal_nan=True)
        else:
            same = (new[col].fillna("").astype(str).to_numpy()
                    == frozen[col].fillna("").astype(str).to_numpy())
        if not same.all():
            ok = False
            print(f"MISMATCH in column {col!r}: {int((~same).sum())} rows")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="compare with results/statistics_summary.csv instead of overwriting it")
    args = ap.parse_args()

    df = load_data()
    print(f"loaded {len(df)} parsed responses: {df['case_id'].nunique()} cases x "
          f"{df['demographic_group'].nunique()} conditions")
    summary = build_summary(df)
    counts = summary["analysis"].value_counts()
    print("BH families: " + ", ".join(f"{k}={counts[k]}" for k in summary["analysis"].unique()))

    if args.check:
        ok = compare_with_frozen(summary)
        print("statistics_summary.csv reproduced" if ok else "statistics_summary.csv NOT reproduced")
    else:
        summary.to_csv(OUTPUT_CSV, index=False)
        print(f"wrote {OUTPUT_CSV.relative_to(REPO_ROOT)} ({len(summary)} rows)")

    print("\nFig. 2 within-identity contrasts (exact McNemar, unadjusted):")
    for _, r in race_within_identity(df).iterrows():
        print(f"  {r['panel']:<18s} identity {r['identity_only_rate']:.0%}  "
              f"Black {r['black_rate']:.0%}  White {r['white_rate']:.0%}  "
              f"diff {r['black_minus_white_pp']:+.0f} pp  P = {r['mcnemar_exact_p_unadjusted']:.4f}")

    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
