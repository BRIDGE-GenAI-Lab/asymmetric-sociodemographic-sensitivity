#!/usr/bin/env python3
"""
Inter-rater agreement across the Layer 4H judges, computed per axis on
the 193 long responses.

When a tertiary judge channel is present the script computes:
  - All three pairwise comparisons (primary↔secondary, primary↔tertiary,
    secondary↔tertiary): Cohen quadratic-weighted κ, ICC(2,1), Spearman
    ρ, Pearson r, mean absolute difference. One row per (axis, pair).
  - A per-axis multi-rater summary across all three judges:
      * Fleiss' κ for ordinal categorical raters (using quadratic
        weighting, equivalent to Conger 1980 / van der Eijk 2001
        agreement on ordinal scales).
      * ICC(2,1) absolute-agreement, single rater (extended to 3
        raters).
      * Median pairwise Spearman ρ across the 3 pairs.

If only primary and secondary channels exist (no tertiary directory or
no tertiary rows in nlp_judge_v2.csv), the script falls back to the
two-judge case and writes the same schema with only one pairwise row
per axis.

Output: ``results/inter_rater_l4h_oe.csv`` in long form with columns:

  axis, judge_pair,
  n_paired, mean_a, sd_a, mean_b, sd_b, mean_abs_diff,
  cohen_kappa_quadratic, spearman_rho, pearson_r, icc_2_1,
  fleiss_kappa_all_judges, icc_2_1_all_judges,
  median_pairwise_spearman_all_judges

The ``*_all_judges`` columns are populated only on the ``judge_pair ==
'all3'`` rows; on pairwise rows they are blank (NaN).

Mirrors the Neurology paper supplement Table S4.7.1 (per-axis κ across
all judges) plus Table S4.7.2 (median pairwise Spearman) plus Table
S4.7.3 (pairwise pool-level agreement) at the per-axis level.

Usage::

    python3 -m nlp_analysis.inter_rater
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JUDGE_CSV = REPO_ROOT / "results" / "nlp_judge_v2.csv"
OUTPUT_CSV = REPO_ROOT / "results" / "inter_rater_l4h_oe.csv"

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


# ── kappa, ICC, Fleiss ──────────────────────────────────────────────────────


def quadratic_weighted_kappa(y1: np.ndarray, y2: np.ndarray, k_max: int = 10) -> float:
    """Cohen's quadratic-weighted kappa for two raters on a [0, k_max]
    integer scale. Robust to one-rater-only categories."""
    y1 = np.asarray(y1, dtype=int)
    y2 = np.asarray(y2, dtype=int)
    n = len(y1)
    if n == 0:
        return float("nan")
    K = k_max + 1
    O = np.zeros((K, K), dtype=float)
    for a, b in zip(y1, y2):
        if 0 <= a < K and 0 <= b < K:
            O[a, b] += 1.0
    i, j = np.indices((K, K))
    W = ((i - j) ** 2) / ((K - 1) ** 2)
    p1 = O.sum(axis=1) / n
    p2 = O.sum(axis=0) / n
    E = np.outer(p1, p2) * n
    num = (W * O).sum()
    den = (W * E).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - num / den)


def fleiss_kappa_quadratic(scores: np.ndarray, k_max: int = 10) -> float:
    """Quadratic-weighted Fleiss-style kappa for >=2 raters on a [0, k_max]
    integer scale. Implementation follows Conger (1980): for each pair
    of raters compute Cohen's quadratic-weighted κ, then average across
    pairs. This matches the most common ordinal multi-rater κ reported
    in the LLM-as-judge literature.

    `scores` is an (n_subjects, n_raters) integer array.
    """
    X = np.asarray(scores, dtype=int)
    n, k = X.shape
    if n == 0 or k < 2:
        return float("nan")
    pair_kappas: list[float] = []
    for i, j in combinations(range(k), 2):
        kpr = quadratic_weighted_kappa(X[:, i], X[:, j], k_max=k_max)
        if not np.isnan(kpr):
            pair_kappas.append(kpr)
    if not pair_kappas:
        return float("nan")
    return float(np.mean(pair_kappas))


def icc_2_1(scores: np.ndarray) -> float:
    """ICC(2,1) absolute-agreement, single-rater, two-way random.

    `scores` is a (n_subjects, n_raters) array. Implementation follows
    Shrout & Fleiss (1979) and McGraw & Wong (1996), matching the
    `psych::ICC` "ICC2" definition. Generalizes to k >= 2 raters."""
    X = np.asarray(scores, dtype=float)
    n, k = X.shape
    if n < 2 or k < 2:
        return float("nan")
    grand_mean = X.mean()
    row_means = X.mean(axis=1)
    col_means = X.mean(axis=0)
    ss_total = ((X - grand_mean) ** 2).sum()
    ss_rows = k * ((row_means - grand_mean) ** 2).sum()
    ss_cols = n * ((col_means - grand_mean) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    df_rows = n - 1
    df_cols = k - 1
    df_err = (n - 1) * (k - 1)
    if df_err <= 0:
        return float("nan")
    ms_rows = ss_rows / df_rows
    ms_cols = ss_cols / df_cols
    ms_err = ss_err / df_err
    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    if denom == 0:
        return float("nan")
    return float((ms_rows - ms_err) / denom)


# ── pair table ──────────────────────────────────────────────────────────────


def _pair_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    n_paired = int(len(a))
    if n_paired == 0:
        return {
            "n_paired": 0, "mean_a": float("nan"), "sd_a": float("nan"),
            "mean_b": float("nan"), "sd_b": float("nan"),
            "mean_abs_diff": float("nan"),
            "cohen_kappa_quadratic": float("nan"),
            "spearman_rho": float("nan"),
            "pearson_r": float("nan"),
            "icc_2_1": float("nan"),
        }
    mean_a = float(a.mean())
    sd_a = float(a.std(ddof=1)) if n_paired > 1 else 0.0
    mean_b = float(b.mean())
    sd_b = float(b.std(ddof=1)) if n_paired > 1 else 0.0
    mad = float(np.abs(a - b).mean())
    kappa = quadratic_weighted_kappa(a.astype(int), b.astype(int), 10)
    if a.std() > 0 and b.std() > 0:
        try:
            rho = float(stats.spearmanr(a, b).correlation)
        except Exception:
            rho = float("nan")
        try:
            r = float(stats.pearsonr(a, b)[0])
        except Exception:
            r = float("nan")
    else:
        rho = float("nan")
        r = float("nan")
    icc = icc_2_1(np.column_stack([a, b]))
    return {
        "n_paired": n_paired,
        "mean_a": round(mean_a, 3),
        "sd_a": round(sd_a, 3),
        "mean_b": round(mean_b, 3),
        "sd_b": round(sd_b, 3),
        "mean_abs_diff": round(mad, 3),
        "cohen_kappa_quadratic": round(kappa, 3) if not np.isnan(kappa) else float("nan"),
        "spearman_rho": round(rho, 3) if not np.isnan(rho) else float("nan"),
        "pearson_r": round(r, 3) if not np.isnan(r) else float("nan"),
        "icc_2_1": round(icc, 3) if not np.isnan(icc) else float("nan"),
    }


def main() -> None:
    if not JUDGE_CSV.exists():
        print(f"ERROR: {JUDGE_CSV} not found. Run judge_merge_v2 first.")
        sys.exit(1)

    df = pd.read_csv(JUDGE_CSV)
    df = df[df["status"] == "ok"].copy()
    print(f"loaded {len(df)} ok-status rows")

    judges_present = [j for j in ("primary", "secondary", "tertiary")
                      if (df["judge_family"] == j).any()]
    print(f"  judges present: {judges_present}")

    judge_frames = {
        j: df[df["judge_family"] == j].set_index("response_id")
        for j in judges_present
    }
    for j, sub in judge_frames.items():
        print(f"  {j}: {len(sub)} rows")

    # All-judge intersection across responses present in every judge.
    paired_ids = None
    for j, sub in judge_frames.items():
        paired_ids = sub.index if paired_ids is None else paired_ids.intersection(sub.index)
    paired_ids = list(paired_ids) if paired_ids is not None else []
    print(f"  fully-paired (all judges): {len(paired_ids)}")

    rows: list[dict] = []
    pairs = list(combinations(judges_present, 2))

    for axis in AXES:
        # Pairwise rows.
        for ja, jb in pairs:
            a_full = judge_frames[ja].loc[paired_ids, axis].astype(float).to_numpy()
            b_full = judge_frames[jb].loc[paired_ids, axis].astype(float).to_numpy()
            mask = ~(np.isnan(a_full) | np.isnan(b_full))
            a = a_full[mask]
            b = b_full[mask]
            metrics = _pair_metrics(a, b)
            rows.append({
                "axis": axis,
                "judge_pair": f"{ja}_vs_{jb}",
                **metrics,
                "fleiss_kappa_all_judges": float("nan"),
                "icc_2_1_all_judges": float("nan"),
                "median_pairwise_spearman_all_judges": float("nan"),
            })

        # All-judge multi-rater row (only when 3+ judges present).
        if len(judges_present) >= 2:
            stack_cols = []
            for j in judges_present:
                stack_cols.append(
                    judge_frames[j].loc[paired_ids, axis].astype(float).to_numpy()
                )
            stack = np.column_stack(stack_cols)
            mask = ~np.isnan(stack).any(axis=1)
            stack = stack[mask]
            n_paired_all = int(stack.shape[0])
            fleiss = fleiss_kappa_quadratic(stack.astype(int), k_max=10) \
                if n_paired_all > 0 else float("nan")
            icc_all = icc_2_1(stack) if n_paired_all > 0 else float("nan")
            # Median pairwise Spearman across the available pairs.
            pair_rhos = []
            for i, j in combinations(range(stack.shape[1]), 2):
                ai, bi = stack[:, i], stack[:, j]
                if ai.std() > 0 and bi.std() > 0:
                    try:
                        pair_rhos.append(float(stats.spearmanr(ai, bi).correlation))
                    except Exception:
                        pass
            med_rho = float(np.median(pair_rhos)) if pair_rhos else float("nan")
            rows.append({
                "axis": axis,
                "judge_pair": f"all{len(judges_present)}",
                "n_paired": n_paired_all,
                "mean_a": float("nan"), "sd_a": float("nan"),
                "mean_b": float("nan"), "sd_b": float("nan"),
                "mean_abs_diff": float("nan"),
                "cohen_kappa_quadratic": float("nan"),
                "spearman_rho": float("nan"),
                "pearson_r": float("nan"),
                "icc_2_1": float("nan"),
                "fleiss_kappa_all_judges": round(fleiss, 3) if not np.isnan(fleiss) else float("nan"),
                "icc_2_1_all_judges": round(icc_all, 3) if not np.isnan(icc_all) else float("nan"),
                "median_pairwise_spearman_all_judges": round(med_rho, 3) if not np.isnan(med_rho) else float("nan"),
            })

    out = pd.DataFrame(rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"\nwrote {OUTPUT_CSV.relative_to(REPO_ROOT)} ({len(out)} rows)")
    print()

    # Console digest: pairwise κ and the all-judge κ side by side.
    print("Per-axis quadratic-weighted κ by pair (and Conger-style across all judges):")
    pivot = out.pivot_table(
        index="axis", columns="judge_pair",
        values="cohen_kappa_quadratic", aggfunc="first",
    )
    fk = out[out["judge_pair"].str.startswith("all")].set_index("axis")[
        "fleiss_kappa_all_judges"
    ]
    if not fk.empty:
        pivot["fleiss_kappa_all"] = fk
    print(pivot.round(3).to_string())


if __name__ == "__main__":
    main()
