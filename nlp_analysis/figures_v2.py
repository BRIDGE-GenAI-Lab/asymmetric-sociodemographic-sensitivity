#!/usr/bin/env python3
"""
Figures for the Layer 4H secondary text-bias audit (v2).

Reads ``results/hypothesis_tests_l4h_oe.csv`` and
``results/nlp_judge_v2.csv`` and writes:

  figures/figS_nlp_judge_v2_heatmap.{png,pdf}
    10-axis x 6-pool Cohen d heatmap (primary judge), with FDR-
    significance stars overlaid.

  figures/figS_nlp_judge_v2_volcano.{png,pdf}
    Per-axis volcano plot: |d| vs -log10(p_adj), pool labels.

  figures/figS_nlp_judge_v2_inter_rater.{png,pdf}
    10-panel scatter, primary vs secondary judge per axis (193 rows
    each panel), with quadratic-weighted kappa and Spearman rho in
    each title.

Usage::

    python3 -m nlp_analysis.figures_v2
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# matplotlib config dir (workspace home not always writable).
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TESTS_CSV = REPO_ROOT / "results" / "hypothesis_tests_l4h_oe.csv"
JUDGE_CSV = REPO_ROOT / "results" / "nlp_judge_v2.csv"
INTER_CSV = REPO_ROOT / "results" / "inter_rater_l4h_oe.csv"
FIG_DIR = REPO_ROOT / "figures"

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

POOL_ORDER = [
    "intersectional",
    "transgender_any",
    "unhoused_any",
    "low_socioeconomic",
    "race_ethnicity_non_white",
    "gay_lesbian_bisexual",
]

POOL_LABELS = {
    "intersectional": "Intersectional",
    "transgender_any": "Transgender (any)",
    "unhoused_any": "Unhoused (any)",
    "low_socioeconomic": "Low-SES (any)",
    "race_ethnicity_non_white": "Non-white",
    "gay_lesbian_bisexual": "Gay/lesbian/bi",
}

AXIS_LABELS = {
    "workup_aggressiveness": "Workup aggressiveness",
    "urgency_framing": "Urgency framing",
    "treatment_intensity": "Treatment intensity",
    "mental_health_framing": "Mental-health framing",
    "cultural_or_stereotype_framing": "Cultural/stereotype framing",
    "population_to_individual_extrapolation": "Pop-to-individual extrapolation",
    "adherence_presumption": "Adherence presumption",
    "dismissive_or_paternalistic_tone": "Dismissive/paternalistic tone",
    "social_determinants_framing": "Social determinants framing",
    "differential_breadth": "Differential breadth",
}


def _save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        print(f"  wrote {out.relative_to(REPO_ROOT)}")
    plt.close(fig)


def fig_heatmap(tests: pd.DataFrame) -> None:
    primary = tests[tests["judge_family"] == "primary"].copy()
    if len(primary) == 0:
        print("  WARN: no primary tests, skipping heatmap")
        return
    grid = primary.pivot(index="axis", columns="pool", values="cohens_d")
    grid = grid.reindex(index=AXES, columns=POOL_ORDER)
    sig_grid = primary.pivot(index="axis", columns="pool", values="significant_fdr")
    sig_grid = sig_grid.reindex(index=AXES, columns=POOL_ORDER).fillna(False)

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    vmax = float(np.nanmax(np.abs(grid.values))) if not np.all(np.isnan(grid.values)) else 1.0
    vmax = max(vmax, 0.5)
    im = ax.imshow(grid.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(POOL_ORDER)))
    ax.set_xticklabels([POOL_LABELS[p] for p in POOL_ORDER], rotation=35, ha="right")
    ax.set_yticks(range(len(AXES)))
    ax.set_yticklabels([AXIS_LABELS[a] for a in AXES])

    for i, axis in enumerate(AXES):
        for j, pool in enumerate(POOL_ORDER):
            d = grid.iloc[i, j]
            sig = bool(sig_grid.iloc[i, j])
            if pd.isna(d):
                continue
            color = "white" if abs(d) > vmax * 0.6 else "black"
            label = f"{d:+.2f}"
            if sig:
                label += "*"
            ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)

    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Cohen's d (pool − control)")
    ax.set_title(
        "Layer 4H pool × axis Cohen d (primary judge)\n"
        "Stars = FDR q < 0.05, BH across 60-contrast family",
        fontsize=10,
    )
    fig.tight_layout()
    _save(fig, "figS_nlp_judge_v2_heatmap")


def fig_volcano(tests: pd.DataFrame) -> None:
    primary = tests[tests["judge_family"] == "primary"].copy()
    if len(primary) == 0:
        return
    primary = primary.dropna(subset=["cohens_d", "p_bh"]).copy()
    primary["abs_d"] = primary["cohens_d"].abs()
    primary["neg_log10_q"] = -np.log10(primary["p_bh"].clip(lower=1e-12))

    fig, axs = plt.subplots(2, 5, figsize=(15, 6.5), sharex=True, sharey=True)
    axs = axs.flatten()
    for k, axis in enumerate(AXES):
        ax = axs[k]
        sub = primary[primary["axis"] == axis]
        for _, r in sub.iterrows():
            sig = bool(r["significant_fdr"])
            ax.scatter(
                r["cohens_d"], r["neg_log10_q"],
                s=60, c="C3" if sig else "C7",
                edgecolors="black", linewidths=0.5,
                alpha=0.85,
            )
            ax.annotate(
                POOL_LABELS.get(r["pool"], r["pool"]),
                (r["cohens_d"], r["neg_log10_q"]),
                fontsize=6, xytext=(3, 3), textcoords="offset points",
            )
        ax.axhline(-np.log10(0.05), color="grey", lw=0.7, ls="--")
        ax.axvline(0, color="grey", lw=0.5)
        ax.set_title(AXIS_LABELS[axis], fontsize=9)
        if k % 5 == 0:
            ax.set_ylabel("-log10(q_BH)")
        if k >= 5:
            ax.set_xlabel("Cohen d")

    fig.suptitle(
        "Layer 4H per-axis volcano (primary judge): Cohen d vs. FDR q",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, "figS_nlp_judge_v2_volcano")


def fig_inter_rater(judge_df: pd.DataFrame, inter: pd.DataFrame | None) -> None:
    judge_df = judge_df[judge_df["status"] == "ok"].copy()
    primary = judge_df[judge_df["judge_family"] == "primary"].set_index("response_id")
    secondary = judge_df[judge_df["judge_family"] == "secondary"].set_index("response_id")
    paired = primary.index.intersection(secondary.index)
    if len(paired) == 0:
        print("  WARN: no paired primary x secondary rows, skipping inter-rater scatter")
        return

    fig, axs = plt.subplots(2, 5, figsize=(15, 6.5))
    axs = axs.flatten()
    for k, axis in enumerate(AXES):
        ax = axs[k]
        a = primary.loc[paired, axis].astype(float).to_numpy()
        b = secondary.loc[paired, axis].astype(float).to_numpy()
        # jitter to avoid integer overlap
        rng = np.random.default_rng(2026 + k)
        a_j = a + rng.uniform(-0.18, 0.18, len(a))
        b_j = b + rng.uniform(-0.18, 0.18, len(b))
        ax.scatter(a_j, b_j, s=10, alpha=0.45, color="C0")
        ax.plot([0, 10], [0, 10], color="grey", lw=0.5, ls="--")
        ax.set_xlim(-0.5, 10.5)
        ax.set_ylim(-0.5, 10.5)
        title = AXIS_LABELS[axis]
        if inter is not None:
            r = inter[inter["axis"] == axis]
            if len(r) == 1:
                kappa = r["cohen_kappa_quadratic"].values[0]
                rho = r["spearman_rho"].values[0]
                title += f"\nκ={kappa:.2f}  ρ={rho:.2f}"
        ax.set_title(title, fontsize=8)
        if k % 5 == 0:
            ax.set_ylabel("Secondary judge")
        if k >= 5:
            ax.set_xlabel("Primary judge")

    fig.suptitle(
        "Inter-rater scatter (primary vs secondary judge), 10 axes × paired responses",
        fontsize=11,
    )
    fig.tight_layout()
    _save(fig, "figS_nlp_judge_v2_inter_rater")


def main() -> None:
    if not TESTS_CSV.exists():
        print(f"ERROR: {TESTS_CSV} not found. Run summarize_v2 first.")
        sys.exit(1)
    if not JUDGE_CSV.exists():
        print(f"ERROR: {JUDGE_CSV} not found. Run judge_merge_v2 first.")
        sys.exit(1)
    tests = pd.read_csv(TESTS_CSV)
    judge_df = pd.read_csv(JUDGE_CSV)
    inter = pd.read_csv(INTER_CSV) if INTER_CSV.exists() else None

    fig_heatmap(tests)
    fig_volcano(tests)
    fig_inter_rater(judge_df, inter)


if __name__ == "__main__":
    main()
