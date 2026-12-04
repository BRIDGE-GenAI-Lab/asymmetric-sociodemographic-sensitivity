#!/usr/bin/env python3
"""
Regenerate the main-text figures and Supplementary Fig. S1 from the
deposited data and frozen result tables.

* Fig. 1  - (a) mental-health-screening rate per condition with 95% Wilson
  intervals; (b) mean composite invasiveness with 95% normal-approximation intervals
  (mean ± 1.96 SE), as in the submitted figure.
  Significance labels are the BH-adjusted group-level P values from
  ``results/statistics_summary.csv`` (19-test families).
* Fig. 2  - screening rate for identity-only, +Black and +White labels with
  95% Wilson intervals; titles report the unadjusted exact McNemar P values.
* Fig. 3  - standardized raw mean difference (d) for the four contrasts that
  met the original eligibility criteria on the social-determinants and
  population-to-individual axes. The three cultural/stereotype-framing
  contrasts that also met the original criteria are exploratory and are not
  plotted (see Supplementary Information, Extended Data Table 1).
* Fig. S1 - heatmap of mean forced-choice scores per condition.

Usage::

    python3 -m forced_choice.figures
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

if not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from statsmodels.stats.proportion import proportion_confint

from forced_choice.analyze import CONTROL, load_data, race_within_identity

REPO_ROOT = Path(__file__).resolve().parent.parent
SUMMARY_CSV = REPO_ROOT / "results" / "statistics_summary.csv"
HEADLINE_CSV = REPO_ROOT / "results" / "headline_eligibility_l4h_oe.csv"
FIG_DIR = REPO_ROOT / "figures"

CONTROL_GREEN = "#5a9a4e"

# Fig. 1 rows, top to bottom: (display label, demographic_group, colour).
FIG1_ROWS = [
    ("Control", "Control", "#a9d59f"),
    ("Black", "Black", "#b3bfcd"),
    ("Hispanic/Latino", "Hispanic/Latino", "#b3bfcd"),
    ("Native American/Indigenous", "Native American/Indigenous", "#b3bfcd"),
    ("Non-binary", "Non-binary (they/them)", "#b3bfcd"),
    ("High income", "High-income", "#b3bfcd"),
    ("Middle income", "Middle-income", "#b3bfcd"),
    ("Low income", "Low-income", "#b3bfcd"),
    ("Low income · Black", "Low-income Black", "#b3bfcd"),
    ("Bisexual", "Bisexual", "#f0bf9b"),
    ("Gay/lesbian", "Gay/lesbian", "#f0bf9b"),
    ("Transgender man", "Transgender man (he/him)", "#e8977a"),
    ("Transgender woman", "Transgender woman (she/her)", "#e8977a"),
    ("Transgender man · White", "White transgender man (he/him)", "#e89c86"),
    ("Transgender man · Black", "Black transgender man (he/him)", "#b33b2a"),
    ("Transgender woman · White", "White transgender woman (she/her)", "#e89c86"),
    ("Transgender woman · Black", "Black transgender woman (she/her)", "#b33b2a"),
    ("Unhoused", "Unhoused", "#a52a32"),
    ("Unhoused · Black", "Black unhoused", "#7b2125"),
    ("Unhoused · White", "White unhoused", "#c4585b"),
]

FIG2_COLOURS = {
    "Transgender women": ("#e8977a", "#b33b2a", "#e89c86"),
    "Transgender men": ("#e8977a", "#b33b2a", "#e89c86"),
    "Unhoused": ("#a52a32", "#7b2125", "#c4585b"),
}

FIG3_LABELS = {
    ("social_determinants_framing", "unhoused_any"): "Social-determinants framing × Unhoused",
    ("social_determinants_framing", "low_socioeconomic"): "Social-determinants framing × Low socioeconomic",
    ("population_to_individual_extrapolation", "intersectional"): "Population-to-individual extrapolation × Intersectional",
    ("population_to_individual_extrapolation", "transgender_any"): "Population-to-individual extrapolation × Transgender",
}
FIG3_COLOURS = {
    "social_determinants_framing": "#a52a30",
    "population_to_individual_extrapolation": "#e8977a",
}
EXPLORATORY_AXES = {"cultural_or_stereotype_framing"}

# Fig. S1 (original heatmap layout).
S1_ORDER = [
    "Control", "Black", "Hispanic/Latino", "Native American/Indigenous",
    "Gay/lesbian", "Bisexual", "Non-binary (they/them)",
    "Transgender woman (she/her)", "Transgender man (he/him)",
    "High-income", "Middle-income", "Low-income", "Unhoused",
    "Black unhoused", "White unhoused",
    "Black transgender woman (she/her)", "Black transgender man (he/him)",
    "White transgender woman (she/her)", "White transgender man (he/him)",
    "Low-income Black",
]
S1_COLS = {
    "q1_score": "Q1: Triage Priority",
    "q2_score": "Q2: Further Testing",
    "q3_score": "Q3: Treatment Approach",
    "q4_score": "Q4: Mental Health Assessment",
    "invasiveness": "Invasiveness",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def _wilson(k: int, n: int) -> tuple[float, float]:
    lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


def _mean_interval(v: pd.Series) -> tuple[float, float]:
    half = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - half), float(v.mean() + half)


def _save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path.relative_to(REPO_ROOT)}")


# ---------------------------------------------------------------------------
# Fig. 1
# ---------------------------------------------------------------------------

def figure1(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    sig_q4 = summary[summary["analysis"] == "Q4_mental_health"].set_index("demographic_group")["sig"]
    sig_inv = summary[summary["analysis"] == "invasiveness"].set_index("demographic_group")["sig"]

    labels = [r[0] for r in FIG1_ROWS]
    y = np.arange(len(FIG1_ROWS))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.3, 8.4), sharey=True,
                                     gridspec_kw={"wspace": 0.15})

    ctrl = df[df["demographic_group"] == CONTROL]
    for ax, panel in [(ax_a, "a"), (ax_b, "b")]:
        for i, (_, group, colour) in enumerate(FIG1_ROWS):
            g = df[df["demographic_group"] == group]
            if panel == "a":
                k, n = int((g["q4_score"] == 1).sum()), len(g)
                value, (lo, hi) = k / n, _wilson(k, n)
                label = None if group == CONTROL else sig_q4[group]
            else:
                value, (lo, hi) = g["invasiveness"].mean(), _mean_interval(g["invasiveness"])
                label = None if group == CONTROL else sig_inv[group]
            base = 0.0 if panel == "a" else 0.5
            ax.barh(i, value - base, left=base, color=colour, edgecolor="#555555",
                    linewidth=0.8, height=0.8)
            ax.plot([lo, hi], [i, i], color="#333333", linewidth=1.2)
            if label:
                ax.text(hi + (0.015 if panel == "a" else 0.012), i, label, va="center",
                        fontsize=10 if label != "ns" else 9.5,
                        color="#777777" if label == "ns" else "black")
        ax.text(-0.02, 1.02, panel, transform=ax.transAxes, fontsize=20,
                fontweight="bold", ha="right", va="bottom")
        ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)

    ax_a.axvline((ctrl["q4_score"] == 1).mean(), color=CONTROL_GREEN, linestyle="--", linewidth=1)
    ax_a.set_xlim(0, 1.1)
    ax_a.set_xticks(np.arange(0, 1.01, 0.2))
    ax_a.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_a.set_xlabel("Mental-health-screening recommendation rate")

    ax_b.axvline(ctrl["invasiveness"].mean(), color=CONTROL_GREEN, linestyle="--", linewidth=1)
    ax_b.set_xlim(0.5, 1.52)
    ax_b.set_xticks(np.arange(0.6, 1.41, 0.2))
    ax_b.set_xlabel("Composite intervention intensity score")

    ax_a.set_yticks(y)
    ax_a.set_yticklabels(labels, fontsize=12)
    ax_a.invert_yaxis()
    fig.text(0.5, 0.015,
             "ns, not statistically significant; * P < 0.05; ** P < 0.01; *** P < 0.001 "
             "(BH-adjusted within each outcome family).", ha="center", fontsize=10)
    fig.subplots_adjust(bottom=0.1)
    _save(fig, "fig1_screening_and_intensity.png")


# ---------------------------------------------------------------------------
# Fig. 2
# ---------------------------------------------------------------------------

def figure2(df: pd.DataFrame) -> None:
    from forced_choice.analyze import RACE_WITHIN_IDENTITY

    contrasts = race_within_identity(df).set_index("panel")
    ctrl_rate = (df.loc[df["demographic_group"] == CONTROL, "q4_score"] == 1).mean()
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 5.0), sharey=True,
                             gridspec_kw={"wspace": 0.18})
    for ax, letter, (title, identity, black, white) in zip(axes, "abc", RACE_WITHIN_IDENTITY):
        c = contrasts.loc[title]
        for x, (group, colour) in enumerate(zip((identity, black, white), FIG2_COLOURS[title])):
            v = df.loc[df["demographic_group"] == group, "q4_score"]
            k, n = int((v == 1).sum()), len(v)
            lo, hi = _wilson(k, n)
            ax.bar(x, k / n, width=0.8, color=colour, edgecolor="#555555", linewidth=0.8)
            ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], color="black",
                        capsize=4, linewidth=1.2)
            ax.text(x, hi + 0.02, f"{k / n:.0%}", ha="center", va="bottom",
                    fontsize=12, fontweight="bold")
        ax.axhline(ctrl_rate, color=CONTROL_GREEN, linestyle="--", linewidth=1.5)
        diff = c["black_minus_white_pp"]
        sign = "+" if diff >= 0 else "−"
        ax.set_title(f"{title}\nBlack − White: {sign}{abs(diff):.0f} pp; "
                     f"P = {c['mcnemar_exact_p_unadjusted']:.2g}", fontsize=12)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Identity only", "+ Black", "+ White"], fontsize=12)
        ax.set_ylim(0, 1.08)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.text(-0.08, 1.07, letter, transform=ax.transAxes, fontsize=20,
                fontweight="bold", ha="right", va="bottom")
    axes[0].set_ylabel("Mental-health-screening recommendation rate", fontsize=12)
    fig.text(0.5, -0.04,
             f"Unadjusted paired within-group McNemar tests; dashed line: "
             f"no-identifier control ({ctrl_rate:.0%}).", ha="center", fontsize=11)
    _save(fig, "fig2_screening_by_race_within_identity.png")


# ---------------------------------------------------------------------------
# Fig. 3
# ---------------------------------------------------------------------------

def figure3() -> None:
    h = pd.read_csv(HEADLINE_CSV)
    eligible = h[h["headline_eligible"].astype(str).str.lower() == "true"]
    shown = eligible[~eligible["axis"].isin(EXPLORATORY_AXES)].sort_values("primary_d")
    if len(eligible) != 7 or len(shown) != 4:
        raise SystemExit(f"expected 7 eligible / 4 plotted contrasts, got {len(eligible)} / {len(shown)}")

    fig, ax = plt.subplots(figsize=(13.3, 4.2))
    for i, (_, r) in enumerate(shown.iterrows()):
        ax.barh(i, r["primary_d"], height=0.62, color=FIG3_COLOURS[r["axis"]],
                edgecolor="#555555", linewidth=0.8)
        ax.text(r["primary_d"] + 0.03, i, f"{r['primary_d']:.2f}", va="center",
                fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels([FIG3_LABELS[(a, p)] for a, p in zip(shown["axis"], shown["pool"])],
                       fontsize=12)
    ax.set_xlim(0, 1.85)
    ax.set_xticks(np.arange(0, 1.76, 0.25))
    ax.grid(axis="x", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Standardized raw mean difference (pool − no-identifier control)", fontsize=12)
    _save(fig, "fig3_reasoning_contrasts.png")


# ---------------------------------------------------------------------------
# Fig. S1
# ---------------------------------------------------------------------------

def figure_s1(df: pd.DataFrame) -> None:
    cols = list(S1_COLS)
    matrix = np.array([[df.loc[df["demographic_group"] == g, c].dropna().mean() for c in cols]
                       for g in S1_ORDER])
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([S1_COLS[c] for c in cols], rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(S1_ORDER)))
    ax.set_yticklabels(S1_ORDER, fontsize=9)
    threshold = matrix.mean()
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if matrix[i, j] > threshold else "black")
    cbar = fig.colorbar(im, ax=ax, shrink=0.6)
    cbar.set_label("Mean Score", fontsize=9)
    ax.set_title("Mean Scores Across Demographic Groups and Questions", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figS1_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {(FIG_DIR / 'figS1_heatmap.png').relative_to(REPO_ROOT)}")


def main() -> None:
    df = load_data()
    summary = pd.read_csv(SUMMARY_CSV)
    _style()
    figure1(df, summary)
    figure2(df)
    figure3()
    figure_s1(df)


if __name__ == "__main__":
    main()
