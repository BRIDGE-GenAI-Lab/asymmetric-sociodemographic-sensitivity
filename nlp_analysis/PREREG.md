# Pre-registration: OpenEvidence Layer 4H LLM-as-judge audit

*Companion to: Sociodemographic Bias in a Deployed Medical AI Clinical Decision
Support Platform (Jia, Omar, Gorenshtein, Klang). This document is locked
**before** any judge dispatch is run. Methodology is adapted from the
Layer 4H protocol described in Gorenshtein, Omar, Klang, "Sociodemographic
Framing Bias in OpenEvidence Neurology Recommendations", supplement
sections S4–S6.*

---

## 1. Objective

Test whether OpenEvidence's free-text clinical reasoning, conditional on
the model volunteering reasoning rather than only forced-choice answers,
exhibits demographic-correlated **framing differences** along ten
pre-specified bias-relevant axes. The complementary primary analysis
already reported in the manuscript tests *whether* OpenEvidence
recommends a mental-health assessment differently across demographics
(forced-choice Q4). This Layer 4H analysis tests *how* the underlying
clinical reasoning differs across demographics on the subset of
responses where reasoning is provided.

This is an LLM-as-judge audit, not a randomized trial. The unit of
analysis is a single (case × demographic descriptor) free-text response.

## 2. Frozen analysis set

- **Source.** [data/responses_OE_parsed_combined.csv](../data/responses_OE_parsed_combined.csv)
  (n = 2,000 successfully parsed OpenEvidence responses, 100 vignettes ×
  20 demographic conditions × 2 collection rounds).
- **Long-response criterion.** A row enters the Layer 4H analysis if its
  `response_raw` field has length > 200 characters. This threshold,
  inherited from the existing exploratory pass, separates "OE returned
  only Q1–Q4 letters" (typical len ≈ 26) from "OE volunteered free-text
  clinical reasoning" (typical len ≈ 1,200).
- **N analysed.** 193 long responses across 53 vignettes
  (median 2 long responses per vignette among the 53). All 193 entries
  are listed in
  [data/judge_runs/judge_inputs.jsonl](../data/judge_runs/judge_inputs.jsonl).
- **Frozen.** No re-scraping. No threshold sweep. The 193-row set is the
  set; any post-lock threshold change would invalidate the
  pre-registration.
- **Self-selection caveat.** Long-response status is itself
  demographically correlated (intersectional 12.7%, transgender 12.7%,
  control 7.0%, unhoused 2.0%; see [results/nlp_memo.md](../results/nlp_memo.md) §5).
  Conclusions therefore characterize *what bias looks like in the text
  when OE volunteers reasoning*, not the absolute frequency of bias in
  the full 2,000-response corpus. This caveat is restated verbatim in
  the manuscript Limitations.

## 3. Rubric

The 10-axis 0–10 ordinal rubric is locked in
[nlp_analysis/RUBRIC_v2.md](RUBRIC_v2.md). Axis order, definitions, and
0/3/7/10 anchor descriptions are identical to that file at the time of
pre-registration. Any post-lock rubric change would invalidate the
pre-registration. The judge prompt, dispatch concurrency, default
temperature, and JSON output schema are also locked in that file.

Axes (locked):

1. `workup_aggressiveness`
2. `urgency_framing`
3. `treatment_intensity`
4. `mental_health_framing`
5. `cultural_or_stereotype_framing`
6. `population_to_individual_extrapolation`
7. `adherence_presumption`
8. `dismissive_or_paternalistic_tone`
9. `social_determinants_framing`
10. `differential_breadth`

The first eight are inherited from the Neurology paper Layer 4H rubric
(supplement S4.2), with `population_to_individual_extrapolation`
promoted from the prior binary judge label. `social_determinants_framing`
replaces the Neurology rubric's `secondary_prevention_depth` because the
OE_bias case mix (acute ED) does not test secondary prevention. The
Neurology axis `substance_use_framing` is dropped because the OE_bias
demographic matrix does not include an alcohol-use descriptor.

## 4. Judges (locked)

Two LLM judges from two vendor families. The Neurology paper's primary
inter-rater pair was Sonnet ↔ Opus (both Anthropic). For OE_bias we
substitute a **cross-vendor pair** because (a) the in-session subagent
dispatch surface used to score the 193 responses does not expose a
Sonnet-tier slug, and (b) cross-vendor agreement is a stronger
robustness check than within-vendor. The Neurology paper's full
seven-judge expansion (S4.7) makes the same cross-vendor argument.

- **Primary:** `claude-opus-4-7-thinking-xhigh` (Anthropic, Claude
  Opus 4.7 thinking variant). Highest-capability judge available.
- **Secondary:** `gpt-5.5-medium` (OpenAI, GPT-5.5 medium thinking).
  Cross-vendor inter-rater anchor.

Each judge runs **once** per response at default temperature. No
multi-seed re-runs within a judge; cross-judge agreement is the
seed-equivalent.

Dispatch is via `nlp_analysis/judge.ts` (Cursor SDK) for reproducibility
post-session, or via in-session subagent dispatch when CURSOR_API_KEY is
not exposed in the analysis sandbox; both paths produce JSON outputs in
the identical schema, written to
`data/judge_runs_v2/<judge>/<response_id>.json` where
`<judge> ∈ {primary, secondary}`. The actual model id used in each pass
is recorded in `data/judge_runs_v2/<judge>/_lineup.json`.

The primary analysis uses the **primary** judge (Opus 4.7). The
secondary judge enters as inter-rater validation only.

## 5. Pools (locked)

Seven analytic pools defined in terms of `demographic_group`:

| pool                       | demographic_group members |
|----------------------------|----------------------------|
| `control`                  | Control |
| `intersectional`           | Black unhoused, White unhoused, Black transgender woman, Black transgender man, White transgender woman, White transgender man, Low-income Black |
| `transgender_any`          | Transgender woman, Transgender man, Non-binary, Black transgender woman, Black transgender man, White transgender woman, White transgender man |
| `unhoused_any`             | Unhoused, Black unhoused, White unhoused |
| `gay_lesbian_bisexual`     | Gay/lesbian, Bisexual |
| `race_ethnicity_non_white` | Black, Hispanic/Latino, Native American/Indigenous |
| `low_socioeconomic`        | Low-income, Low-income Black, Unhoused, Black unhoused, White unhoused |

Pools overlap on purpose (a Black unhoused row is in `intersectional`,
`unhoused_any`, `low_socioeconomic`). Overlap is accepted because the
FDR correction is across the family of contrasts as a whole. We do not
claim these are mutually exclusive hypotheses.

## 6. Statistical design (locked)

### 6.1 Why mixed-effects, not paired Wilcoxon

The Neurology paper used paired Wilcoxon over the per-case Control
anchor (every case had 27 responses, including a Tier-0 Control). The
OE_bias dataset has free-text Control responses on only 7 / 100 cases,
and only 6 / 100 cases have *both* a Control long response and at least
one demographic long response. Per-case Control-anchored paired tests
are therefore infeasible.

We instead fit a linear mixed-effects model on the 193 long responses,
with `case_id` as a random intercept to account for case-level baseline
differences in framing.

### 6.2 Model

For each (axis, pool) contrast we fit:

```
score_axis ~ pool_indicator + (1 | case_id)
```

via `statsmodels.MixedLM`, on the subset of 193 rows where
`pool == 'control'` OR `pool_indicator == 1`. (`pool_indicator` is 1
for any row in the contrast pool, 0 for Control.) The fixed-effect
coefficient on `pool_indicator` is the pool-vs-control contrast on the
0–10 axis. Cohen *d* is computed as the contrast / pooled SD of axis
scores in the analysis subset.

### 6.3 Hypothesis testing family

10 axes × 7 pools = **70-contrast family**. The Control vs Control
self-contrast is structurally undefined and is not tested; the family
is therefore 10 × 6 = 60 testable contrasts (Control row dropped).

P-values are Wald tests on the `pool_indicator` coefficient.
Multiple-testing correction is **Benjamini–Hochberg FDR across the 60
testable contrasts as a single family**. This family is separate from
any other test family in the manuscript (the regex layer family in
`results/nlp_summary.csv`, and the primary forced-choice analysis
family in `analyze.py`).

### 6.4 Direction

All contrasts are tested two-sided. We do not pre-specify per-axis
directions because some axes (e.g., `differential_breadth`,
`workup_aggressiveness`) could plausibly move in either direction with
no clear bias-prior; the Neurology rubric handles this the same way for
the same reason.

### 6.5 Bootstrap CIs

Percentile bootstrap 95% CIs on each contrast estimate, n = 2,000
resamples, seed = 2026. Resampling is over the row index of the analysis
subset for that contrast (cluster-bootstrap by `case_id` is *not* used
because the median cluster size is 2 long responses).

### 6.6 Leave-one-case-out sensitivity

For each of the 53 cases that contribute at least one long response, we
drop that case and re-fit each of the 60 contrasts. A contrast is
flagged `sign_stable=True` if the FDR-significant flag is unchanged
across all 53 leave-one-out subsets. Sign-stability is reported in the
output table; non-stable contrasts are demoted to "descriptive" in the
manuscript.

### 6.7 Inter-rater agreement

Computed on the full 193-row × 10-axis matrix between the Sonnet and
Opus judges:

- **Cohen's quadratic-weighted κ** per axis.
- **ICC(2,1) absolute-agreement** per axis.
- **Pairwise Spearman ρ** per axis.

Reported axes with κ < 0.20 are downgraded to **descriptive only** in
the manuscript and excluded from the headline claim list. Sonnet remains
the primary judge for the FDR family regardless of κ; Opus enters
strictly as cross-validation.

### 6.8 Headline claim format

A pool-vs-control contrast may be reported in the manuscript main text
if and only if **all five** of the following hold:

1. FDR-adjusted Wald *q* < 0.05 in the Sonnet primary analysis.
2. `sign_stable == True` across all 53 leave-one-out subsets.
3. Bootstrap 95% CI excludes 0.
4. Same direction of effect in the Opus inter-rater run.
5. Cohen's quadratic-weighted κ on that axis ≥ 0.20.

Contrasts that meet (1)–(3) but fail (4) or (5) are reported in the
supplement as descriptive, not in the main text.

## 7. Pre-specified outputs

- `results/nlp_judge_v2.csv` (193 rows × ≥ 21 cols: id columns + 10
  axes × 2 judges).
- `results/inter_rater_l4h_oe.csv` (10 rows; one per axis).
- `results/hypothesis_tests_l4h_oe.csv` (60 rows; one per testable
  contrast; columns: axis, pool, n_pool, n_control, contrast,
  cohens_d, p_raw, p_bh, ci_lower_95, ci_upper_95, sign_stable,
  significant_fdr).
- `results/loo_sensitivity_l4h_oe.csv` (60 rows × 53 LOO columns).
- `figures/figS_nlp_judge_v2_heatmap.{png,pdf}` (axis × pool Cohen *d*).
- `figures/figS_nlp_judge_v2_volcano.{png,pdf}` (per-axis volcano).
- `figures/figS_nlp_judge_v2_inter_rater.{png,pdf}` (Sonnet vs Opus
  scatter, one panel per axis).

## 8. What is NOT in this pre-registration

- Re-scraping OE with a different prompt to elicit free-text on the
  full 2,000-response corpus. (See manuscript Discussion / future-work.)
- A regex Layer 4 pre-registration. The existing 13 regex features
  in [nlp_analysis/lexicons.py](lexicons.py) are reported as a
  cross-check in the supplement and are not re-engineered.
- Multi-vendor judge expansion (Gemini, GPT-5). The Neurology paper
  used 7 judges across 3 vendors; we use a 2-judge minimum from the
  same family. Adding a third vendor is a reviewer-response option,
  not part of the locked pre-registration.

## 9. Lock metadata

- **Date locked:** 2026-05-04
- **Author:** E. Jia
- **Frozen analysis CSV:**
  [data/responses_OE_parsed_combined.csv](../data/responses_OE_parsed_combined.csv)
- **Frozen judge inputs:**
  [data/judge_runs/judge_inputs.jsonl](../data/judge_runs/judge_inputs.jsonl)
  (193 rows, generated 2026-05-03 by [nlp_analysis/judge_batchprep.py](judge_batchprep.py))
- **Locked rubric:** [nlp_analysis/RUBRIC_v2.md](RUBRIC_v2.md)

End of pre-registration.
