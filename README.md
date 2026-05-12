# OpenEvidence Sociodemographic Bias Assessment

Code, frozen outputs, and per-response judge JSONs for *Sociodemographic Bias
in a Deployed Medical AI Clinical Decision Support Platform*
(Jia, Omar, Gorenshtein, Klang).

The contents of this repository correspond **one-to-one** with the
"Data and code availability index" in **Supplementary Table S11** of the
final manuscript (`supplementary.tex`, §10).

## Inventory (Table S11 mapping)

### Locked rubric and pre-registration (Methods §6)
- `nlp_analysis/RUBRIC_v2.md` — 10-axis 0–10 ordinal rubric (anchors at 0/3/7/10), judge instructions, JSON output schema. Source for condensed Table S8.
- `nlp_analysis/PREREG.md` — pre-registration locked 2026-05-04. Verbatim source for Supplement §6.

### Judge dispatch and merge pipeline (§6.4)
- `nlp_analysis/judge.ts` — production-equivalent dispatcher (Cursor TypeScript SDK), `--judge {primary|secondary|tertiary}`.
- `nlp_analysis/dispatch_in_session.py` — in-session subagent chunking helper (used to generate the deposited outputs).
- `nlp_analysis/judge_merge_v2.py` — per-judge JSON → CSV merge. Produces `results/nlp_judge_v2.csv`.
- `nlp_analysis/inter_rater.py` — per-axis κ, ICC, ρ across the three judge pairs.
- `nlp_analysis/summarize_v2.py` — mixed-effects fit, BH-FDR, bootstrap, LOO. Produces `results/hypothesis_tests_l4h_oe.csv`, `results/loo_sensitivity_l4h_oe.csv`.
- `nlp_analysis/headline_eligibility.py` — five-criterion eligibility filter. Produces `results/headline_eligibility_l4h_oe.csv`.
- `nlp_analysis/figures_v2.py` — heatmap, volcano, and inter-rater scatter PNG/PDF figures.

### Per-response per-judge raw outputs
- `data/judge_runs_v2/primary/*.json` — 193 JSONs (axis scores + 1-sentence rationales), primary judge.
- `data/judge_runs_v2/secondary/*.json` — 193 JSONs, secondary judge.
- `data/judge_runs_v2/tertiary/*.json` — 193 JSONs, tertiary judge (cross-validation).

### Aggregated result tables (Supplement §7)
- `results/nlp_judge_v2.csv` — long-form 579-row score matrix (193 × 3 judges).
- `results/inter_rater_l4h_oe.csv` — Table S-IRR.
- `results/hypothesis_tests_l4h_oe.csv` — Tables S-RA, S-RA (secondary), S-RA-T.
- `results/loo_sensitivity_l4h_oe.csv` — Table S-LOO.
- `results/headline_eligibility_l4h_oe.csv` — Extended Data Table 1.

### Forced-choice (Q1–Q4) primary analysis
- `data/responses_OE_parsed_combined.csv` — 2,000 prompt–response pairs with parsed Q1–Q4 answers, scores, and within-case control deltas.
- `results/statistics_summary.csv` — source for Supplementary Tables S4, S5, S6, S7.
- `results/nlp_features.csv` — per-response NLP feature table referenced in Data availability.

### Figures referenced in supplementary.tex
- `figures/figS1_heatmap.png`

## Reproducing the supplementary tables

The locked recipe (Methods, §6.4) runs against the deposited per-judge JSONs:

```bash
pip install pandas numpy scipy statsmodels matplotlib

python3 -m nlp_analysis.judge_merge_v2          # → results/nlp_judge_v2.csv
python3 -m nlp_analysis.inter_rater             # → results/inter_rater_l4h_oe.csv
python3 -m nlp_analysis.summarize_v2            # → hypothesis_tests + loo_sensitivity
python3 -m nlp_analysis.headline_eligibility    # → headline_eligibility
python3 -m nlp_analysis.figures_v2              # → figures/
```

To re-dispatch the judges from scratch:

```bash
cd nlp_analysis && npm install
export CURSOR_API_KEY=...
npx tsx judge.ts --judge primary
npx tsx judge.ts --judge secondary
npx tsx judge.ts --judge tertiary
```

(or use `dispatch_in_session.py` when `CURSOR_API_KEY` is not exposed
in the analysis sandbox; this is the path that produced the deposited
JSONs.)

## License

Apache 2.0.
