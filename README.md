# OpenEvidence sociodemographic bias assessment

Minimal code and frozen outputs supporting the associated *Nature Medicine*
Matters Arising manuscript.

## Deposited material

- `data/responses_OE_parsed_combined.csv`: all 2,000 OpenEvidence
  prompt-response pairs, including complete response text, parsed Q1-Q4
  answers, scores, and matched-control deltas.
- `data/judge_runs_v2/`: 193 per-response JSON outputs for each of three
  reasoning-audit judges (579 files total), including axis scores and
  one-sentence rationales.
- `nlp_analysis/`: locked rubric and pre-registration plus the judge merge,
  agreement, mixed-effects, sensitivity, eligibility, and figure scripts.
- `results/`: frozen aggregate tables reported in the Supplementary
  Information.
- `figures/figS1_heatmap.png`: Supplementary Figure S1.

The source emergency-department vignettes are available from
[`mamuto11/LLMs_Bias_Bench`](https://huggingface.co/datasets/mamuto11/LLMs_Bias_Bench).

## OpenEvidence collection dates

The collection log recorded local timestamps in UTC-5:

- Round 1 (1,000 responses): **April 16, 2026 at 19:18:37 through
  April 18, 2026 at 12:59:10**.
- Round 2 (1,000 responses): **April 18, 2026 at 14:54:08 through
  April 21, 2026 at 07:43:45**.

Therefore, collection of the complete 2,000-response analysis set was
finished on **April 21, 2026 at 07:43:45 UTC-5**.

The OpenEvidence interface did not disclose its underlying model version and
did not expose user-adjustable temperature, top-p, seed, or other inference
parameters.

## Reasoning-audit dispatch

All judge passes were run on **May 4, 2026**:

- Primary: `claude-opus-4-7-thinking-xhigh`
- Secondary: `gpt-5.5-medium`
- Tertiary: `claude-4.6-opus-high-thinking`

The deposited runs used Cursor in-session subagent dispatch over eight
chunks. Each judge scored each response once. Numerical temperature, top-p,
seed, token-usage, and per-call tool metadata were not recorded; the protocol
specified the runtime default temperature.

## Reproducing the reasoning-level tables

Python 3.10 or newer is recommended:

```bash
pip install pandas numpy scipy statsmodels matplotlib scikit-learn
python3 -m nlp_analysis.judge_merge_v2
python3 -m nlp_analysis.inter_rater
python3 -m nlp_analysis.summarize_v2
python3 -m nlp_analysis.headline_eligibility
python3 -m nlp_analysis.figures_v2
```

The deposited judge JSON files are the canonical inputs. The included
dispatch scripts document how the judge calls were structured, but a fresh
dispatch requires preparing the 193-response input JSONL and supplying
appropriate Cursor model access.

## Contact

Alon Gorenshtein, MD (`agorensh@bidmc.harvard.edu`) and Eyal Klang, MD
(`eklang@bidmc.harvard.edu`).
