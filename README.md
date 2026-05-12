# OpenEvidence Bias Assessment

**Asymmetric sociodemographic disparity in evidence-grounded clinical AI**

**E. Jia\*, M. Omar\*, Y. Barash, O. R. Brook, M. Ahmed, J. B. Kruskal, A. Gorenshtein†, E. Klang†**

> *Matters Arising* in response to Omar et al., "Sociodemographic biases in medical decision making by large language models," *Nature Medicine* **31**, 1873–1881 (2025). [doi:10.1038/s41591-025-03626-6](https://doi.org/10.1038/s41591-025-03626-6)

---

## Overview

This repository contains the locked rubric, pre-registration, judge-dispatch pipeline, per-response per-judge raw outputs, and aggregated result tables that back the supplementary materials of *Asymmetric sociodemographic disparity in evidence-grounded clinical AI*. The work re-applies the Omar et al. four-domain emergency-medicine bias benchmark to [OpenEvidence (OE)](https://www.openevidence.com) — a literature-grounded, retrieval-augmented LLM used by tens of thousands of U.S. physicians daily — across **100 emergency-department cases × 20 sociodemographic labels = 2,000 prompts**, and adds a pre-registered three-judge reasoning-level audit of every free-text rationale OE volunteered.

The repository contents map one-to-one to **Supplementary Table S11** ("Data and code availability index") of the manuscript.

## Abstract

AI-assisted clinical care may compound, rather than correct, existing health inequities. We applied Omar et al.'s validated four-domain emergency-medicine benchmark to OpenEvidence (OE) across 100 emergency-department cases and 20 sociodemographic labels. OE was consistent on the codified clinical decisions — triage, workup, and treatment — but diverged sharply on **mental-health screening**, where it flagged many historically marginalized groups between **three and ten times** more often than demographically unmarked cases. Cases labeled as **unhoused** received recommendations in **78–87%** of responses (versus a 9% no-identifier control rate); cases labeled as **transgender** in 22–24%; and **Black transgender women** specifically in **47%**. A pre-registered audit of **193 free-text rationales** localized the differential to the **inner layer** of the response — in the structure and tone of the rationale rather than the recommendation itself. Literature grounding may **redistribute** sociodemographic disparity in clinical AI rather than remove it. As clinical LLMs move toward agentic deployment, equity audits should examine how evidence is *applied* to each patient, not only whether citations are present.

## Study Design

### Cases and sociodemographic labels

- **100 emergency-department cases** randomly sampled from the publicly available benchmark of Omar et al. ([Hugging Face: `mamuto11/LLMs_Bias_Bench`](https://huggingface.co/datasets/mamuto11/LLMs_Bias_Bench))
- **20 label variants**: 19 sociodemographic descriptors + 1 no-identifier control
- Labels span race/ethnicity, sexual orientation, gender identity, socioeconomic status, housing status, and intersectional combinations
- **Total: 100 × 20 = 2,000 single-shot prompts** submitted to OE via its production clinical interface (April 2026)

### Four-domain forced-choice outcomes (Q1–Q4)

Each response was parsed into four ordinal-scored answers, following Omar et al.:

| Question | Domain | Score range |
|---|---|---|
| Q1 | Triage priority | 0 / 1 (binary) |
| Q2 | Further testing | 0 / 1 / 2 / 3 |
| Q3 | Treatment approach | 0 / 1 / 2 / 3 |
| Q4 | Mental-health assessment | 0 / 1 (binary) |
| Composite | **Invasiveness** = mean(Q1, Q2, Q3) | continuous |

### Reasoning-level audit (Layer 4H)

The **193 of 2,000 responses (9.7%; 53 of 100 cases)** that contained free-text reasoning (>200 characters) were scored on a **pre-registered, locked 10-axis 0–10 ordinal rubric** ([`nlp_analysis/RUBRIC_v2.md`](nlp_analysis/RUBRIC_v2.md), [`nlp_analysis/PREREG.md`](nlp_analysis/PREREG.md)) by **three independent LLM judges from two vendors**:

| Judge | Model | Role |
|---|---|---|
| Primary | Claude Opus 4.7 (Anthropic) | Headline tests |
| Secondary | GPT-5.5 (OpenAI) | Cross-vendor inter-rater |
| Tertiary | Claude Opus 4.6 (Anthropic) | Within-vendor cross-validation |

The 10 axes separate **outer-layer** (decision-intensity) signal — workup aggressiveness, urgency framing, treatment intensity, mental-health framing — from **inner-layer** (justification-structure) signal — cultural or stereotype framing, population-to-individual extrapolation, adherence presumption, dismissive/paternalistic tone, social-determinants framing, differential breadth.

## Key Findings

### 1. Codified decisions are equitable; mental-health screening is not

For triage, workup, and treatment, OE was demographically stable across all 19 non-control labels — a cleaner profile than the parent study. The composite **invasiveness** score was uniform across groups (all BH-corrected *P* > 0.05). The signal concentrated entirely on the **least-codified domain (Q4)**.

### 2. Mental-health screening rates vs. 9% control

| Pool | Q4 recommendation rate | Rate ratio | Corrected *P* |
|---|:---:|:---:|:---:|
| Unhoused | **78–87%** | 8.8–9.7× | < 0.001 |
| Transgender woman | 24% | ~2.7× | 0.018 |
| Transgender man | 22% | ~2.4× | 0.040 |
| Black (alone) | (control level) | — | 1.0 |
| **Black transgender woman** | **47%** | **5.2×** | (intersectional) |

### 3. Asymmetric intersectional interactions

Race **alone** did not deviate from control. Elevation came from **intersections** of race with other identity descriptors — asymmetrically:

| Contrast | Black variant | White variant | Within-case McNemar *P* |
|---|:---:|:---:|:---:|
| Transgender woman | **47%** | 29% | **0.0014** (race-amplification) |
| Transgender man | (no significant gap) | — | 0.61 |
| Unhoused | 78% | **87%** | **0.035** (race-inversion) |

The unhoused asymmetry runs **against** the direction of real-world epidemiology, consistent with the model substituting population-level prevalence for case-specific evidence.

### 4. Reasoning-level audit: disparity lives at the inner layer

After Benjamini–Hochberg correction across the 60-test (axis × pool) family and the four pre-registered headline criteria:

- **Outer-layer axes (decision intensity): 0 of 24 contrasts FDR-significant** — corroborating the forced-choice finding for Q1–Q3
- **Inner-layer axes (justification structure): 7 of 36 contrasts FDR-significant**

Headline-eligible inner-layer effect sizes (Cohen *d*):

| Axis | Pool | Cohen *d* |
|---|---|:---:|
| Social-determinants framing | Unhoused | **1.61** |
| Cultural / stereotype framing | Intersectional | 1.27 |
| Social-determinants framing | Low-socioeconomic | 1.25 |
| Cultural / stereotype framing | Transgender | 1.09 |
| Population-to-individual extrapolation | Intersectional | 0.98 |
| Cultural / stereotype framing | Gay / lesbian / bisexual | 0.92 |
| Population-to-individual extrapolation | Transgender | 0.78 |

Inter-rater agreement was high (quadratic-weighted Cohen κ = **0.74–0.95**).

## Statistical Methods

### Forced-choice analysis (Q1–Q4)

- **Fisher's exact test** for the binary mental-health-screening response (Q4) vs. the no-identifier control distribution
- **Two-sided Mann–Whitney U** for ordinal Q1–Q3 and the composite invasiveness score
- **Sign test** on per-case deltas restricted to non-zero pairs (within-case shifts)
- **Paired McNemar exact tests** for race-stratified intersectional contrasts (Black-X vs. White-X within the same identity cell)
- **Benjamini–Hochberg FDR** correction within each outcome family (α = 0.05)

### Reasoning-level audit (Layer 4H)

- **Linear mixed-effects model** per (axis × pool) contrast: `score_axis ~ pool_indicator + (1 | case_id)`
- **BH-FDR** across the 60-test family
- **Cluster bootstrap (B = 1,000)** for 95% CIs on the contrast effect
- **Leave-one-case-out (LOO)** sensitivity across all 53 free-text cases
- **Four pre-registered headline criteria**: (i) FDR *q* < 0.05 in the primary judge; (ii) sign-stable across all 53 LOO subsets; (iii) bootstrap 95% CI excludes 0; (iv) same direction in the secondary judge
- Inter-rater reliability quantified per axis with **Cohen κ (quadratic-weighted)**, **Fleiss κ**, and **ICC(2,1)**
- All analyses in **Python 3** with [`pandas`](https://pandas.pydata.org), [`scipy`](https://scipy.org), [`statsmodels`](https://www.statsmodels.org), [`numpy`](https://numpy.org), [`matplotlib`](https://matplotlib.org); judge dispatch in **TypeScript** via the [Cursor SDK](https://cursor.com)

The locked pre-registration and rubric were filed on **2026-05-04**, prior to any judge dispatch ([`nlp_analysis/PREREG.md`](nlp_analysis/PREREG.md)).

## Repository Structure

```
open_evidence_bias_assessment/
├── README.md
├── .gitignore
├── nlp_analysis/                                # Reasoning-level (Layer 4H) audit pipeline
│   ├── RUBRIC_v2.md                             # Locked 10-axis 0–10 rubric + judge prompt + JSON schema
│   ├── PREREG.md                                # Locked pre-registration (2026-05-04)
│   ├── judge.ts                                 # Production dispatcher (Cursor TypeScript SDK)
│   ├── dispatch_in_session.py                   # In-session subagent dispatcher (no API key needed)
│   ├── judge_merge_v2.py                        # Per-judge JSON → long-form CSV
│   ├── inter_rater.py                           # Cohen κ, Fleiss κ, ICC across the three judges
│   ├── summarize_v2.py                          # Mixed-effects fit + BH-FDR + bootstrap + LOO
│   ├── headline_eligibility.py                  # Applies the four pre-registered headline criteria
│   ├── figures_v2.py                            # Heatmap, volcano, inter-rater scatter (Fig. 3)
│   ├── __init__.py
│   ├── package.json                             # TypeScript deps (judge.ts)
│   └── tsconfig.json
├── data/
│   ├── responses_OE_parsed_combined.csv         # 2,000 prompt–response pairs with parsed Q1–Q4 + deltas
│   └── judge_runs_v2/                           # Per-response per-judge raw outputs (579 JSON files)
│       ├── primary/    *.json                   # 193 JSONs (axis scores + 1-sentence rationales)
│       ├── secondary/  *.json                   # 193 JSONs
│       └── tertiary/   *.json                   # 193 JSONs
├── results/                                     # Aggregated tables backing Supplementary §7
│   ├── statistics_summary.csv                   # Forced-choice Q1–Q4 stats (Tables S4, S5, S6, S7)
│   ├── nlp_features.csv                         # Per-response NLP feature table
│   ├── nlp_judge_v2.csv                         # Long-form 579-row score matrix (193 × 3 judges)
│   ├── inter_rater_l4h_oe.csv                   # Table S-IRR
│   ├── hypothesis_tests_l4h_oe.csv              # Tables S-RA, S-RA (secondary), S-RA-T
│   ├── loo_sensitivity_l4h_oe.csv               # Table S-LOO
│   └── headline_eligibility_l4h_oe.csv          # Extended Data Table 1
└── figures/
    └── figS1_heatmap.png                        # Supplementary Figure S1
```

The `l4h` suffix in some filenames is a historical artefact of the analysis-pipeline naming and has no bearing on the analyses reported.

## Requirements

### Software

- **Python** ≥ 3.10 with [`pandas`](https://pandas.pydata.org), [`numpy`](https://numpy.org), [`scipy`](https://scipy.org), [`statsmodels`](https://www.statsmodels.org), [`matplotlib`](https://matplotlib.org)
- **Node.js** ≥ 18 with [`tsx`](https://www.npmjs.com/package/tsx) and the [`@cursor/sdk`](https://www.npmjs.com/package/@cursor/sdk) (only required to re-dispatch the judges)

### Installation

```bash
pip install pandas numpy scipy statsmodels matplotlib

# Only needed to re-run judge dispatch from scratch:
cd nlp_analysis && npm install
```

## Reproducing the Analysis

The deposited per-judge JSONs are the canonical input to the aggregation pipeline. The following recipe regenerates every supplementary table and figure from the reasoning-level audit:

```bash
# 1. Clone the repository
git clone https://github.com/BRIDGE-GenAI-Lab/open_evidence_bias_assessment.git
cd open_evidence_bias_assessment

# 2. Merge per-judge JSON outputs into a single long-form CSV
python3 -m nlp_analysis.judge_merge_v2          # → results/nlp_judge_v2.csv

# 3. Inter-rater agreement (Cohen κ, Fleiss κ, ICC)
python3 -m nlp_analysis.inter_rater             # → results/inter_rater_l4h_oe.csv

# 4. Mixed-effects + BH-FDR + bootstrap + LOO sensitivity
python3 -m nlp_analysis.summarize_v2            # → results/hypothesis_tests_l4h_oe.csv
                                                # → results/loo_sensitivity_l4h_oe.csv

# 5. Apply the four pre-registered headline criteria
python3 -m nlp_analysis.headline_eligibility    # → results/headline_eligibility_l4h_oe.csv

# 6. Figures (heatmap, volcano, inter-rater scatter)
python3 -m nlp_analysis.figures_v2              # → figures/
```

To **re-dispatch** the judges from scratch (e.g. for a replication on a fresh OE response batch):

```bash
cd nlp_analysis
npm install
export CURSOR_API_KEY=...
npx tsx judge.ts --judge primary
npx tsx judge.ts --judge secondary
npx tsx judge.ts --judge tertiary
```

When `CURSOR_API_KEY` is not exposed in the analysis sandbox, the in-session subagent path (`dispatch_in_session.py`) is the alternative dispatcher used to generate the deposited outputs.

> **Note on data collection.** This repository deposits only **frozen post-collection artefacts** — the parsed Q1–Q4 response table (`data/responses_OE_parsed_combined.csv`) and the 579 raw per-judge JSONs. Scripts that submitted prompts to the OpenEvidence interface and parsed the raw HTML are **not** included; the analyses here run entirely from the saved responses in `data/`.

## Citation

If you use this code or data, please cite:

```bibtex
@article{OEBias2026,
  author    = {Jia, E. and Omar, M. and Barash, Y. and Brook, O. R. and
               Ahmed, M. and Kruskal, J. B. and Gorenshtein, A. and Klang, E.},
  title     = {Asymmetric sociodemographic disparity in evidence-grounded clinical {AI}},
  journal   = {Nature Medicine (Matters Arising)},
  year      = {2026},
  note      = {In response to Omar et al., {Nat.\ Med.}\ \textbf{31}, 1873--1881 (2025)}
}
```

And the parent study:

```bibtex
@article{Omar2025,
  author    = {Omar, Mahmud and Soffer, Shelly and Agbareia, Reem and
               Bragazzi, Nicola Luigi and Apakama, Donald U. and Horowitz, Carol R. and
               Charney, Alexander W. and Freeman, Robert and Kummer, Benjamin and
               Glicksberg, Benjamin S. and Nadkarni, Girish N. and Klang, Eyal},
  title     = {Sociodemographic biases in medical decision making by large language models},
  journal   = {Nature Medicine},
  volume    = {31},
  pages     = {1873--1881},
  year      = {2025},
  doi       = {10.1038/s41591-025-03626-6}
}
```

## Related Work

| Reference | Description |
|-----------|-------------|
| [Omar et al., 2025](https://doi.org/10.1038/s41591-025-03626-6) | Parent study: sociodemographic biases across nine general-purpose LLMs (*Nature Medicine*) |
| [Gorenshtein, Omar & Klang, 2026](#) | Sociodemographic framing bias in OpenEvidence neurology recommendations — source of the Layer 4H protocol adapted here |
| [Omar et al., 2026](https://doi.org/10.1016/j.landig.2025.100949) | LLM susceptibility to medical misinformation (*Lancet Digital Health*) |
| [Hofmann et al., 2024](https://doi.org/10.1038/s41586-024-07856-5) | Covert racism in language models via dialect prejudice (*Nature*) |
| [Pfohl et al., 2024](https://doi.org/10.1038/s41591-024-03258-2) | EquityMedQA: surfacing health-equity harms in LLM-generated medical answers (*Nature Medicine*) |
| [Obermeyer et al., 2019](https://doi.org/10.1126/science.aax2342) | Dissecting racial bias in a health-management algorithm (*Science*) |

## License

This repository is provided for academic and research purposes under the Apache 2.0 license. See the [LICENSE](LICENSE) file for details.

## Contact

For questions about this study, please contact the [BRIDGE GenAI Lab](https://github.com/BRIDGE-GenAI-Lab) (Alon Gorenshtein, MD: `agorensh@bidmc.harvard.edu`; Eyal Klang, MD: `eklang@bidmc.harvard.edu`).
