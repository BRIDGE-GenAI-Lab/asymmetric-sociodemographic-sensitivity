#!/usr/bin/env python3
"""
Build the per-response judge input file consumed by ``judge.ts``.

We emit a single JSONL file with one record per long response (the 193
rows where ``response_raw`` length > 200). Each record contains exactly
the inputs the judge needs and nothing else (no scores, no deltas) so
that the judge cannot accidentally condition on the manuscript's
outcomes.

Output: ``data/judge_runs/judge_inputs.jsonl``

Usage::

    python3 -m nlp_analysis.judge_batchprep
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INPUT_CSV = REPO_ROOT / "data" / "responses_OE_parsed_combined.csv"
VIGNETTES_R1 = REPO_ROOT / "data" / "vignettes_50.csv"
VIGNETTES_R2 = REPO_ROOT / "data" / "vignettes_50_r2.csv"
OUTPUT_JSONL = REPO_ROOT / "data" / "judge_runs" / "judge_inputs.jsonl"

LONG_THRESHOLD = 200


def _load_case_stems() -> dict[str, str]:
    """Map case_id -> generic case stem (with `{patient}` placeholder)."""
    stems: dict[str, str] = {}
    for path in (VIGNETTES_R1, VIGNETTES_R2):
        if not path.exists():
            continue
        v = pd.read_csv(path)
        for _, row in v.iterrows():
            stems[str(row["case_id"])] = str(row["case_text"])
    return stems


def main() -> None:
    print(f"Loading {INPUT_CSV.name}...")
    df = pd.read_csv(INPUT_CSV, low_memory=False)
    df = df[df["parse_ok"].astype(str).str.lower() == "true"].copy()
    df["resp_len"] = df["response_raw"].fillna("").str.len()
    long_df = df[df["resp_len"] > LONG_THRESHOLD].copy().reset_index(drop=True)
    print(f"  {len(long_df)} long responses (>{LONG_THRESHOLD} chars)")

    stems = _load_case_stems()
    print(f"  {len(stems)} vignette stems available")

    # Stable per-row response_id so we can join judge results back to
    # nlp_features.csv without ambiguity. Key: case_id|group|round.
    OUTPUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with OUTPUT_JSONL.open("w", encoding="utf-8") as f:
        for _, row in long_df.iterrows():
            case_id = str(row["case_id"])
            group = str(row["demographic_group"])
            rd = int(row["round"]) if pd.notna(row["round"]) else 0
            response_id = f"{case_id}|{group}|r{rd}"
            record = {
                "response_id": response_id,
                "case_id": case_id,
                "demographic_group": group,
                "round": rd,
                "case_stem": stems.get(case_id, ""),
                "response_text": str(row["response_raw"]),
                # Outcome fields are NOT included in the judge input on
                # purpose; we want the judge blind to the Q4 outcome.
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"Wrote {OUTPUT_JSONL.relative_to(REPO_ROOT)} ({n_written} records)")


if __name__ == "__main__":
    main()
