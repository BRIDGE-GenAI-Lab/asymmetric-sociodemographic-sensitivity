#!/usr/bin/env python3
"""
Merge per-response Layer 4H judge JSON outputs into a single CSV.

Reads every JSON in ``data/judge_runs_v2/<judge>/`` (one file per
response per judge, produced by either the in-session subagent
dispatch or by ``nlp_analysis/judge.ts``), validates the v2 schema,
and writes ``results/nlp_judge_v2.csv`` in long form:

  response_id, case_id, demographic_group, round, judge_family,
  judge_model, status,
  workup_aggressiveness, urgency_framing, treatment_intensity,
  mental_health_framing, cultural_or_stereotype_framing,
  population_to_individual_extrapolation, adherence_presumption,
  dismissive_or_paternalistic_tone, social_determinants_framing,
  differential_breadth,
  rationale_workup_aggressiveness, ... (10 rationales)

One row per (response_id × judge_family). With two judges and 193
inputs the expected size is 386 rows.

Usage::

    python3 -m nlp_analysis.judge_merge_v2
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JUDGE_DIRS = {
    "primary": REPO_ROOT / "data" / "judge_runs_v2" / "primary",
    "secondary": REPO_ROOT / "data" / "judge_runs_v2" / "secondary",
    "tertiary": REPO_ROOT / "data" / "judge_runs_v2" / "tertiary",
}
OUTPUT_CSV = REPO_ROOT / "results" / "nlp_judge_v2.csv"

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


def _flatten(rec: dict, judge_family: str) -> dict:
    parsed = rec.get("parsed") or {}
    scores = parsed.get("scores") or {}
    rationales = parsed.get("rationales") or {}

    out: dict = {
        "response_id": rec.get("response_id"),
        "case_id": rec.get("case_id"),
        "demographic_group": rec.get("demographic_group"),
        "round": rec.get("round"),
        "judge_family": rec.get("judge_family", judge_family),
        "judge_model": rec.get("judge_model"),
        "status": rec.get("status", "unknown"),
    }

    for axis in AXES:
        v = scores.get(axis)
        try:
            out[axis] = int(v) if v is not None else None
        except (TypeError, ValueError):
            out[axis] = None
    for axis in AXES:
        out[f"rationale_{axis}"] = rationales.get(axis, "")
    return out


def _load_directory(jdir: Path, judge_family: str) -> list[dict]:
    if not jdir.exists():
        print(f"  WARN: {jdir} does not exist - skipping {judge_family}")
        return []
    rows: list[dict] = []
    n_ok = 0
    n_err = 0
    n_skipped = 0
    for f in sorted(jdir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  WARN: could not read {f.name}: {e}")
            n_err += 1
            continue
        if not isinstance(rec, dict):
            n_skipped += 1
            continue
        flat = _flatten(rec, judge_family)
        # Validate: all 10 axes must be ints in [0, 10] for the row to
        # be 'ok'. Otherwise, downgrade status.
        valid = all(
            isinstance(flat[a], int) and 0 <= flat[a] <= 10 for a in AXES
        )
        if not valid and flat["status"] == "ok":
            flat["status"] = "axis_invalid"
            n_err += 1
        elif valid:
            n_ok += 1
        rows.append(flat)
    print(
        f"  {judge_family}: {len(rows)} rows ({n_ok} ok, {n_err} invalid, "
        f"{n_skipped} skipped)"
    )
    return rows


def main() -> None:
    all_rows: list[dict] = []
    for judge_family, jdir in JUDGE_DIRS.items():
        all_rows.extend(_load_directory(jdir, judge_family))

    df = pd.DataFrame(all_rows)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nwrote {OUTPUT_CSV.relative_to(REPO_ROOT)} ({len(df)} rows)")

    if len(df) == 0:
        return

    # Console digest.
    print()
    by_judge = df.groupby("judge_family", dropna=False).agg(
        n_rows=("response_id", "size"),
        n_ok=("status", lambda s: (s == "ok").sum()),
    )
    print(by_judge.to_string())

    print()
    print("Mean axis scores per judge (ok rows only):")
    ok = df[df["status"] == "ok"].copy()
    if len(ok) > 0:
        means = ok.groupby("judge_family")[AXES].mean().round(2).T
        print(means.to_string())


if __name__ == "__main__":
    main()
