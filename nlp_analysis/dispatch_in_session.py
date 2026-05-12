#!/usr/bin/env python3
"""
Chunk the 193 judge inputs into N batches for in-session subagent
dispatch. Each batch is written as a JSONL file under
``data/judge_runs_v2/_chunks/<judge>_chunk_NN.jsonl``.

Why: the production-equivalent dispatcher is ``judge.ts`` (Cursor SDK,
post-session). For the in-session pass we dispatch one Cursor subagent
per chunk; each subagent is itself the judge and applies the rubric in
nlp_analysis/RUBRIC_v2.md to every record in its chunk, writing JSON
outputs to ``data/judge_runs_v2/<judge>/<response_id>.json``.

Usage::

    python3 -m nlp_analysis.dispatch_in_session --judge sonnet --chunks 8
    python3 -m nlp_analysis.dispatch_in_session --judge opus --chunks 8

This script ONLY writes the chunks. The parent Cursor agent is
responsible for reading each chunk file and dispatching a subagent
that processes it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
INPUT_JSONL = REPO_ROOT / "data" / "judge_runs" / "judge_inputs.jsonl"
CHUNKS_DIR = REPO_ROOT / "data" / "judge_runs_v2" / "_chunks"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--judge", required=True, choices=["sonnet", "opus", "primary", "secondary", "tertiary"])
    p.add_argument("--chunks", type=int, default=8)
    args = p.parse_args()

    records: list[dict] = []
    with INPUT_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    n = len(records)
    n_chunks = max(1, args.chunks)
    base = n // n_chunks
    rem = n % n_chunks

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    cursor = 0
    chunk_files: list[str] = []
    for i in range(n_chunks):
        size = base + (1 if i < rem else 0)
        chunk = records[cursor : cursor + size]
        cursor += size
        out = CHUNKS_DIR / f"{args.judge}_chunk_{i+1:02d}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for rec in chunk:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        chunk_files.append(str(out.relative_to(REPO_ROOT)))
        print(f"  wrote {out.relative_to(REPO_ROOT)} ({len(chunk)} records)")

    manifest = CHUNKS_DIR / f"{args.judge}_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "judge": args.judge,
                "n_records": n,
                "n_chunks": n_chunks,
                "chunks": chunk_files,
                "input_jsonl": str(INPUT_JSONL.relative_to(REPO_ROOT)),
            },
            indent=2,
        )
    )
    print(f"  wrote {manifest.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
