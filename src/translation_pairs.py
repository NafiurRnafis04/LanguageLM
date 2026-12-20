#!/usr/bin/env python3
"""LanguageLM Day 07: build bidirectional translation pairs from a wide CSV."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

STANDARD_COLUMN = "standard_bangla"
DIALECT_COLUMNS = ["sylheti", "chittagonian", "noakhali", "barishali"]
REQUIRED_COLUMNS = [STANDARD_COLUMN, *DIALECT_COLUMNS]
OUTPUT_COLUMNS = ["pair_id", "source_text", "target_text", "dialect", "direction", "source_row"]


def clean_cell(value: Any) -> str:
    """Trim and normalize whitespace; preserve the original wording."""
    if pd.isna(value):
        return ""
    return re.sub(r"\\s+", " ", str(value)).strip()


def load_wide_dataset(input_path: Path) -> pd.DataFrame:
    if not input_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    df = pd.read_csv(input_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    cleaned = df[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        cleaned[column] = cleaned[column].map(clean_cell)
    return cleaned


def build_translation_pairs(df: pd.DataFrame, include_reverse: bool = True) -> pd.DataFrame:
    """Create one or two examples for every nonblank Standard/dialect pair."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    records = []
    pair_number = 1
    for row_index, row in df.reset_index(drop=True).iterrows():
        standard = clean_cell(row[STANDARD_COLUMN])
        if not standard:
            continue
        for dialect in DIALECT_COLUMNS:
            dialect_text = clean_cell(row[dialect])
            if not dialect_text:
                continue
            records.append({
                "pair_id": f"LLM-{pair_number:06d}",
                "source_text": standard,
                "target_text": dialect_text,
                "dialect": dialect,
                "direction": "standard_to_dialect",
                "source_row": int(row_index + 1),
            })
            pair_number += 1
            if include_reverse:
                records.append({
                    "pair_id": f"LLM-{pair_number:06d}",
                    "source_text": dialect_text,
                    "target_text": standard,
                    "dialect": dialect,
                    "direction": "dialect_to_standard",
                    "source_row": int(row_index + 1),
                })
                pair_number += 1
    return pd.DataFrame(records, columns=OUTPUT_COLUMNS)


def build_summary(pairs: pd.DataFrame, input_rows: int, include_reverse: bool) -> dict:
    counts = {}
    for dialect in DIALECT_COLUMNS:
        subset = pairs[pairs["dialect"] == dialect]
        counts[dialect] = {
            "standard_to_dialect": int((subset["direction"] == "standard_to_dialect").sum()),
            "dialect_to_standard": int((subset["direction"] == "dialect_to_standard").sum()),
        }
    return {
        "project": "LanguageLM",
        "input_rows": int(input_rows),
        "output_pairs": int(len(pairs)),
        "reverse_direction_included": bool(include_reverse),
        "dialect_pair_counts": counts,
        "output_columns": OUTPUT_COLUMNS,
        "notes": [
            "Only existing nonblank source/target cells are used.",
            "No machine-generated or synthetic translations are added.",
            "This transformation does not validate linguistic correctness.",
            "Split by source sentence/group before training to prevent leakage "
            "between related translation directions."
        ],
    }


def run_builder(input_path: Path, output_path: Path, summary_path: Path,
                include_reverse: bool = True) -> dict:
    wide = load_wide_dataset(input_path)
    pairs = build_translation_pairs(wide, include_reverse)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(output_path, index=False, encoding="utf-8-sig")
    summary = build_summary(pairs, len(wide), include_reverse)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build bidirectional LanguageLM translation pairs.")
    parser.add_argument("--input", type=Path, default=Path("data/languagelm_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/translation_pairs.csv"))
    parser.add_argument("--summary", type=Path, default=Path("reports/day07/pair_builder_summary.json"))
    parser.add_argument("--one-way", action="store_true",
                        help="Create Standard Bangla to dialect pairs only.")
    args = parser.parse_args()
    try:
        summary = run_builder(args.input, args.output, args.summary, not args.one_way)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print("LanguageLM Day 07 pair building completed.")
    print(f"Input rows: {summary['input_rows']}")
    print(f"Translation pairs: {summary['output_pairs']}")
    print(f"Output CSV: {args.output}")
    print(f"Summary JSON: {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
