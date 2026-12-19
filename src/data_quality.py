#!/usr/bin/env python3
"""
LanguageLM Day 06: Dataset quality and dialect coverage analyzer.

This tool audits a parallel dataset with these columns:
standard_bangla, sylheti, chittagonian, noakhali, barishali

It does not decide whether a dialect translation is linguistically correct.
Flags are review signals for a human/native-speaker reviewer, not automatic errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "standard_bangla",
    "sylheti",
    "chittagonian",
    "noakhali",
    "barishali",
]
DIALECT_COLUMNS = REQUIRED_COLUMNS[1:]


def normalize_text(value: Any) -> str:
    """Normalize whitespace and case for duplicate checks without rewriting data."""
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", text)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load CSV and validate the required schema."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    return df[REQUIRED_COLUMNS].copy()


def build_row_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Create a review sheet; flags do not automatically mark translations as wrong."""
    report = pd.DataFrame({"row_number": range(1, len(df) + 1)})

    for column in REQUIRED_COLUMNS:
        report[f"{column}_blank"] = (
            df[column].isna() | df[column].astype(str).str.strip().eq("")
        )

    standard_norm = df["standard_bangla"].map(normalize_text)
    report["duplicate_standard_source"] = (
        standard_norm.ne("") & standard_norm.duplicated(keep=False)
    )

    for dialect in DIALECT_COLUMNS:
        dialect_norm = df[dialect].map(normalize_text)
        report[f"{dialect}_duplicate_translation"] = (
            dialect_norm.ne("") & dialect_norm.duplicated(keep=False)
        )

    # Identical strings across dialect columns are flagged for review only.
    # Some short/common phrases may legitimately be identical across dialects.
    identical_values = []
    for _, row in df.iterrows():
        values = [normalize_text(row[col]) for col in DIALECT_COLUMNS]
        nonempty = [value for value in values if value]
        identical_values.append(
            len(nonempty) >= 2 and len(set(nonempty)) == 1
        )
    report["all_dialects_identical_review"] = identical_values

    report["needs_review"] = report.drop(columns=["row_number"]).any(axis=1)
    return report


def build_summary(df: pd.DataFrame, row_flags: pd.DataFrame) -> dict[str, Any]:
    """Build machine-readable dataset summary and per-column coverage."""
    total = len(df)
    column_stats: dict[str, Any] = {}

    for column in REQUIRED_COLUMNS:
        blank_count = int(
            (df[column].isna() | df[column].astype(str).str.strip().eq("")).sum()
        )
        nonblank = df[column].dropna().astype(str).str.strip()
        nonblank = nonblank[nonblank.ne("")]
        normalized = nonblank.map(normalize_text)

        column_stats[column] = {
            "nonblank_rows": int(len(nonblank)),
            "blank_rows": blank_count,
            "coverage_percent": round(
                (len(nonblank) / total * 100) if total else 0.0, 2
            ),
            "unique_nonblank_values": int(normalized.nunique()),
            "duplicate_value_rows": int(
                normalized.duplicated(keep=False).sum()
            ),
        }

    source_norm = df["standard_bangla"].map(normalize_text)
    duplicate_source_rows = int(
        (source_norm.ne("") & source_norm.duplicated(keep=False)).sum()
    )

    identical_dialect_rows = int(
        row_flags["all_dialects_identical_review"].sum()
    )
    rows_needing_review = int(row_flags["needs_review"].sum())

    return {
        "dataset_name": "LanguageLM",
        "total_rows": total,
        "required_columns": REQUIRED_COLUMNS,
        "dialect_columns": DIALECT_COLUMNS,
        "columns": column_stats,
        "quality_checks": {
            "duplicate_standard_source_rows": duplicate_source_rows,
            "rows_with_all_dialect_values_identical_review": identical_dialect_rows,
            "rows_flagged_for_manual_review": rows_needing_review,
        },
        "interpretation": [
            "Coverage measures nonblank cells, not translation correctness.",
            "Duplicate and identical-value flags are review signals, not proof of errors.",
            "Native-speaker review is required to assess dialect authenticity and meaning."
        ],
    }


def run_audit(input_csv: Path, output_dir: Path) -> dict[str, Any]:
    df = load_dataset(input_csv)
    flags = build_row_flags(df)
    summary = build_summary(df, flags)

    output_dir.mkdir(parents=True, exist_ok=True)
    flags_path = output_dir / "dataset_quality_flags.csv"
    summary_path = output_dir / "dataset_quality_report.json"

    flags.to_csv(flags_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit LanguageLM dataset quality and dialect coverage."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/languagelm_dataset.csv"),
        help="Path to the LanguageLM dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/day06"),
        help="Directory for generated CSV and JSON reports.",
    )
    args = parser.parse_args()

    try:
        summary = run_audit(args.input, args.output_dir)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("LanguageLM Day 06 audit completed.")
    print(f"Rows: {summary['total_rows']}")
    print(f"Rows flagged for manual review: "
          f"{summary['quality_checks']['rows_flagged_for_manual_review']}")
    print(f"Reports saved to: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
