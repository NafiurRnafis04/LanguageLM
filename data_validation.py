from __future__ import annotations
import argparse
import json
import re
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


def normalize_text(value: Any) -> str:
    """Trim outer whitespace and collapse repeated whitespace."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def validate_dataset(csv_path: str | Path) -> dict[str, Any]:
    """
    Validate the existing wide-format LanguageLM CSV.

    Returns a report dictionary. Original CSV is never modified.
    Duplicate Standard Bangla sentences are warnings, not errors:
    future data may legitimately contain multiple accepted translations.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw = pd.read_csv(path, encoding="utf-8-sig")

    missing_columns = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_columns:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(missing_columns)
        )

    data = raw[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        data[column] = data[column].map(normalize_text)

    blank_counts = {
        column: int((data[column] == "").sum())
        for column in REQUIRED_COLUMNS
    }

    duplicate_full_rows = int(data.duplicated(subset=REQUIRED_COLUMNS).sum())
    duplicate_standard = int(
        data.loc[data["standard_bangla"] != "", "standard_bangla"]
        .duplicated(keep=False)
        .sum()
    )

    
    identical_dialect_rows = []
    dialect_columns = REQUIRED_COLUMNS[1:]
    for row_index, row in data.iterrows():
        values = [row[c] for c in dialect_columns if row[c]]
        if len(values) >= 2 and len(set(values)) < len(values):
            identical_dialect_rows.append(int(row_index))

    warnings = []
    if duplicate_standard:
        warnings.append(
            "Repeated Standard Bangla sentences found. Review whether these "
            "are intentional multiple references or accidental duplicates."
        )
    if identical_dialect_rows:
        warnings.append(
            "Some rows contain identical text in multiple dialect columns. "
            "This can be valid, but should be reviewed by native speakers."
        )

    report = {
        "file": str(path),
        "format": "wide",
        "rows_total": int(len(data)),
        "required_columns": REQUIRED_COLUMNS,
        "missing_columns": [],
        "blank_cells_by_column": blank_counts,
        "duplicate_full_rows": duplicate_full_rows,
        "repeated_standard_sentence_rows": duplicate_standard,
        "rows_with_identical_dialect_values": identical_dialect_rows,
        "structurally_complete_rows": int(
            (data[REQUIRED_COLUMNS] != "").all(axis=1).sum()
        ),
        "warnings": warnings,
        "native_speaker_validation": "NOT VERIFIED by this script",
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the LanguageLM parallel dialect dataset."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="languagelm_dataset.csv",
        help="Path to the current wide-format dataset CSV.",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        default=None,
        help="Optional path to save the validation report as JSON.",
    )
    args = parser.parse_args()

    report = validate_dataset(args.csv_path)
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.json_path:
        output_path = Path(args.json_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nReport saved to: {output_path}")

    has_blanks = any(report["blank_cells_by_column"].values())
    has_duplicate_rows = report["duplicate_full_rows"] > 0
    if has_blanks or has_duplicate_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
