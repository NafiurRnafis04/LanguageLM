"""
LanguageLM — Day 02
Leakage-safe train / validation / test splitting for parallel dialect data.

Expected wide-format CSV columns:
standard_bangla, sylheti, chittagonian, noakhali, barishali

Important:
- Rows sharing the same normalized Standard Bangla sentence are kept in one split.
- This prevents the same source sentence from appearing in both train and evaluation.
- The script creates row-level CSVs. Directional examples are generated later,
  separately inside each split, so no source sentence crosses split boundaries.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_COLUMNS = [
    "standard_bangla",
    "sylheti",
    "chittagonian",
    "noakhali",
    "barishali",
]


def normalize_group_text(value: Any) -> str:
    """Normalize whitespace for grouping; do not alter the saved sentence text."""
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _group_split(
    frame: pd.DataFrame,
    groups: pd.Series,
    test_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (remaining, held_out), keeping complete groups together."""
    if frame.empty:
        raise ValueError("Cannot split an empty dataset.")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=seed,
    )
    remaining_idx, held_out_idx = next(
        splitter.split(frame, groups=groups)
    )
    return (
        frame.iloc[remaining_idx].copy(),
        frame.iloc[held_out_idx].copy(),
    )


def split_parallel_dataset(
    csv_path: str | Path,
    output_dir: str | Path = "data/processed",
    test_size: float = 0.15,
    validation_size: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Create train.csv, validation.csv, and test.csv.

    test_size and validation_size are fractions of the complete dataset.
    The validation split is drawn from the remaining data after test is held out.
    Grouping is based on normalized Standard Bangla source sentences.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1.")
    if test_size + validation_size >= 1:
        raise ValueError("test_size + validation_size must be less than 1.")

    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    raw = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data = raw[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        data[column] = data[column].fillna("").astype(str).str.strip()

    blank_rows = data[REQUIRED_COLUMNS].eq("").any(axis=1)
    if blank_rows.any():
        row_numbers = (data.index[blank_rows] + 2).tolist()
        raise ValueError(
            "Blank required cells found in CSV row(s): "
            + ", ".join(map(str, row_numbers))
            + ". Fix or review these rows before splitting."
        )

    # Group identical source sentences together. This also supports a future
    # long-format dataset with multiple accepted dialect references per source.
    groups = data["standard_bangla"].map(normalize_group_text)
    if (groups == "").any():
        raise ValueError("Empty Standard Bangla source sentence found.")

    unique_groups = int(groups.nunique())
    if unique_groups < 3:
        raise ValueError("At least 3 unique source sentences are needed to split.")

    # Hold out test first. Then take validation from the remaining portion.
    remaining, test = _group_split(
        data, groups, test_fraction=test_size, seed=seed
    )
    remaining_groups = remaining["standard_bangla"].map(normalize_group_text)
    validation_fraction_of_remaining = validation_size / (1.0 - test_size)

    train, validation = _group_split(
        remaining,
        remaining_groups,
        test_fraction=validation_fraction_of_remaining,
        seed=seed + 1,
    )

    train_groups = set(train["standard_bangla"].map(normalize_group_text))
    validation_groups = set(
        validation["standard_bangla"].map(normalize_group_text)
    )
    test_groups = set(test["standard_bangla"].map(normalize_group_text))

    overlaps = {
        "train_validation": sorted(train_groups & validation_groups),
        "train_test": sorted(train_groups & test_groups),
        "validation_test": sorted(validation_groups & test_groups),
    }
    if any(overlaps.values()):
        raise AssertionError(f"Source sentence leakage detected: {overlaps}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train.to_csv(output_path / "train.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(
        output_path / "validation.csv", index=False, encoding="utf-8-sig"
    )
    test.to_csv(output_path / "test.csv", index=False, encoding="utf-8-sig")

    report = {
        "input_file": str(csv_path),
        "output_directory": str(output_path),
        "seed": seed,
        "requested_fraction_of_full_dataset": {
            "train": round(1.0 - test_size - validation_size, 4),
            "validation": validation_size,
            "test": test_size,
        },
        "actual_rows": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
            "total": int(len(data)),
        },
        "actual_unique_source_groups": {
            "train": int(len(train_groups)),
            "validation": int(len(validation_groups)),
            "test": int(len(test_groups)),
            "total": unique_groups,
        },
        "source_sentence_overlap": {
            key: len(value) for key, value in overlaps.items()
        },
        "leakage_check_passed": not any(overlaps.values()),
        "note": (
            "Small datasets can produce approximate rather than exact row "
            "fractions because complete source-sentence groups are kept together. "
            "A small validation/test set gives uncertain metrics."
        ),
    }

    report_path = output_path / "split_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create leakage-safe LanguageLM train/validation/test splits."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="data/languagelm_dataset.csv",
        help="Path to the original parallel dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directory where split CSV files and report will be saved.",
    )
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = split_parallel_dataset(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        validation_size=args.validation_size,
        seed=args.seed,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nCreated train.csv, validation.csv, test.csv, and split_report.json.")


if __name__ == "__main__":
    main()
