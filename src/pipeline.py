#!/usr/bin/env python3
"""
LanguageLM Day 09: orchestrate the Day 06-08 data pipeline.

Expected repository layout:
  src/data_quality.py
  src/translation_pairs.py
  src/lexicon_baseline.py
  data/languagelm_dataset.csv
  data/dialect_lexicon.csv   (reviewed mappings; required unless skipped)

Run from repository root:
  python src/pipeline.py --input data/languagelm_dataset.csv \
      --lexicon data/dialect_lexicon.csv

Use --skip-baseline to run audit + pair building without a reviewed lexicon.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_module(module_name: str, file_path: Path):
    """Load a sibling project module by its repository-relative path."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Required module not found: {file_path}. "
            "Upload the Day 06-08 modules into the repository's src/ folder."
        )
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_pipeline(
    input_csv: Path,
    lexicon_csv: Path,
    output_dir: Path,
    skip_baseline: bool = False,
) -> dict[str, Any]:
    """Run quality audit, pair building, and optionally lexicon predictions."""
    src_dir = Path(__file__).resolve().parent
    data_quality = load_module("llm_data_quality", src_dir / "data_quality.py")
    pair_builder = load_module("llm_translation_pairs", src_dir / "translation_pairs.py")

    input_csv = input_csv.resolve()
    lexicon_csv = lexicon_csv.resolve()
    output_dir = output_dir.resolve()

    # Stage 1: audit the original wide-format dataset.
    quality_dir = output_dir / "quality"
    quality_summary = data_quality.run_audit(input_csv, quality_dir)

    # Stage 2: build forward/reverse examples from the same source dataset.
    pairs_csv = output_dir / "translation_pairs.csv"
    pair_summary_json = output_dir / "pair_builder_summary.json"
    pair_summary = pair_builder.run_builder(
        input_path=input_csv,
        output_path=pairs_csv,
        summary_path=pair_summary_json,
        include_reverse=True,
    )

    result: dict[str, Any] = {
        "project": "LanguageLM",
        "status": "success",
        "input_dataset": str(input_csv),
        "output_directory": str(output_dir),
        "stages": {
            "dataset_quality": {
                "status": "success",
                "rows": quality_summary["total_rows"],
                "rows_flagged_for_review": quality_summary["quality_checks"][
                    "rows_flagged_for_manual_review"
                ],
                "report": str(quality_dir / "dataset_quality_report.json"),
                "flags": str(quality_dir / "dataset_quality_flags.csv"),
            },
            "translation_pairs": {
                "status": "success",
                "count": pair_summary["output_pairs"],
                "csv": str(pairs_csv),
                "summary": str(pair_summary_json),
            },
        },
    }

    # Stage 3: baseline prediction generation is optional until a human-reviewed
    # lexicon is available. An empty template is not treated as useful coverage.
    if skip_baseline:
        result["stages"]["lexicon_baseline"] = {
            "status": "skipped",
            "reason": "Skipped by user (--skip-baseline).",
        }
    else:
        if not lexicon_csv.exists():
            raise FileNotFoundError(
                f"Reviewed lexicon not found: {lexicon_csv}. "
                "Create it from data/dialect_lexicon_template.csv and add "
                "native-speaker-reviewed mappings, or use --skip-baseline."
            )

        baseline = load_module("llm_lexicon_baseline", src_dir / "lexicon_baseline.py")
        pairs = baseline.read_pairs(pairs_csv)
        lexicon = baseline.load_lexicon(lexicon_csv)
        predictions = baseline.generate_predictions(pairs, lexicon)

        predictions_csv = output_dir / "lexicon_predictions.csv"
        predictions.to_csv(predictions_csv, index=False, encoding="utf-8-sig")
        result["stages"]["lexicon_baseline"] = {
            "status": "success",
            "predictions": int(len(predictions)),
            "csv": str(predictions_csv),
            "lexicon_entries": int(sum(
                len(value.get("standard_to_dialect", {}))
                for value in lexicon.values()
            )),
        }

    summary_path = output_dir / "pipeline_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result["summary_file"] = str(summary_path)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the LanguageLM Day 06-08 data pipeline."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/languagelm_dataset.csv"),
        help="Original five-column dataset CSV.",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=Path("data/dialect_lexicon.csv"),
        help="Native-speaker-reviewed lexicon CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/day09"),
        help="Directory for all pipeline outputs.",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Run quality audit and pair building only.",
    )
    args = parser.parse_args()

    try:
        result = run_pipeline(
            input_csv=args.input,
            lexicon_csv=args.lexicon,
            output_dir=args.output_dir,
            skip_baseline=args.skip_baseline,
        )
    except Exception as exc:
        print(f"PIPELINE FAILED: {exc}", file=sys.stderr)
        return 1

    print("LanguageLM Day 09 pipeline completed.")
    for stage, details in result["stages"].items():
        print(f"- {stage}: {details['status']}")
    print(f"Summary: {result['summary_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
