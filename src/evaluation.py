"""
LanguageLM — Day 03
Evaluate saved model predictions using corpus BLEU and chrF.

Required prediction CSV columns:
model,dialect,direction,reference,prediction

Example direction values:
standard_to_sylheti, sylheti_to_standard

Keep all systems in the same CSV and identify them in `model`, e.g.
banglat5_zero_shot, banglat5_finetuned, lexicon, hybrid.

These metrics measure text overlap only. They do not prove dialect
authenticity, meaning preservation, or naturalness. Use native-speaker review.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["model", "dialect", "direction", "reference", "prediction"]


def _clean_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def load_predictions(csv_path: str | Path) -> pd.DataFrame:
    """Load and validate a prediction CSV. The input file is not modified."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {path}")

    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    data = frame[REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        data[column] = data[column].map(_clean_text)

    empty_rows = data[REQUIRED_COLUMNS].eq("").any(axis=1)
    if empty_rows.any():
        row_numbers = (data.index[empty_rows] + 2).tolist()
        raise ValueError(
            "Empty required values in CSV row(s): "
            + ", ".join(map(str, row_numbers))
        )
    return data


def _score_group(group: pd.DataFrame) -> dict[str, Any]:
    try:
        import sacrebleu
    except ImportError as exc:
        raise ImportError(
            "Install the required package with: pip install sacrebleu"
        ) from exc

    references = group["reference"].tolist()
    predictions = group["prediction"].tolist()

    bleu = sacrebleu.corpus_bleu(predictions, [references])
    chrf = sacrebleu.corpus_chrf(predictions, [references])

    count = len(group)
    warnings = []
    if count < 30:
        warnings.append(
            "Fewer than 30 examples: scores are unstable and descriptive only."
        )

    return {
        "sample_count": count,
        "bleu": round(float(bleu.score), 4),
        "chrf": round(float(chrf.score), 4),
        "warnings": warnings,
    }


def evaluate_predictions(csv_path: str | Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score each model × dialect × direction and each model overall."""
    data = load_predictions(csv_path)
    records = []

    for (model, dialect, direction), group in data.groupby(
        ["model", "dialect", "direction"], sort=True
    ):
        records.append({
            "model": model,
            "dialect": dialect,
            "direction": direction,
            **_score_group(group),
        })

    for model, group in data.groupby("model", sort=True):
        records.append({
            "model": model,
            "dialect": "ALL",
            "direction": "ALL",
            **_score_group(group),
        })

    metrics = pd.DataFrame(records)
    report = {
        "input_file": str(csv_path),
        "total_prediction_rows": int(len(data)),
        "models": sorted(data["model"].unique().tolist()),
        "dialects": sorted(data["dialect"].unique().tolist()),
        "directions": sorted(data["direction"].unique().tolist()),
        "metrics": records,
        "interpretation": [
            "BLEU and chrF measure text overlap with the supplied reference.",
            "They do not independently measure meaning or dialect authenticity.",
            "Compare models on exactly the same held-out examples.",
            "Report each dialect and direction separately, with sample counts.",
            "Use native-speaker review alongside automatic metrics.",
        ],
    }
    return metrics, report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate LanguageLM predictions using BLEU and chrF."
    )
    parser.add_argument(
        "predictions_csv",
        help="CSV with model,dialect,direction,reference,prediction columns.",
    )
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    metrics, report = evaluate_predictions(args.predictions_csv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "evaluation_metrics.csv"
    report_path = output_dir / "evaluation_report.json"
    metrics.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(metrics.to_string(index=False))
    print(f"\nSaved metrics: {metrics_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
