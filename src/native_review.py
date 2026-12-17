"""LanguageLM Day 04: native-speaker review template and rating summary."""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Any
import pandas as pd

PREDICTION_COLUMNS = ["model", "dialect", "direction", "source_text", "reference", "prediction"]
REVIEW_COLUMNS = ["sample_id", *PREDICTION_COLUMNS, "reviewer_code", "meaning_preserved", "naturalness", "dialect_authenticity", "corrected_output", "comments"]
RATING_COLUMNS = ["meaning_preserved", "naturalness", "dialect_authenticity"]

def clean(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip()

def create_review_template(predictions_csv: str | Path, output_csv: str | Path = "data/native_speaker_review.csv") -> Path:
    path = Path(predictions_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in PREDICTION_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Predictions CSV missing columns: " + ", ".join(missing))
    data = frame[PREDICTION_COLUMNS].copy()
    for col in PREDICTION_COLUMNS:
        data[col] = data[col].map(clean)
    empty = data[PREDICTION_COLUMNS].eq("").any(axis=1)
    if empty.any():
        rows = (data.index[empty] + 2).tolist()
        raise ValueError("Blank required prediction fields in CSV rows: " + ", ".join(map(str, rows)))
    data.insert(0, "sample_id", [f"LLM-{i:04d}" for i in range(1, len(data)+1)])
    data["reviewer_code"] = ""
    for col in RATING_COLUMNS:
        data[col] = pd.NA
    data["corrected_output"] = ""
    data["comments"] = ""
    data = data[REVIEW_COLUMNS]
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False, encoding="utf-8-sig")
    return out

def validate_review(review_csv: str | Path) -> pd.DataFrame:
    path = Path(review_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Review file not found: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in REVIEW_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Review CSV missing columns: " + ", ".join(missing))
    data = frame[REVIEW_COLUMNS].copy()
    for col in ["sample_id", "model", "dialect", "direction", "source_text", "reference", "prediction", "reviewer_code", "corrected_output", "comments"]:
        data[col] = data[col].map(clean)
    if data["sample_id"].eq("").any():
        raise ValueError("Every row needs a sample_id.")
    if data["reviewer_code"].eq("").any():
        raise ValueError("Every reviewed row needs an anonymous reviewer_code.")
    for col in RATING_COLUMNS:
        values = pd.to_numeric(data[col], errors="coerce")
        invalid = values.isna() | ~values.between(1, 5) | (values % 1 != 0)
        if invalid.any():
            rows = (data.index[invalid] + 2).tolist()
            raise ValueError(f"{col} must be an integer from 1 to 5. Check CSV rows: {rows}")
        data[col] = values.astype(int)
    return data

def summarize_reviews(review_csv: str | Path):
    data = validate_review(review_csv)
    summary = data.groupby(["model", "dialect", "direction"])[RATING_COLUMNS].agg(["mean", "count"]).round(2)
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    report = {
        "input_file": str(review_csv),
        "reviewed_rows": int(len(data)),
        "reviewer_codes": sorted(data["reviewer_code"].unique().tolist()),
        "groups": summary.to_dict(orient="records"),
        "rating_scale": {"1": "Very poor", "2": "Poor", "3": "Acceptable / mixed", "4": "Good", "5": "Excellent"},
        "limitations": ["Human ratings are subjective.", "Use multiple qualified reviewers where possible.", "Small review samples are not definitive.", "Use anonymous reviewer codes and do not collect unnecessary personal data."]
    }
    return summary, report

def main():
    parser = argparse.ArgumentParser(description="LanguageLM native-speaker review tools")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export-template")
    export.add_argument("predictions_csv")
    export.add_argument("--output", default="data/native_speaker_review.csv")
    summarize = sub.add_parser("summarize")
    summarize.add_argument("review_csv")
    summarize.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    if args.command == "export-template":
        print(f"Review template created: {create_review_template(args.predictions_csv, args.output)}")
    else:
        metrics, report = summarize_reviews(args.review_csv)
        out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
        metrics.to_csv(out / "native_review_summary.csv", index=False, encoding="utf-8-sig")
        (out / "native_review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(metrics.to_string(index=False))
        print(f"Saved reports to: {out}")

if __name__ == "__main__":
    main()
