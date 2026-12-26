#!/usr/bin/env python3
"""LanguageLM Day 10: analyze saved translation predictions (does not run a model)."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import pandas as pd

DEFAULT_COLUMNS = {
    "model": "model", "dialect": "dialect", "direction": "direction",
    "source": "source_text", "reference": "reference_text",
    "prediction": "prediction_text",
}

def normalize_text(value: object) -> str:
    """Normalize whitespace and case for strict exact-match comparison."""
    if pd.isna(value):
        return ""
    return re.sub(r"\\s+", " ", str(value)).strip().casefold()

def analyze_predictions(df: pd.DataFrame, columns: dict | None = None):
    """Return row-level review, grouped summary, and overall metrics."""
    cols = {**DEFAULT_COLUMNS, **(columns or {})}
    required = [cols[k] for k in ("dialect", "direction", "reference", "prediction")]
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError("Missing required column(s): " + ", ".join(missing))

    work = df.copy().reset_index(drop=True)
    for key in ("model", "source", "reference", "prediction"):
        col = cols[key]
        if col not in work.columns:
            work[col] = "unspecified" if key == "model" else ""

    ref = work[cols["reference"]].map(normalize_text)
    pred = work[cols["prediction"]].map(normalize_text)
    missing_ref, missing_pred = ref.eq(""), pred.eq("")
    exact = ref.eq(pred) & ~missing_ref & ~missing_pred

    statuses = []
    for i in range(len(work)):
        if missing_ref.iloc[i]:
            statuses.append("missing_reference")
        elif missing_pred.iloc[i]:
            statuses.append("missing_prediction")
        elif exact.iloc[i]:
            statuses.append("exact_match")
        else:
            statuses.append("mismatch")

    review = pd.DataFrame({
        "row_number": range(1, len(work) + 1),
        "model": work[cols["model"]].fillna("unspecified").astype(str),
        "dialect": work[cols["dialect"]].fillna("unknown").astype(str),
        "direction": work[cols["direction"]].fillna("unknown").astype(str),
        "source_text": work[cols["source"]].fillna("").astype(str),
        "reference_text": work[cols["reference"]].fillna("").astype(str),
        "prediction_text": work[cols["prediction"]].fillna("").astype(str),
        "status": statuses,
    })
    review["needs_review"] = review["status"].ne("exact_match")

    group_cols = ["model", "dialect", "direction"]
    rows = []
    for keys, group in review.groupby(group_cols, dropna=False):
        counts = group["status"].value_counts()
        comparable = len(group) - int(counts.get("missing_reference", 0)) - int(counts.get("missing_prediction", 0))
        matches = int(counts.get("exact_match", 0))
        rows.append({
            "model": keys[0], "dialect": keys[1], "direction": keys[2],
            "total_rows": len(group), "comparable_rows": comparable,
            "exact_matches": matches, "mismatches": int(counts.get("mismatch", 0)),
            "missing_predictions": int(counts.get("missing_prediction", 0)),
            "missing_references": int(counts.get("missing_reference", 0)),
            "exact_match_rate": round(matches / comparable, 4) if comparable else None,
        })
    summary = pd.DataFrame(rows, columns=[
        "model", "dialect", "direction", "total_rows", "comparable_rows",
        "exact_matches", "mismatches", "missing_predictions",
        "missing_references", "exact_match_rate"
    ]).sort_values(group_cols).reset_index(drop=True)

    comparable_total = int((~missing_ref & ~missing_pred).sum())
    matches_total = int(exact.sum())
    overall = {
        "total_rows": len(review), "comparable_rows": comparable_total,
        "exact_matches": matches_total,
        "mismatches": int((review["status"] == "mismatch").sum()),
        "missing_predictions": int(missing_pred.sum()),
        "missing_references": int(missing_ref.sum()),
        "exact_match_rate": round(matches_total / comparable_total, 4) if comparable_total else None,
        "note": "Exact match only checks normalized text equality. It does not measure semantic quality, fluency, or dialect authenticity. Review mismatches manually and use native-speaker evaluation plus BLEU/chrF.",
    }
    return review, summary, overall

def main():
    parser = argparse.ArgumentParser(description="Analyze LanguageLM prediction errors.")
    parser.add_argument("--input", required=True, help="Predictions CSV.")
    parser.add_argument("--output-dir", default="reports/day10")
    parser.add_argument("--model-col", default="model")
    parser.add_argument("--dialect-col", default="dialect")
    parser.add_argument("--direction-col", default="direction")
    parser.add_argument("--source-col", default="source_text")
    parser.add_argument("--reference-col", default="reference_text")
    parser.add_argument("--prediction-col", default="prediction_text")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")
    df = pd.read_csv(input_path)
    mapping = {
        "model": args.model_col, "dialect": args.dialect_col,
        "direction": args.direction_col, "source": args.source_col,
        "reference": args.reference_col, "prediction": args.prediction_col,
    }
    review, summary, overall = analyze_predictions(df, mapping)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    review.to_csv(out / "error_review.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "error_summary_by_dialect_direction.csv", index=False, encoding="utf-8-sig")
    (out / "error_summary.json").write_text(
        json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Analyzed {overall['total_rows']} rows; exact-match rate: {overall['exact_match_rate']}")
    print(f"Reports saved to: {out}")

if __name__ == "__main__":
    main()
