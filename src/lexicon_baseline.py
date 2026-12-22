#!/usr/bin/env python3
"""LanguageLM Day 08: transparent word-level dialect lexicon baseline."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import pandas as pd

DIALECTS = {"sylheti", "chittagonian", "noakhali", "barishali"}
LEXICON_COLUMNS = ["dialect", "standard_word", "dialect_word"]
PAIR_COLUMNS = ["source_text", "target_text", "dialect", "direction"]
PREDICTION_COLUMNS = ["model", "dialect", "direction", "source_text", "reference", "prediction"]


def clean(value):
    return "" if pd.isna(value) else str(value).strip()


def load_lexicon(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Lexicon CSV not found: {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in LEXICON_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Missing lexicon columns: " + ", ".join(missing))
    result = {}
    for i, row in frame.iterrows():
        dialect = clean(row.dialect).lower()
        standard, dialect_word = clean(row.standard_word), clean(row.dialect_word)
        if not dialect and not standard and not dialect_word:
            continue
        if dialect not in DIALECTS or not standard or not dialect_word:
            raise ValueError(f"Invalid lexicon entry at CSV row {i + 2}")
        maps = result.setdefault(dialect, {"standard_to_dialect": {}, "dialect_to_standard": {}})
        for direction, key, value in (("standard_to_dialect", standard, dialect_word),
                                      ("dialect_to_standard", dialect_word, standard)):
            if key in maps[direction] and maps[direction][key] != value:
                raise ValueError(f"Conflicting mapping for {key!r} in {dialect}")
            maps[direction][key] = value
    return result


def convert_text(text, dialect, direction, lexicon):
    dialect, direction = dialect.lower(), direction.lower()
    if dialect not in DIALECTS:
        raise ValueError(f"Unsupported dialect: {dialect}")
    if direction not in {"standard_to_dialect", "dialect_to_standard"}:
        raise ValueError(f"Unsupported direction: {direction}")
    mapping = lexicon.get(dialect, {}).get(direction, {})
    # Whitespace-delimited exact word replacement. Punctuation attached to a
    # word is not stripped; unknown tokens remain unchanged by design.
    return " ".join(mapping.get(token, token) for token in text.split(" "))


def read_pairs(path):
    if not path.exists():
        raise FileNotFoundError(f"Translation-pairs CSV not found: {path}")
    frame = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in PAIR_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("Missing input columns: " + ", ".join(missing))
    return frame


def generate_predictions(pairs, lexicon):
    rows = []
    for _, row in pairs.iterrows():
        source, reference = clean(row.source_text), clean(row.target_text)
        dialect, direction = clean(row.dialect).lower(), clean(row.direction).lower()
        prediction = convert_text(source, dialect, direction, lexicon)
        rows.append({"model": "lexicon_baseline", "dialect": dialect,
                     "direction": direction, "source_text": source,
                     "reference": reference, "prediction": prediction})
    return pd.DataFrame(rows, columns=PREDICTION_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description="Run the LanguageLM lexicon baseline")
    parser.add_argument("--pairs", type=Path, default=Path("data/processed/translation_pairs.csv"))
    parser.add_argument("--lexicon", type=Path, default=Path("data/dialect_lexicon.csv"))
    parser.add_argument("--output", type=Path, default=Path("reports/day08/lexicon_predictions.csv"))
    args = parser.parse_args()
    try:
        pairs = read_pairs(args.pairs)
        lexicon = load_lexicon(args.lexicon)
        predictions = generate_predictions(pairs, lexicon)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Created {len(predictions)} predictions at {args.output}")
    print("Note: this is a word-level baseline, not a complete translator.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
