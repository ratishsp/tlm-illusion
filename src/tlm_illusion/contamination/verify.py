"""Verify contamination between Tabula-8B evaluation data and T4 matches.

Given the evaluation prompts (test rows) and the rows recovered from T4 by
``search_t4.py``, this confirms genuine overlap: it aligns each test row with a
training row by index and checks that the key feature values (and the label)
agree, accounting for column-name and value-encoding variations.

The alias/key-feature/label defaults below describe the
``us-womens-labor-force-participation`` case study from the paper (where T4
stores columns under abbreviated names, e.g. ``k5`` for ``kids5``). Override
them at the top of this module to verify a different dataset.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import re

# --- Dataset-specific configuration (defaults: women's labor force participation) ---
COLUMN_ALIASES = {
    "k5": "kids5",
    "k618": "kids618",
    "inc": "nwifeinc",
    "wc": "wifecoll",
    "hc": "huscoll",
}
KEY_FEATURES = ["Unnamed: 0", "age", "kids618", "nwifeinc", "lfp"]
INDEX_FEATURE = "Unnamed: 0"
LABEL_COLUMN = "lfp"  # column holding the label in the training rows
# test labels are "1"/"0"; training labels are "yes"/"no"
TEST_LABEL_TO_TRAIN = {"1": "yes", "0": "no"}

FEATURE_PATTERN = re.compile(r"The ([A-Za-z0-9_:\s]+?) is ([^.]+)\.")


def parse_test_example(prompt_text: str) -> dict:
    """Extract ``{feature: value}`` from a serialized 'The X is Y.' test row."""
    features = {}
    for name, value in FEATURE_PATTERN.findall(prompt_text):
        name, value = name.strip(), value.strip()
        if value in ("TRUE", "FALSE"):
            value = value == "TRUE"
        else:
            try:
                value = float(value) if "." in value else int(value)
            except ValueError:
                pass
        features[name] = value
    return features


def parse_training_row(row_str: str) -> dict:
    """Parse a training row stored as a Python dict literal string."""
    try:
        parsed = ast.literal_eval(row_str)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, SyntaxError):
        return {}


def normalize_column(name: str) -> str:
    return COLUMN_ALIASES.get(name.lower(), name.lower())


def normalize_value(value):
    """Coerce values to a comparable form (bool/float/lowercased string)."""
    if isinstance(value, str):
        if value.lower() in ("yes", "true", "1"):
            return True
        if value.lower() in ("no", "false", "0"):
            return False
        try:
            return float(value)
        except ValueError:
            return value.lower()
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    return value


def compare_rows(test_row: dict, train_row: dict, key_features: list[str]) -> dict:
    """Compare key features of a test row against a (column-normalized) train row."""
    train_normalized = {normalize_column(k): v for k, v in train_row.items()}
    test_keys_lower = {k.lower(): k for k in test_row}

    matched, mismatched, missing = [], [], []
    for feature in key_features:
        actual = test_keys_lower.get(feature.lower())
        if actual is None:
            continue
        test_val = normalize_value(test_row[actual])
        norm_feature = normalize_column(feature)
        if norm_feature not in train_normalized:
            missing.append(feature)
            continue
        train_val = normalize_value(train_normalized[norm_feature])
        if isinstance(test_val, float) and isinstance(train_val, float):
            (matched if abs(test_val - train_val) < 0.01 else mismatched).append(feature)
        elif test_val == train_val:
            matched.append(feature)
        else:
            mismatched.append((feature, test_val, train_val))

    return {
        "match": not mismatched and not missing,
        "matched_features": matched,
        "mismatched_features": mismatched,
        "missing_features": missing,
    }


def load_test_data(jsonl_path: str) -> list[dict]:
    """Load test rows, parsing the 'Now complete the following:' instance."""
    examples = []
    with open(jsonl_path) as f:
        for line in f:
            data = json.loads(line)
            prompt = data.get("alpaca_prompt", "")
            if "Now complete the following:" in prompt:
                test_part = prompt.split("Now complete the following:")[1].split("### Response:")[0]
            else:
                test_part = prompt
            features = parse_test_example(test_part)
            features["_label"] = data.get("label", "")
            features["_prediction"] = data.get("tabula_prediction", "")
            examples.append(features)
    return examples


def load_training_matches(csv_path: str) -> list[dict]:
    """Load training rows from a matches CSV (dict literal in column 3)."""
    rows = []
    with open(csv_path) as f:
        for parts in csv.reader(f):
            if len(parts) < 3:
                continue
            row = parse_training_row(parts[2])
            if row:
                row["_chunk"], row["_parquet"] = parts[0], parts[1]
                rows.append(row)
    return rows


def verify(test_examples: list[dict], training_rows: list[dict]) -> dict:
    """Align test rows to training rows by index and tally confirmed matches."""
    train_by_idx = {r[INDEX_FEATURE]: r for r in training_rows if r.get(INDEX_FEATURE) is not None}

    total_matches = label_matches = 0
    details = []
    for test_row in test_examples:
        train_row = train_by_idx.get(test_row.get(INDEX_FEATURE))
        if train_row is None:
            continue
        result = compare_rows(test_row, train_row, KEY_FEATURES)

        test_label = test_row.get("_label", "")
        train_label = train_row.get(LABEL_COLUMN, "")
        labels_match = TEST_LABEL_TO_TRAIN.get(test_label, test_label) == train_label
        label_matches += int(labels_match)

        if result["match"] or len(result["matched_features"]) >= 3:
            total_matches += 1
            details.append({
                "test_idx": test_row.get(INDEX_FEATURE),
                "matched": result["matched_features"],
                "test_label": test_label,
                "train_label": train_label,
                "label_match": labels_match,
            })

    return {"total_matches": total_matches, "label_matches": label_matches, "details": details}


def render_report(test_jsonl, train_csv, n_test, n_train, result) -> str:
    pct = lambda x: 100 * x / n_test if n_test else 0.0
    lines = [
        "CONTAMINATION VERIFICATION REPORT",
        "=" * 60,
        "",
        f"Test file: {test_jsonl}",
        f"Training file: {train_csv}",
        "",
        f"Test examples:      {n_test}",
        f"Training rows:      {n_train}",
        f"Confirmed matches:  {result['total_matches']}",
        f"Match rate:         {pct(result['total_matches']):.1f}%",
        f"Label matches:      {result['label_matches']}",
        f"Label match rate:   {pct(result['label_matches']):.1f}%",
        "",
        "DETAILED MATCHES:",
        "-" * 60,
    ]
    for d in result["details"]:
        lines.append(
            f"Row {d['test_idx']}: test_label={d['test_label']}, "
            f"train_label={d['train_label']}, matched_features={d['matched']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify contamination between test and T4 matches.")
    parser.add_argument("--test-jsonl", required=True, help="Evaluation prompts JSONL.")
    parser.add_argument("--train-csv", required=True, help="T4 matches CSV from search_t4.py.")
    parser.add_argument("--output", default="contamination_report.txt", help="Report output path.")
    args = parser.parse_args()

    test_examples = load_test_data(args.test_jsonl)
    training_rows = load_training_matches(args.train_csv)
    print(f"Loaded {len(test_examples)} test examples and {len(training_rows)} training rows")

    result = verify(test_examples, training_rows)
    report = render_report(args.test_jsonl, args.train_csv, len(test_examples), len(training_rows), result)
    print("\n" + report)

    with open(args.output, "w") as f:
        f.write(report + "\n")
    print(f"\nReport saved to: {args.output}")


if __name__ == "__main__":
    main()
