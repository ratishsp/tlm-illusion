"""Collect Alpaca accuracy from inference log files into the per-dataset CSV.

Each inference run writes a log containing a ``PROMPTS_FILE=...`` line and the
``Alpaca Accuracy`` printed by ``inference.run`` + ``metrics.score_predictions``.
This scans a directory of such logs, recovers the dataset name from the prompts
filename, and adds the accuracy as a column.

Options:
  * ``--column-prefix``    name the added columns (e.g. "Alpaca", "Alpaca with Quartile").
  * ``--filter-training``  only keep datasets with ``Quartile Training == False``
                           (requires the column; see ``add_quartile_training_column``).
  * ``--fill-missing-only`` only fill empty cells, preserving existing values.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import pandas as pd

METRIC_NAMES = ("Accuracy",)
DATASET_RE = re.compile(r"PROMPTS_FILE=.*/prompts/(.+)\.processed\.jsonl")


def dataset_from_name(raw_name: str) -> str:
    """Recover ``user/dataset`` from a prompts filename stem (first ``_`` -> ``/``)."""
    user, _, rest = raw_name.partition("_")
    return f"{user}/{rest}" if rest else raw_name


def parse_log_file(path: str) -> tuple[str | None, dict[str, float]]:
    """Return (dataset_name, {metric: value}) parsed from one log file."""
    metrics: dict[str, float] = {}
    dataset_name = None
    try:
        content = open(path, encoding="utf-8").read()
    except OSError as e:
        print(f"Error reading {path}: {e}")
        return None, metrics

    if m := DATASET_RE.search(content):
        dataset_name = dataset_from_name(m.group(1))

    for metric in METRIC_NAMES:
        if m := re.search(rf"Alpaca {re.escape(metric)}:\s*([\d.]+)", content):
            metrics[metric] = float(m.group(1))
    return dataset_name, metrics


def collect(log_dir: str, prefix: str, valid: set[str] | None) -> dict[str, dict[str, float]]:
    """Map each dataset to its parsed metrics, restricted to ``valid`` if given."""
    by_dataset: dict[str, dict[str, float]] = {}
    log_files = [f for f in os.listdir(log_dir) if f.startswith("output_") and f.endswith(".log")]
    print(f"Found {len(log_files)} log files")
    for log_file in log_files:
        name, metrics = parse_log_file(os.path.join(log_dir, log_file))
        if name and (valid is None or name in valid):
            by_dataset[name] = metrics
            print(f"  + {name}: {metrics}")
    return by_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Add Alpaca metrics from logs to a CSV.")
    parser.add_argument("log_directory")
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--column-prefix", default="Alpaca", help="Prefix for the added columns.")
    parser.add_argument("--filter-training", action="store_true",
                        help="Only datasets with Quartile Training == False.")
    parser.add_argument("--fill-missing-only", action="store_true",
                        help="Only fill empty cells; keep existing values.")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)

    valid = None
    if args.filter_training:
        if "Quartile Training" not in df.columns:
            sys.exit("Error: --filter-training needs a 'Quartile Training' column "
                     "(run add_quartile_training_column first).")
        valid = set(df.loc[df["Quartile Training"] == False, "dataset"])  # noqa: E712
        print(f"Restricting to {len(valid)} datasets with Quartile Training == False")

    by_dataset = collect(args.log_directory, args.column_prefix, valid)

    for metric in METRIC_NAMES:
        col = f"{args.column_prefix} {metric}"
        values = {ds: m.get(metric) for ds, m in by_dataset.items()}
        if args.fill_missing_only:
            if col not in df.columns:
                df[col] = None
            df[col] = df.apply(
                lambda r: values.get(r["dataset"]) if pd.isna(r[col]) else r[col], axis=1
            )
        else:
            df[col] = df["dataset"].map(values)

    df.to_csv(args.output_csv, index=False)
    matched = df[f"{args.column_prefix} {METRIC_NAMES[0]}"].notna().sum()
    print(f"\nSaved {args.output_csv}; matched {matched}/{len(df)} rows")


if __name__ == "__main__":
    main()
