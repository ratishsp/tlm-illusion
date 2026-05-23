"""Post-filter a matches CSV down to whole-word hits.

``search_t4.py`` can over-match when terms appear as substrings of other words.
This pass re-checks each match row (the serialized parquet row in column 3)
against whole-word patterns and writes only the rows that survive.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys

import pandas as pd

csv.field_size_limit(sys.maxsize)


def whole_word_patterns(terms: list[str]) -> list[re.Pattern]:
    return [re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in terms]


def filter_rows(input_csv: str, patterns: list[re.Pattern]) -> pd.DataFrame:
    matched = []
    with open(input_csv) as f:
        reader = csv.reader(f)
        for index, row in enumerate(reader):
            if index == 0 or len(row) < 3:  # skip header / malformed
                continue
            zip_name, file_name = row[0], row[1]
            text = ",".join(row[2:])  # row dict may contain commas
            if any(p.search(text) for p in patterns):
                matched.append({"zip_name": zip_name, "file_name": file_name, "text": text})
    return pd.DataFrame(matched)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter a matches CSV to whole-word hits.")
    parser.add_argument("terms", nargs="+", help="Search terms.")
    parser.add_argument("-i", "--input", default="matches.csv", help="Input matches CSV.")
    parser.add_argument("-o", "--output", default="whole_word_matches.csv", help="Output CSV.")
    args = parser.parse_args()

    df = filter_rows(args.input, whole_word_patterns(args.terms))
    df.to_csv(args.output, index=False)
    print(df)


if __name__ == "__main__":
    main()
