"""Tag the per-dataset metrics CSV with a 'Quartile Training' column.

Marks each dataset True/False according to whether it was part of the quartile
instruction-tuning set (Alpaca+Q). Other metrics steps use this column to
separate held-out evaluation from datasets the model was tuned on.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

QUARTILE_TRAINING_DATASETS = {
    "aakashjoshi123/exercise-and-fitness-metrics-dataset",
    "altruistdelhite04/gold-price-data",
    "amirhosseinmirzaie/countries-life-expectancy",
    "arnabchaki/data-science-salaries-2023",
    "arslanr369/roblox-stock-pricing-2021-2023",
    "awaiskaggler/insurance-csv",
    "dsfelix/us-stores-sales",
    "gyanprakashkushwaha/laptop-price-prediction-cleaned-dataset",
    "harshitshankhdhar/imdb-dataset-of-top-1000-movies-and-tv-shows",
    "hemanthhari/psycological-effects-of-covid",
    "iamsumat/spotify-top-2000s-mega-dataset",
    "mirichoi0218/insurance",
    "noordeen/insurance-premium-prediction",
    "oles04/top-leagues-player",
    "prevek18/ames-housing-dataset",
    "shreyapurohit/anime-data",
    "suraj520/dairy-goods-sales-dataset",
    "teertha/ushealthinsurancedataset",
    "warcoder/earthquake-dataset",
    "whenamancodes/students-performance-in-exams",
}


def add_column(input_file: str, output_file: str) -> None:
    df = pd.read_csv(input_file)
    df["Quartile Training"] = df["dataset"].isin(QUARTILE_TRAINING_DATASETS)
    df.to_csv(output_file, index=False)

    in_training = int(df["Quartile Training"].sum())
    print(f"Total datasets: {len(df)} | in quartile training: {in_training} | "
          f"held out: {len(df) - in_training}")

    missing = QUARTILE_TRAINING_DATASETS - set(df["dataset"])
    if missing:
        print(f"\nWarning: {len(missing)} training datasets not present in the CSV:")
        for ds in sorted(missing):
            print(f"  - {ds}")
    print(f"\nSaved to {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add a 'Quartile Training' column to a metrics CSV.")
    parser.add_argument("input_file", help="Input CSV (must have a 'dataset' column).")
    parser.add_argument("output_file", help="Output CSV path.")
    args = parser.parse_args()

    if not Path(args.input_file).exists():
        sys.exit(f"Error: input file '{args.input_file}' not found.")
    add_column(args.input_file, args.output_file)


if __name__ == "__main__":
    main()
