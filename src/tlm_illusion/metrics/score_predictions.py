"""Score a predictions JSONL produced by ``inference.run``.

Computes accuracy for both the model under test (``alpaca_prediction``) and the
reference Tabula-8B output (``tabula_prediction``) against the gold ``label``.
Accuracy is the basis for the paper's lift-over-majority-baseline analysis.
"""

from __future__ import annotations

import argparse
import json

from sklearn.metrics import accuracy_score


def load_predictions(path: str) -> tuple[list[str], list[str], list[str]]:
    """Return (gold_labels, alpaca_predictions, tabula_predictions)."""
    labels, alpaca, tabula = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            labels.append(row["label"])
            alpaca.append(row["alpaca_prediction"])
            tabula.append(row["tabula_prediction"])
    return labels, alpaca, tabula


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a predictions JSONL.")
    parser.add_argument("predictions_file", help="JSONL with label/alpaca_prediction/tabula_prediction.")
    args = parser.parse_args()

    labels, alpaca, tabula = load_predictions(args.predictions_file)
    print(f"Alpaca Accuracy: {accuracy_score(labels, alpaca):.4f}")
    print(f"Tabula Accuracy: {accuracy_score(labels, tabula):.4f}")


if __name__ == "__main__":
    main()
