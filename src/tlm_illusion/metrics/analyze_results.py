"""Analyze per-dataset metrics: lift over the majority-class baseline.

Reads the per-dataset metrics CSV (columns include ``objtype``, ``accuracy``,
``baseline_accuracy``, ``cohen_kappa``, and optional per-model accuracy columns)
and reproduces the paper's headline analyses:

  * lift by task type (median/mean lift, worse-than-baseline counts);
  * "imbalance riders" (high raw accuracy, negligible lift);
  * datasets with negative Cohen's kappa (agreement worse than chance);
  * per-model lift comparison (Tabula-8B vs Base Llama / Alpaca / Alpaca+Q).

With ``--save-figures`` it also writes the Cohen's-kappa distribution and the
lift-by-task-type figures.

Lift is reported in percentage points (accuracy is on a 0-1 scale).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# Optional per-model accuracy columns -> display name. Lift is model_acc - baseline.
MODEL_ACCURACY_COLUMNS = {
    "Tabula-8B": "accuracy",
    "Base Llama3-8B": "Baseline Llama3 8B Accuracy",
    "Alpaca": "Alpaca Accuracy",
    "Alpaca+Q": "Alpaca with Quartile Accuracy",
}


def add_lift(df: pd.DataFrame) -> pd.DataFrame:
    """Add accuracy lift over the majority-class baseline."""
    df = df.copy()
    df["accuracy_lift"] = df["accuracy"] - df["baseline_accuracy"]
    if "n_classes" in df.columns:
        df["n_classes"] = df["n_classes"].fillna(2).astype(int)
    return df


def task_type_table(df: pd.DataFrame) -> pd.DataFrame:
    """Median/mean lift (pp) and worse-or-equal-to-baseline counts by task type."""
    rows = []
    for objtype, g in df.groupby("objtype"):
        worse_eq = (g["accuracy_lift"] <= 0).sum()
        rows.append({
            "task_type": objtype,
            "n": len(g),
            "median_lift_pp": 100 * g["accuracy_lift"].median(),
            "mean_lift_pp": 100 * g["accuracy_lift"].mean(),
            "n_worse_or_equal_baseline": int(worse_eq),
        })
    return pd.DataFrame(rows).sort_values("median_lift_pp")


def imbalance_riders(df: pd.DataFrame, acc_min: float = 0.8, lift_max: float = 0.1) -> pd.DataFrame:
    """High raw accuracy but negligible lift -> riding class imbalance."""
    riders = df[(df["accuracy"] > acc_min) & (df["accuracy_lift"] < lift_max)]
    cols = ["dataset", "objtype", "baseline_accuracy", "accuracy", "accuracy_lift", "cohen_kappa"]
    return riders[cols].sort_values("accuracy", ascending=False)


def negative_kappa(df: pd.DataFrame) -> pd.DataFrame:
    """Datasets with Cohen's kappa < 0 (agreement worse than chance)."""
    neg = df[df["cohen_kappa"] < 0]
    cols = ["dataset", "objtype", "baseline_accuracy", "accuracy", "accuracy_lift", "cohen_kappa"]
    return neg[cols].sort_values("cohen_kappa")


def model_lift_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Mean/median lift (pp) per available model, by task type."""
    rows = []
    for name, col in MODEL_ACCURACY_COLUMNS.items():
        if col not in df.columns:
            continue
        lift = df[col] - df["baseline_accuracy"]
        for objtype, idx in df.groupby("objtype").groups.items():
            sub = lift.loc[idx].dropna()
            if len(sub):
                rows.append({"model": name, "task_type": objtype,
                             "mean_lift_pp": 100 * sub.mean(), "median_lift_pp": 100 * sub.median()})
    return pd.DataFrame(rows)


def save_figures(df: pd.DataFrame, outdir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["cohen_kappa"].dropna(), bins=30, edgecolor="black", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", label="chance (κ=0)")
    ax.set_xlabel("Cohen's κ")
    ax.set_ylabel("number of datasets")
    ax.set_title("Distribution of Cohen's κ")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "kappa_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    df.assign(lift_pp=100 * df["accuracy_lift"]).boxplot(column="lift_pp", by="objtype", ax=ax)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("task type")
    ax.set_ylabel("accuracy lift (pp)")
    ax.set_title("Accuracy lift over majority baseline by task type")
    plt.suptitle("")
    fig.tight_layout()
    fig.savefig(outdir / "lift_by_task_type.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures to {outdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze per-dataset lift over the majority baseline.")
    parser.add_argument("metrics_csv", help="Per-dataset metrics CSV.")
    parser.add_argument("--save-figures", metavar="DIR", type=Path,
                        help="Also write the kappa-distribution and lift-by-task-type figures here.")
    args = parser.parse_args()

    df = add_lift(pd.read_csv(args.metrics_csv))
    pd.set_option("display.width", 200)

    print(f"Loaded {len(df)} datasets\n")
    print("=== Lift by task type ===")
    print(task_type_table(df).to_string(index=False))
    print(f"\nDatasets worse than or equal to baseline: {(df['accuracy_lift'] <= 0).sum()}")

    print("\n=== Imbalance riders (acc > 0.8, lift < 0.1) ===")
    print(imbalance_riders(df).to_string(index=False))

    print("\n=== Negative Cohen's kappa ===")
    neg = negative_kappa(df)
    print(f"{len(neg)} datasets with kappa < 0")
    print(neg.to_string(index=False))

    comparison = model_lift_comparison(df)
    if not comparison.empty:
        print("\n=== Per-model lift by task type ===")
        print(comparison.to_string(index=False))

    if args.save_figures:
        save_figures(df, args.save_figures)


if __name__ == "__main__":
    main()
