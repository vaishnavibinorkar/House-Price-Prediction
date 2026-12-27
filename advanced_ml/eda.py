"""Exploratory data analysis for the Kaggle House Prices training data.

Run from any directory with:
    python advanced_ml/eda.py

The script reads only data/train.csv and writes its reports and charts to
advanced_ml/eda_outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pandas.api.types import is_object_dtype, is_string_dtype


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "eda_outputs"
TARGET = "SalePrice"


def create_missing_values_report(data: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted report of columns that contain missing values."""
    missing_count = data.isna().sum()
    report = pd.DataFrame(
        {
            "column": data.columns,
            "missing_count": missing_count.values,
            "missing_percent": (missing_count / len(data) * 100).values,
            "dtype": data.dtypes.astype(str).values,
        }
    )
    return (
        report.loc[report["missing_count"] > 0]
        .sort_values("missing_count", ascending=False)
        .reset_index(drop=True)
    )


def save_visualizations(data: pd.DataFrame, output_dir: Path) -> None:
    """Create training-data plots without fitting any predictive model."""
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(data[TARGET], kde=True, ax=ax)
    ax.set(title="Sale Price Distribution", xlabel="Sale price", ylabel="Homes")
    fig.tight_layout()
    fig.savefig(output_dir / "sale_price_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(np.log1p(data[TARGET]), kde=True, ax=ax)
    ax.set(
        title="Log-Scaled Sale Price Distribution",
        xlabel="Natural log of sale price plus one",
        ylabel="Homes",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "log_sale_price_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(data=data, x="GrLivArea", y=TARGET, alpha=0.65, ax=ax)
    ax.set(
        title="Above-Ground Living Area and Sale Price",
        xlabel="Above-ground living area (square feet)",
        ylabel="Sale price",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "living_area_vs_sale_price.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data, x="OverallQual", y=TARGET, ax=ax)
    ax.set(
        title="Sale Price by Overall Quality",
        xlabel="Overall quality rating",
        ylabel="Sale price",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "sale_price_by_quality.png", dpi=150)
    plt.close(fig)

    numeric_data = data.select_dtypes(include="number")
    target_correlations = numeric_data.corr()[TARGET].drop(TARGET).abs()
    strongest_features = target_correlations.nlargest(15).index.tolist()
    correlation_columns = strongest_features + [TARGET]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        numeric_data[correlation_columns].corr(),
        cmap="coolwarm",
        center=0,
        annot=False,
        ax=ax,
    )
    ax.set_title("Correlations for Sale Price and Its 15 Strongest Numeric Associations")
    fig.tight_layout()
    fig.savefig(output_dir / "numeric_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    missing_report = create_missing_values_report(data)
    top_missing = missing_report.head(20).sort_values("missing_count")
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(data=top_missing, x="missing_count", y="column", color="steelblue", ax=ax)
    ax.set(
        title="Columns with the Most Missing Values",
        xlabel="Missing training rows",
        ylabel="Column",
    )
    fig.tight_layout()
    fig.savefig(output_dir / "top_missing_values.png", dpi=150)
    plt.close(fig)


def write_summary(data: pd.DataFrame, missing_report: pd.DataFrame, output_path: Path) -> None:
    """Write a concise, data-derived text summary for the EDA run."""
    numeric_data = data.select_dtypes(include="number")
    categorical_count = sum(
        is_object_dtype(dtype)
        or is_string_dtype(dtype)
        or isinstance(dtype, pd.CategoricalDtype)
        for dtype in data.dtypes
    )
    correlations = numeric_data.corr()[TARGET].drop(TARGET).sort_values(
        key=lambda values: values.abs(), ascending=False
    )
    target_skew = data[TARGET].skew()
    if target_skew > 0.5:
        skew_description = "right-skewed (a longer tail toward higher prices)"
    elif target_skew < -0.5:
        skew_description = "left-skewed (a longer tail toward lower prices)"
    else:
        skew_description = "fairly symmetric"

    lines = [
        "Advanced EDA - Kaggle House Prices training data",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        f"Rows: {len(data)}",
        f"Columns, including target: {len(data.columns)}",
        f"Numeric columns: {len(numeric_data.columns)}",
        f"Categorical columns: {categorical_count}",
        f"Columns with missing values: {len(missing_report)}",
        f"Missing cells in total: {int(data.isna().sum().sum())}",
        "",
        "SalePrice summary:",
        f"  Mean: {data[TARGET].mean():,.2f}",
        f"  Median: {data[TARGET].median():,.2f}",
        f"  Standard deviation: {data[TARGET].std():,.2f}",
        f"  Minimum: {data[TARGET].min():,.2f}",
        f"  25th percentile: {data[TARGET].quantile(0.25):,.2f}",
        f"  75th percentile: {data[TARGET].quantile(0.75):,.2f}",
        f"  Maximum: {data[TARGET].max():,.2f}",
        f"  Skewness: {target_skew:.3f} ({skew_description})",
        "",
        "Numeric features most correlated with SalePrice:",
    ]
    lines.extend(f"  {feature}: {value:.3f}" for feature, value in correlations.head(10).items())
    lines.extend(
        [
            "",
            "Columns with the most missing values:",
        ]
    )
    lines.extend(
        f"  {row.column}: {int(row.missing_count)} rows ({row.missing_percent:.1f}%)"
        for row in missing_report.head(10).itertuples(index=False)
    )
    lines.extend(
        [
            "",
            "Interpretation note: Correlation describes association, not causation.",
            "Missing values are reported as-is; this EDA does not impute or transform data.",
            "Only data/train.csv is read. No validation split, model training, or feature engineering is performed.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run EDA using the Kaggle training CSV and save separate outputs."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(TRAIN_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {TRAIN_PATH}")

    missing_report = create_missing_values_report(data)
    missing_report.to_csv(OUTPUT_DIR / "missing_values.csv", index=False)
    save_visualizations(data, OUTPUT_DIR)
    write_summary(data, missing_report, OUTPUT_DIR / "eda_summary.txt")

    print(f"Training rows analyzed: {len(data)}")
    print(f"Columns with missing values: {len(missing_report)}")
    print(f"EDA outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
