"""Create safe, reusable features for the Kaggle House Prices dataset.

Run from any directory with:
    python advanced_ml/feature_engineering.py

The script reads only data/train.csv. It excludes SalePrice from the returned
feature table and writes a small preview and validation report to
advanced_ml/feature_engineering_outputs/.
"""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "feature_engineering_outputs"
TARGET = "SalePrice"

FEATURE_SOURCES = {
    "TotalSF": ["GrLivArea", "TotalBsmtSF"],
    "HouseAge": ["YrSold", "YearBuilt"],
    "TotalBathrooms": ["FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"],
    "TotalPorchSF": [
        "OpenPorchSF",
        "EnclosedPorch",
        "3SsnPorch",
        "ScreenPorch",
        "WoodDeckSF",
    ],
}

BATHROOM_WEIGHTS = {
    "FullBath": 1.0,
    "HalfBath": 0.5,
    "BsmtFullBath": 1.0,
    "BsmtHalfBath": 0.5,
}

FEATURE_EXPLANATIONS = {
    "TotalSF": "Above-ground living area plus basement area, in square feet.",
    "HouseAge": "Year sold minus year built; the home's age when it was sold.",
    "TotalBathrooms": "Full baths count as 1 and half baths as 0.5, including basement baths.",
    "TotalPorchSF": "Porch areas plus wood deck area, in square feet.",
}


def create_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of input features with derived columns and no target column.

    A derived feature is created only when all its source columns are present.
    If any source value is missing, its derived value remains missing rather
    than assuming the unknown value is zero.
    """
    features = data.drop(columns=[TARGET], errors="ignore").copy()

    for feature_name, source_columns in FEATURE_SOURCES.items():
        if feature_name in features.columns:
            raise ValueError(
                f"Input already contains {feature_name!r}; pass the raw dataset "
                "to avoid overwriting an existing column."
            )
        if not all(column in features.columns for column in source_columns):
            continue

        source_data = features[source_columns].apply(pd.to_numeric, errors="raise")
        if feature_name == "HouseAge":
            features[feature_name] = source_data["YrSold"] - source_data["YearBuilt"]
        elif feature_name == "TotalBathrooms":
            weights = pd.Series(BATHROOM_WEIGHTS)
            features[feature_name] = source_data.mul(weights, axis="columns").sum(
                axis="columns", min_count=len(source_columns)
            )
        else:
            features[feature_name] = source_data.sum(
                axis="columns", min_count=len(source_columns)
            )

    return features


def validate_missing_value_behavior() -> None:
    """Check that missing sources are not silently converted to zero."""
    all_sources = sorted(
        {column for columns in FEATURE_SOURCES.values() for column in columns}
    )
    sample = pd.DataFrame([{column: 10.0 for column in all_sources}])
    sample.loc[0, "YrSold"] = 2020
    sample.loc[0, "YearBuilt"] = 2000

    for feature_name, source_columns in FEATURE_SOURCES.items():
        sample_with_missing_source = sample.copy()
        sample_with_missing_source.loc[0, source_columns[0]] = np.nan
        result = create_features(sample_with_missing_source)
        if not pd.isna(result.loc[0, feature_name]):
            raise AssertionError(
                f"{feature_name} should remain missing when a source value is missing."
            )


def validate_training_features(
    training_data: pd.DataFrame, features: pd.DataFrame
) -> None:
    """Check feature availability, target exclusion, row preservation, and values."""
    if TARGET in features.columns:
        raise AssertionError(f"{TARGET} must not be included in model input features.")
    if len(features) != len(training_data):
        raise AssertionError("Feature engineering must preserve the number of rows.")

    for feature_name, source_columns in FEATURE_SOURCES.items():
        sources_available = all(column in training_data.columns for column in source_columns)
        if sources_available != (feature_name in features.columns):
            raise AssertionError(
                f"{feature_name} availability does not match its source columns."
            )

    expected_values = {}
    if all(column in training_data.columns for column in FEATURE_SOURCES["TotalSF"]):
        expected_values["TotalSF"] = (
            training_data["GrLivArea"] + training_data["TotalBsmtSF"]
        )
    if all(column in training_data.columns for column in FEATURE_SOURCES["HouseAge"]):
        expected_values["HouseAge"] = (
            training_data["YrSold"] - training_data["YearBuilt"]
        )
    if all(
        column in training_data.columns
        for column in FEATURE_SOURCES["TotalBathrooms"]
    ):
        expected_values["TotalBathrooms"] = (
            training_data["FullBath"]
            + 0.5 * training_data["HalfBath"]
            + training_data["BsmtFullBath"]
            + 0.5 * training_data["BsmtHalfBath"]
        )
    if all(
        column in training_data.columns for column in FEATURE_SOURCES["TotalPorchSF"]
    ):
        expected_values["TotalPorchSF"] = (
            training_data["OpenPorchSF"]
            + training_data["EnclosedPorch"]
            + training_data["3SsnPorch"]
            + training_data["ScreenPorch"]
            + training_data["WoodDeckSF"]
        )
    for feature_name, expected in expected_values.items():
        if feature_name not in features.columns:
            continue
        if not np.allclose(
            features[feature_name].to_numpy(),
            expected.to_numpy(),
            equal_nan=True,
        ):
            raise AssertionError(f"Generated values for {feature_name} are incorrect.")


def write_validation_report(
    training_data: pd.DataFrame, features: pd.DataFrame, output_path: Path
) -> None:
    """Save human-readable feature definitions and train-data validation results."""
    lines = [
        "Feature Engineering Validation - Kaggle House Prices",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        f"Training rows checked: {len(training_data)}",
        f"SalePrice excluded from engineered inputs: {TARGET not in features.columns}",
        "Feature calculations use source columns only; no model was trained.",
        "",
        "Created features:",
    ]

    for feature_name, source_columns in FEATURE_SOURCES.items():
        if feature_name not in features.columns:
            unavailable = [column for column in source_columns if column not in features.columns]
            lines.append(
                f"  {feature_name}: skipped; missing source columns: {', '.join(unavailable)}"
            )
            continue

        values = features[feature_name]
        lines.extend(
            [
                f"  {feature_name}: {FEATURE_EXPLANATIONS[feature_name]}",
                f"    Sources: {', '.join(source_columns)}",
                f"    Rows with missing derived values: {int(values.isna().sum())}",
                f"    Minimum / median / maximum: "
                f"{values.min():,.2f} / {values.median():,.2f} / {values.max():,.2f}",
            ]
        )

    preview_columns = [name for name in FEATURE_SOURCES if name in features.columns]
    lines.extend(
        [
            "",
            "First three training-row examples (derived features only):",
            features[preview_columns].head(3).to_string(index=False),
            "",
            "Validation checks passed: source availability, row count, target exclusion, "
            "feature arithmetic, and missing-source propagation.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Generate and validate engineered training features without fitting a model."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_data = pd.read_csv(TRAIN_PATH)
    features = create_features(training_data)
    validate_training_features(training_data, features)
    validate_missing_value_behavior()

    preview_columns = [name for name in FEATURE_SOURCES if name in features.columns]
    features[preview_columns].head(10).to_csv(
        OUTPUT_DIR / "feature_engineering_preview.csv", index=False
    )
    write_validation_report(
        training_data, features, OUTPUT_DIR / "feature_engineering_report.txt"
    )

    print(f"Training rows validated: {len(training_data)}")
    print(f"New features created: {', '.join(preview_columns)}")
    print(f"{TARGET} included as an input feature: {TARGET in features.columns}")
    print(f"Validation report saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
