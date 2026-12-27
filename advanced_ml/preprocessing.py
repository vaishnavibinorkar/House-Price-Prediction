"""Leakage-safe preprocessing for the Kaggle House Prices training data.

Run from the project root with:
    python -m advanced_ml.preprocessing

The script reads only data/train.csv, fits preprocessing on a training split,
and transforms a validation split without fitting on it. No prediction model
is trained.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from advanced_ml.feature_engineering import create_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "preprocessing_outputs"
TARGET = "SalePrice"
IDENTIFIER = "Id"
RANDOM_STATE = 42
VALIDATION_SIZE = 0.2


def identify_feature_columns(features: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separate numeric and categorical input columns by their data types."""
    numeric_columns = features.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        column
        for column in features.columns
        if is_object_dtype(features[column].dtype)
        or is_string_dtype(features[column].dtype)
        or isinstance(features[column].dtype, pd.CategoricalDtype)
    ]

    recognized = set(numeric_columns) | set(categorical_columns)
    unrecognized = [column for column in features.columns if column not in recognized]
    if unrecognized:
        raise TypeError(f"Unsupported feature data types in columns: {unrecognized}")
    if not numeric_columns or not categorical_columns:
        raise ValueError("Expected at least one numeric and one categorical feature.")

    return numeric_columns, categorical_columns


def create_preprocessing_pipeline(
    numeric_columns: list[str], categorical_columns: list[str]
) -> Pipeline:
    """Build imputation and encoding steps without fitting them."""
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )
    return Pipeline(steps=[("preprocessor", column_transformer)])


def contains_missing_values(transformed_data: object) -> bool:
    """Check dense or sparse transformed data for NaN values."""
    values = transformed_data.data if sparse.issparse(transformed_data) else transformed_data
    return bool(np.isnan(values).any())


def write_report(
    output_path: Path,
    numeric_columns: list[str],
    categorical_columns: list[str],
    train_features: pd.DataFrame,
    validation_features: pd.DataFrame,
    transformed_train: object,
    transformed_validation: object,
    unseen_category_shape: tuple[int, ...],
) -> None:
    """Save a concise report of the preprocessing checks."""
    lines = [
        "Preprocessing Validation - Kaggle House Prices",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        "Kaggle test.csv was not read.",
        f"Training rows used to fit preprocessing: {len(train_features)}",
        f"Validation rows transformed only: {len(validation_features)}",
        f"Numeric input columns: {len(numeric_columns)}",
        f"Categorical input columns: {len(categorical_columns)}",
        f"Missing input cells in training split: {int(train_features.isna().sum().sum())}",
        f"Missing input cells in validation split: {int(validation_features.isna().sum().sum())}",
        f"Transformed training shape: {transformed_train.shape}",
        f"Transformed validation shape: {transformed_validation.shape}",
        f"Transformed training contains NaN: {contains_missing_values(transformed_train)}",
        f"Transformed validation contains NaN: {contains_missing_values(transformed_validation)}",
        f"Unseen-category validation shape: {unseen_category_shape}",
        "",
        "Preprocessing steps:",
        "  Numeric columns: median imputation.",
        "  Categorical columns: most-frequent imputation, then one-hot encoding.",
        "  OneHotEncoder uses handle_unknown='ignore'.",
        "  The preprocessing pipeline was fit on the training split only.",
        "  No estimator or prediction model was trained.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Fit preprocessing on a training split and validate the transformed shape."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    training_data = pd.read_csv(TRAIN_PATH)
    if TARGET not in training_data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {TRAIN_PATH}")

    target = training_data[TARGET].copy()
    features = create_features(training_data).drop(columns=[IDENTIFIER], errors="ignore")
    numeric_columns, categorical_columns = identify_feature_columns(features)

    train_features, validation_features, _, _ = train_test_split(
        features,
        target,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    preprocessing_pipeline = create_preprocessing_pipeline(
        numeric_columns, categorical_columns
    )
    transformed_train = preprocessing_pipeline.fit_transform(train_features)
    transformed_validation = preprocessing_pipeline.transform(validation_features)

    expected_validation_rows = len(validation_features)
    expected_transformed_columns = transformed_train.shape[1]
    if transformed_train.shape[0] != len(train_features):
        raise AssertionError("Transformed training row count does not match the input.")
    if transformed_validation.shape != (
        expected_validation_rows,
        expected_transformed_columns,
    ):
        raise AssertionError("Transformed validation shape does not match training output.")
    if contains_missing_values(transformed_train) or contains_missing_values(
        transformed_validation
    ):
        raise AssertionError("Missing values remain after preprocessing.")

    unseen_category_sample = validation_features.iloc[[0]].copy()
    unseen_category_sample.loc[:, categorical_columns[0]] = (
        "__unseen_category_validation__"
    )
    transformed_unseen_category = preprocessing_pipeline.transform(
        unseen_category_sample
    )
    if transformed_unseen_category.shape[1] != expected_transformed_columns:
        raise AssertionError("An unseen category changed the encoded feature count.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_report(
        OUTPUT_DIR / "preprocessing_report.txt",
        numeric_columns,
        categorical_columns,
        train_features,
        validation_features,
        transformed_train,
        transformed_validation,
        transformed_unseen_category.shape,
    )

    print(f"Training rows used to fit preprocessing: {len(train_features)}")
    print(f"Validation rows transformed: {len(validation_features)}")
    print(f"Numeric input columns: {len(numeric_columns)}")
    print(f"Categorical input columns: {len(categorical_columns)}")
    print(f"Transformed training shape: {transformed_train.shape}")
    print(f"Transformed validation shape: {transformed_validation.shape}")
    print("Missing values remain after preprocessing: False")
    print("Unseen category handled without changing encoded feature count: True")
    print(f"Report saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
