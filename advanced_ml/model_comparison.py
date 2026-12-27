"""Compare baseline regressors with leakage-safe feature and preprocessing pipelines.

Run from the project root with:
    python -m advanced_ml.model_comparison

Only data/train.csv is read. Kaggle test.csv is kept separate, and no
hyperparameter search or model artifact is created.
"""

from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeRegressor

from advanced_ml.feature_engineering import create_features
from advanced_ml.preprocessing import (
    IDENTIFIER,
    RANDOM_STATE,
    TARGET,
    VALIDATION_SIZE,
    create_preprocessing_pipeline,
    identify_feature_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "model_comparison_outputs"
CV_SPLITS = 5

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def create_model_pipelines(
    numeric_columns: list[str], categorical_columns: list[str]
) -> dict[str, Pipeline]:
    """Create baseline models with feature engineering and preprocessing inside."""
    estimators: dict[str, RegressorMixin] = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }

    xgboost_available = find_spec("xgboost") is not None
    if xgboost_available:
        from xgboost import XGBRegressor

        estimators["XGBoost"] = XGBRegressor(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1,
            objective="reg:squarederror",
        )

    pipelines = {}
    for name, estimator in estimators.items():
        pipelines[name] = Pipeline(
            steps=[
                (
                    "feature_engineering",
                    FunctionTransformer(create_features, validate=False),
                ),
                (
                    "preprocessing",
                    create_preprocessing_pipeline(
                        numeric_columns, categorical_columns
                    ),
                ),
                ("regressor", estimator),
            ]
        )

    return pipelines


def evaluate_models(
    pipelines: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> pd.DataFrame:
    """Run shared five-fold CV and one holdout evaluation for each pipeline."""
    folds = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for name, pipeline in pipelines.items():
        fold_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=folds,
            scoring=SCORING,
            return_train_score=False,
            n_jobs=1,
        )

        pipeline.fit(X_train, y_train)
        validation_predictions = pipeline.predict(X_validation)

        rows.append(
            {
                "model": name,
                "cv_mae_mean": float(-np.mean(fold_scores["test_mae"])),
                "cv_mae_std": float(np.std(-fold_scores["test_mae"], ddof=1)),
                "cv_rmse_mean": float(-np.mean(fold_scores["test_rmse"])),
                "cv_rmse_std": float(np.std(-fold_scores["test_rmse"], ddof=1)),
                "cv_r2_mean": float(np.mean(fold_scores["test_r2"])),
                "cv_r2_std": float(np.std(fold_scores["test_r2"], ddof=1)),
                "validation_mae": float(
                    mean_absolute_error(y_validation, validation_predictions)
                ),
                "validation_rmse": float(
                    mean_squared_error(y_validation, validation_predictions) ** 0.5
                ),
                "validation_r2": float(
                    r2_score(y_validation, validation_predictions)
                ),
            }
        )

    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)


def write_comparison_report(
    results: pd.DataFrame,
    output_path: Path,
    training_rows: int,
    validation_rows: int,
    numeric_count: int,
    categorical_count: int,
    xgboost_included: bool,
) -> None:
    """Write the evaluation setup, metrics, and CV-RMSE leader."""
    best = results.iloc[0]
    table_columns = [
        "model",
        "cv_mae_mean",
        "cv_rmse_mean",
        "cv_r2_mean",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
    ]
    display_table = results[table_columns].to_string(
        index=False,
        formatters={
            column: "{:,.4f}".format
            for column in table_columns
            if column != "model"
        },
    )
    lines = [
        "Baseline Model Comparison - Kaggle House Prices",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        "Kaggle test.csv was not read.",
        f"Training split rows: {training_rows}",
        f"Validation split rows: {validation_rows}",
        f"Numeric input columns: {numeric_count}",
        f"Categorical input columns: {categorical_count}",
        f"Cross-validation: {CV_SPLITS}-fold shuffled KFold on training split only.",
        "The same split, folds, scoring metrics, and preprocessing steps were used for each model.",
        "Feature engineering, imputation, and one-hot encoding are inside each model pipeline.",
        "SalePrice is the target and is excluded from pipeline inputs.",
        f"XGBoost included: {xgboost_included}",
        "Hyperparameter tuning: not performed.",
        "No trained model was saved.",
        "",
        "Mean 5-fold CV metrics and holdout validation metrics:",
        "Lower MAE and RMSE are better; higher R2 is better.",
        display_table,
        "",
        f"Lowest mean CV RMSE: {best['model']} ({best['cv_rmse_mean']:,.2f}).",
        "This identifies the strongest baseline in this comparison; it does not establish",
        "an improvement over the existing project model or a Kaggle test score.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Compare baseline models using only the Kaggle training CSV."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    data = pd.read_csv(TRAIN_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {TRAIN_PATH}")

    y = data[TARGET].copy()
    X = data.drop(columns=[TARGET, IDENTIFIER], errors="ignore")
    X_train, X_validation, y_train, y_validation = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    # Inspect one training row only to define the stable feature schema.
    schema_features = create_features(X_train.iloc[:1])
    numeric_columns, categorical_columns = identify_feature_columns(schema_features)
    pipelines = create_model_pipelines(numeric_columns, categorical_columns)

    results = evaluate_models(
        pipelines,
        X_train,
        y_train,
        X_validation,
        y_validation,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "model_comparison_results.csv", index=False)
    write_comparison_report(
        results,
        OUTPUT_DIR / "model_comparison_report.txt",
        len(X_train),
        len(X_validation),
        len(numeric_columns),
        len(categorical_columns),
        "XGBoost" in pipelines,
    )

    print(f"Training rows: {len(X_train)}; validation rows: {len(X_validation)}")
    print(f"Models compared: {', '.join(results['model'].tolist())}")
    print(f"Lowest mean CV RMSE: {results.iloc[0]['model']}")
    print(results.to_string(index=False))
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
