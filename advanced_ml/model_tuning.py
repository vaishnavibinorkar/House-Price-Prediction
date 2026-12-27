"""Tune Gradient Boosting and interpret its feature importances.

Run from the project root with:
    python -m advanced_ml.model_tuning

Only data/train.csv is read. The Stage 4 validation split is reused, the
preprocessing pipeline is fitted inside cross-validation, and no final model
or Kaggle submission is saved.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from advanced_ml.feature_engineering import FEATURE_EXPLANATIONS, create_features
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
DESCRIPTION_PATH = PROJECT_ROOT / "data" / "data_description.txt"
OUTPUT_DIR = Path(__file__).resolve().parent / "model_tuning_outputs"
CV_SPLITS = 5
SEARCH_ITERATIONS = 25

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}

PARAMETER_DISTRIBUTIONS = {
    "regressor__n_estimators": [100, 150, 200, 300, 400],
    "regressor__learning_rate": [0.01, 0.03, 0.05, 0.075, 0.1, 0.15],
    "regressor__max_depth": [2, 3, 4, 5],
    "regressor__min_samples_split": [2, 5, 10, 20],
    "regressor__min_samples_leaf": [1, 2, 4, 8],
    "regressor__subsample": [0.6, 0.75, 0.85, 1.0],
}

BASELINE_PARAMETERS = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "subsample": 1.0,
}


def create_gradient_boosting_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    estimator: GradientBoostingRegressor,
) -> Pipeline:
    """Put feature engineering, preprocessing, and the estimator in one pipeline."""
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(create_features, validate=False),
            ),
            (
                "preprocessing",
                create_preprocessing_pipeline(numeric_columns, categorical_columns),
            ),
            ("regressor", estimator),
        ]
    )


def load_feature_descriptions() -> dict[str, str]:
    """Read one-line field definitions for report explanations."""
    descriptions = {}
    if not DESCRIPTION_PATH.is_file():
        return descriptions

    for line in DESCRIPTION_PATH.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*([A-Za-z0-9]+):\s*(.*?)\s*$", line)
        if match and match.group(2):
            descriptions[match.group(1)] = match.group(2)
    return descriptions


def explain_encoded_feature(
    feature_name: str,
    categorical_columns: list[str],
    descriptions: dict[str, str],
) -> str:
    """Explain an encoded or numeric feature in plain language."""
    numeric_prefix = "numeric__"
    categorical_prefix = "categorical__"

    if feature_name.startswith(numeric_prefix):
        source_name = feature_name[len(numeric_prefix) :]
        return FEATURE_EXPLANATIONS.get(
            source_name,
            descriptions.get(source_name, f"Numeric value for {source_name}."),
        )

    if feature_name.startswith(categorical_prefix):
        encoded_name = feature_name[len(categorical_prefix) :]
        for source_name in sorted(categorical_columns, key=len, reverse=True):
            prefix = f"{source_name}_"
            if encoded_name.startswith(prefix):
                category_value = encoded_name[len(prefix) :]
                source_description = descriptions.get(
                    source_name, f"{source_name} category"
                )
                return (
                    f"Indicator for category {category_value!r} of "
                    f"{source_description.lower()}."
                )
        return f"One-hot encoded category: {encoded_name}."

    return f"Model input feature: {feature_name}."


def evaluate_predictions(
    estimator: Pipeline, X_validation: pd.DataFrame, y_validation: pd.Series
) -> dict[str, float]:
    """Calculate holdout metrics for a fitted pipeline."""
    predictions = estimator.predict(X_validation)
    return {
        "mae": float(mean_absolute_error(y_validation, predictions)),
        "rmse": float(mean_squared_error(y_validation, predictions) ** 0.5),
        "r2": float(r2_score(y_validation, predictions)),
    }


def create_tuning_results(search: RandomizedSearchCV) -> pd.DataFrame:
    """Convert randomized-search scores into a readable table."""
    cv_results = search.cv_results_
    table = pd.DataFrame(
        {
            parameter.removeprefix("regressor__"): [
                candidate[parameter] for candidate in cv_results["params"]
            ]
            for parameter in PARAMETER_DISTRIBUTIONS
        }
    )
    for metric in ("mae", "rmse"):
        table[f"cv_train_{metric}_mean"] = -np.asarray(
            cv_results[f"mean_train_{metric}"], dtype=float
        )
        table[f"cv_{metric}_mean"] = -np.asarray(
            cv_results[f"mean_test_{metric}"], dtype=float
        )
        table[f"cv_{metric}_std"] = np.asarray(
            cv_results[f"std_test_{metric}"], dtype=float
        )
    table["cv_r2_mean"] = np.asarray(cv_results["mean_test_r2"], dtype=float)
    table["cv_r2_std"] = np.asarray(cv_results["std_test_r2"], dtype=float)
    table["rank_by_cv_rmse"] = np.asarray(
        cv_results["rank_test_rmse"], dtype=int
    )
    return table.sort_values("rank_by_cv_rmse").reset_index(drop=True)


def create_comparison_table(
    baseline_cv: dict[str, np.ndarray],
    baseline_validation: dict[str, float],
    tuned_cv_row: pd.Series,
    tuned_validation: dict[str, float],
) -> pd.DataFrame:
    """Create a direct baseline-versus-tuned metrics table."""
    return pd.DataFrame(
        [
            {
                "model": "Stage 4 Gradient Boosting baseline",
                "cv_mae_mean": float(-np.mean(baseline_cv["test_mae"])),
                "cv_rmse_mean": float(-np.mean(baseline_cv["test_rmse"])),
                "cv_r2_mean": float(np.mean(baseline_cv["test_r2"])),
                "cv_train_rmse_mean": float(-np.mean(baseline_cv["train_rmse"])),
                "validation_mae": baseline_validation["mae"],
                "validation_rmse": baseline_validation["rmse"],
                "validation_r2": baseline_validation["r2"],
            },
            {
                "model": "Tuned Gradient Boosting",
                "cv_mae_mean": float(-tuned_cv_row["mean_test_mae"]),
                "cv_rmse_mean": float(-tuned_cv_row["mean_test_rmse"]),
                "cv_r2_mean": float(tuned_cv_row["mean_test_r2"]),
                "cv_train_rmse_mean": float(-tuned_cv_row["mean_train_rmse"]),
                "validation_mae": tuned_validation["mae"],
                "validation_rmse": tuned_validation["rmse"],
                "validation_r2": tuned_validation["r2"],
            },
        ]
    )


def write_report(
    output_path: Path,
    comparison: pd.DataFrame,
    best_parameters: dict[str, object],
    tuning_results: pd.DataFrame,
    feature_importance: pd.DataFrame,
    training_rows: int,
    validation_rows: int,
    numeric_count: int,
    categorical_count: int,
    descriptions: dict[str, str],
) -> None:
    """Write tuning choices, validation comparison, importances, and gap notes."""
    baseline = comparison.iloc[0]
    tuned = comparison.iloc[1]
    importance_lines = []
    for row in feature_importance.head(15).itertuples(index=False):
        explanation = explain_encoded_feature(
            row.feature,
            feature_importance.attrs["categorical_columns"],
            descriptions,
        )
        importance_lines.append(
            f"  {row.rank}. {row.feature} ({row.importance:.4f}): {explanation}"
        )

    baseline_vs_tuned = pd.DataFrame(
        [
            {
                "model": row.model,
                "cv_mae_mean": row.cv_mae_mean,
                "cv_rmse_mean": row.cv_rmse_mean,
                "cv_r2_mean": row.cv_r2_mean,
                "cv_train_rmse_mean": row.cv_train_rmse_mean,
                "validation_mae": row.validation_mae,
                "validation_rmse": row.validation_rmse,
                "validation_r2": row.validation_r2,
            }
            for row in comparison.itertuples(index=False)
        ]
    ).to_string(
        index=False,
        formatters={
            column: "{:,.4f}".format
            for column in comparison.columns
            if column != "model"
        },
    )

    cv_gap = tuned["cv_rmse_mean"] - tuned["cv_train_rmse_mean"]
    cv_gap_percent = (
        cv_gap / tuned["cv_train_rmse_mean"] * 100
        if tuned["cv_train_rmse_mean"]
        else float("nan")
    )
    validation_gap = tuned["validation_rmse"] - tuned["cv_rmse_mean"]
    if cv_gap > 0:
        overfit_note = (
            f"Fold validation RMSE is {cv_gap:,.2f} ({cv_gap_percent:.1f}%) higher "
            "than fold training RMSE. This is a generalization gap and a possible "
            "overfitting signal, not proof by itself."
        )
    else:
        overfit_note = (
            "Fold validation RMSE is not higher than fold training RMSE, so this "
            "comparison shows no training-to-validation gap for the selected score."
        )

    if validation_gap > 0:
        holdout_note = (
            f"The outer validation RMSE is {validation_gap:,.2f} above the mean "
            "cross-validation RMSE."
        )
    else:
        holdout_note = (
            f"The outer validation RMSE is {abs(validation_gap):,.2f} below the mean "
            "cross-validation RMSE."
        )

    best_params_text = "\n".join(
        f"  {name}: {value}" for name, value in best_parameters.items()
    )
    top_candidate_columns = [
        "rank_by_cv_rmse",
        "n_estimators",
        "learning_rate",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
        "subsample",
        "cv_rmse_mean",
    ]
    top_candidates_text = tuning_results[top_candidate_columns].head(5).to_string(
        index=False,
        formatters={"cv_rmse_mean": "{:,.2f}".format},
    )

    lines = [
        "Gradient Boosting Tuning and Interpretation",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        "Kaggle test.csv was not read.",
        f"Training split rows: {training_rows}",
        f"Validation split rows: {validation_rows}",
        f"Numeric input columns: {numeric_count}",
        f"Categorical input columns: {categorical_count}",
        f"RandomizedSearchCV candidates: {len(tuning_results)}",
        f"Cross-validation: {CV_SPLITS}-fold shuffled KFold, random_state={RANDOM_STATE}.",
        "The Stage 4 80/20 split and random_state were reused.",
        "Feature engineering, imputation, and one-hot encoding are inside each pipeline.",
        "RandomizedSearchCV refits the winning pipeline on the training split only.",
        "SalePrice is the target and is excluded from input features.",
        "No full-data model fit or Kaggle submission was created.",
        "",
        "What tuning means:",
        "RandomizedSearchCV samples parameter combinations, evaluates each with the same",
        "five folds, and selects the combination with the lowest mean CV RMSE.",
        "",
        "Selected Gradient Boosting parameters:",
        best_params_text,
        "",
        "Holdout comparison (same validation rows):",
        "Lower MAE and RMSE are better; higher R2 is better.",
        baseline_vs_tuned,
        "",
        "The tuned model is better on validation RMSE than the baseline: "
        f"{tuned['validation_rmse'] < baseline['validation_rmse']}.",
        "This comparison describes these runs only; it is not a Kaggle test result.",
        "",
        f"Cross-validation overfitting check: {overfit_note}",
        holdout_note,
        "A train/validation gap is a warning to inspect, not a definitive overfitting diagnosis.",
        "",
        "Top 15 model feature importances:",
        "Importance is the model's tree-based split-importance score; it is not a causal effect.",
        *importance_lines,
        "",
        "Top five randomized-search candidates by mean CV RMSE:",
        top_candidates_text,
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Tune Gradient Boosting and evaluate it without using Kaggle test data."""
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

    schema_features = create_features(X_train.iloc[:1])
    numeric_columns, categorical_columns = identify_feature_columns(schema_features)
    folds = KFold(n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    baseline = create_gradient_boosting_pipeline(
        numeric_columns,
        categorical_columns,
        GradientBoostingRegressor(random_state=RANDOM_STATE),
    )
    baseline_cv = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=folds,
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )
    baseline.fit(X_train, y_train)
    baseline_validation = evaluate_predictions(baseline, X_validation, y_validation)

    tuning_pipeline = create_gradient_boosting_pipeline(
        numeric_columns,
        categorical_columns,
        GradientBoostingRegressor(random_state=RANDOM_STATE),
    )
    search = RandomizedSearchCV(
        estimator=tuning_pipeline,
        param_distributions=PARAMETER_DISTRIBUTIONS,
        n_iter=SEARCH_ITERATIONS,
        scoring=SCORING,
        refit="rmse",
        cv=folds,
        random_state=RANDOM_STATE,
        n_jobs=1,
        return_train_score=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    tuned_validation = evaluate_predictions(
        search.best_estimator_, X_validation, y_validation
    )

    best_index = search.best_index_
    best_cv_row = pd.Series(
        {
            name: values[best_index]
            for name, values in search.cv_results_.items()
            if name.startswith(("mean_test_", "mean_train_"))
        }
    )
    baseline_cv_scores = {
        "test_mae": baseline_cv["test_mae"],
        "test_rmse": baseline_cv["test_rmse"],
        "test_r2": baseline_cv["test_r2"],
        "train_rmse": baseline_cv["train_rmse"],
    }
    comparison = create_comparison_table(
        baseline_cv_scores,
        baseline_validation,
        best_cv_row,
        tuned_validation,
    )
    tuning_results = create_tuning_results(search)
    best_parameters = {
        name.removeprefix("regressor__"): value
        for name, value in search.best_params_.items()
    }

    fitted_preprocessor = search.best_estimator_.named_steps[
        "preprocessing"
    ].named_steps["preprocessor"]
    transformed_feature_names = fitted_preprocessor.get_feature_names_out()
    feature_importances = search.best_estimator_.named_steps[
        "regressor"
    ].feature_importances_
    if len(transformed_feature_names) != len(feature_importances):
        raise AssertionError("Feature names and model importances have different lengths.")

    feature_importance = pd.DataFrame(
        {
            "feature": transformed_feature_names,
            "importance": feature_importances,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    feature_importance.insert(0, "rank", np.arange(1, len(feature_importance) + 1))
    feature_importance.attrs["categorical_columns"] = categorical_columns
    descriptions = load_feature_descriptions()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "best_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(best_parameters, file, indent=2)
        file.write("\n")
    tuning_results.to_csv(OUTPUT_DIR / "randomized_search_results.csv", index=False)
    feature_importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "baseline_vs_tuned.csv", index=False)
    write_report(
        OUTPUT_DIR / "tuning_report.txt",
        comparison,
        best_parameters,
        tuning_results,
        feature_importance,
        len(X_train),
        len(X_validation),
        len(numeric_columns),
        len(categorical_columns),
        descriptions,
    )

    tuned_row = comparison.iloc[1]
    print(f"Training rows: {len(X_train)}; validation rows: {len(X_validation)}")
    print(f"Randomized search candidates: {len(tuning_results)}")
    print(f"Best parameters: {best_parameters}")
    print(f"Baseline validation RMSE: {comparison.iloc[0]['validation_rmse']:.2f}")
    print(f"Tuned validation RMSE: {tuned_row['validation_rmse']:.2f}")
    print(
        f"Tuned validation MAE: {tuned_row['validation_mae']:.2f}; "
        f"R2: {tuned_row['validation_r2']:.4f}"
    )
    print("Top 15 feature importances:")
    print(feature_importance.head(15).to_string(index=False))
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
