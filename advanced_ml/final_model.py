"""Deprecated Stage 6 workflow retained for backwards-compatible imports.

Use ``advanced_ml.train_model`` for training and
``advanced_ml.generate_submission`` for explicit submission generation.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split

from advanced_ml.feature_engineering import create_features
from advanced_ml.model_tuning import (
    BASELINE_PARAMETERS,
    create_gradient_boosting_pipeline,
)
from advanced_ml.preprocessing import (
    IDENTIFIER,
    RANDOM_STATE,
    TARGET,
    VALIDATION_SIZE,
    identify_feature_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADVANCED_ML_DIR = Path(__file__).resolve().parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "test.csv"
STAGE5_PARAMETERS_PATH = ADVANCED_ML_DIR / "model_tuning_outputs" / "best_parameters.json"
STAGE5_1_RESULTS_PATH = (
    ADVANCED_ML_DIR
    / "overfitting_analysis_outputs"
    / "generalization_comparison.csv"
)
MODEL_PATH = ADVANCED_ML_DIR / "house_price_model_advanced.pkl"
SUBMISSION_PATH = ADVANCED_ML_DIR / "submission_advanced.csv"
FINAL_REPORT_PATH = ADVANCED_ML_DIR / "final_model_report.txt"
COMPARISON_PATH = ADVANCED_ML_DIR / "final_model_comparison.csv"
SUBMISSION_REPORT_PATH = ADVANCED_ML_DIR / "submission_validation_report.txt"
CV_SPLITS = 5
EXPECTED_TRAIN_ROWS = 1460
EXPECTED_TEST_ROWS = 1459

def calculate_rmsle(y_true: pd.Series, predictions: np.ndarray) -> float:
    """Calculate RMSLE after clipping negative predictions to zero."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(predictions, dtype=float)
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("RMSLE inputs must contain only finite values.")
    if (actual < 0).any():
        raise ValueError("SalePrice values must be non-negative for RMSLE.")

    nonnegative_predictions = np.clip(predicted, 0, None)
    log_errors = np.log1p(nonnegative_predictions) - np.log1p(actual)
    return float(np.sqrt(np.mean(np.square(log_errors))))


def negative_rmsle_scorer(
    estimator: RegressorMixin, features: pd.DataFrame, target: pd.Series
) -> float:
    """Provide a sklearn scorer that clips predictions before calculating RMSLE."""
    predictions = estimator.predict(features)
    return -calculate_rmsle(target, predictions)


def metric_values(
    y_true: pd.Series, predictions: np.ndarray
) -> dict[str, float | int]:
    """Return metrics and negative-prediction count for one evaluation set."""
    predictions = np.asarray(predictions, dtype=float)
    if not np.isfinite(predictions).all():
        raise ValueError("Model predictions must contain only finite values.")

    return {
        "rmsle": calculate_rmsle(y_true, predictions),
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
        "negative_prediction_count": int((predictions < 0).sum()),
    }


def load_candidate_parameters() -> dict[str, dict[str, object]]:
    """Load Stage 5 parameters and construct the four requested candidates."""
    if not STAGE5_PARAMETERS_PATH.is_file():
        raise FileNotFoundError(
            f"Stage 5 parameters were not found: {STAGE5_PARAMETERS_PATH}"
        )
    if not STAGE5_1_RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Stage 5.1 results were not found: {STAGE5_1_RESULTS_PATH}"
        )

    tuned_parameters = json.loads(
        STAGE5_PARAMETERS_PATH.read_text(encoding="utf-8")
    )
    if set(tuned_parameters) != set(BASELINE_PARAMETERS):
        raise ValueError("Stage 5 parameters do not match the expected parameter set.")

    stage5_1_results = pd.read_csv(STAGE5_1_RESULTS_PATH)
    required_candidates = {
        "Lower subsample (0.8)": "subsample",
        "Higher min_samples_leaf (4)": "min_samples_leaf",
    }
    candidates = {
        "Stage 4 baseline Gradient Boosting": dict(BASELINE_PARAMETERS),
        "Stage 5 tuned Gradient Boosting": dict(tuned_parameters),
    }

    for scenario_name, parameter_name in required_candidates.items():
        selected = stage5_1_results.loc[
            stage5_1_results["configuration"] == scenario_name
        ]
        if len(selected) != 1:
            raise ValueError(
                f"Expected exactly one Stage 5.1 row for {scenario_name!r}."
            )
        parameters = dict(tuned_parameters)
        parameters[parameter_name] = selected.iloc[0][parameter_name]
        candidates[f"Stage 5.1 Gradient Boosting {scenario_name}"] = parameters

    return candidates


def score_candidate(
    name: str,
    parameters: dict[str, object],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
    numeric_columns: list[str],
    categorical_columns: list[str],
    folds: KFold,
) -> dict[str, object]:
    """Cross-validate and hold out-evaluate one pipeline candidate."""
    estimator = GradientBoostingRegressor(
        **parameters,
        random_state=RANDOM_STATE,
    )
    pipeline = create_gradient_boosting_pipeline(
        numeric_columns,
        categorical_columns,
        estimator,
    )
    cv_scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=folds,
        scoring={
            "rmsle": negative_rmsle_scorer,
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )

    pipeline.fit(X_train, y_train)
    validation_metrics = metric_values(
        y_validation, pipeline.predict(X_validation)
    )

    row: dict[str, object] = {"candidate": name, **parameters}
    for metric in ("rmsle", "mae", "rmse", "r2"):
        train_scores = np.asarray(cv_scores[f"train_{metric}"], dtype=float)
        validation_scores = np.asarray(cv_scores[f"test_{metric}"], dtype=float)
        if metric != "r2":
            train_scores = -train_scores
            validation_scores = -validation_scores
        row[f"cv_train_{metric}_mean"] = float(np.mean(train_scores))
        row[f"cv_train_{metric}_std"] = float(np.std(train_scores, ddof=1))
        row[f"cv_{metric}_mean"] = float(np.mean(validation_scores))
        row[f"cv_{metric}_std"] = float(np.std(validation_scores, ddof=1))

    row.update(
        {
            f"validation_{metric}": value
            for metric, value in validation_metrics.items()
        }
    )
    return row


def ensure_new_outputs() -> None:
    """Refuse to overwrite any requested Stage 6 output."""
    output_paths = [
        MODEL_PATH,
        SUBMISSION_PATH,
        FINAL_REPORT_PATH,
        COMPARISON_PATH,
        SUBMISSION_REPORT_PATH,
    ]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing Stage 6 output(s): "
            + ", ".join(existing)
        )


def write_new_text(path: Path, content: str) -> None:
    """Create a text artifact without overwriting an existing file."""
    with path.open("x", encoding="utf-8", newline="") as file:
        file.write(content)


def write_final_report(
    path: Path,
    comparison: pd.DataFrame,
    selected_candidate: pd.Series,
    selected_parameters: dict[str, object],
    training_rows: int,
) -> None:
    """Document the candidate selection, full-data fit, and its limits."""
    parameter_lines = "\n".join(
        f"  {name}: {value}" for name, value in selected_parameters.items()
    )
    validation_columns = [
        "candidate",
        "cv_rmsle_mean",
        "validation_rmsle",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
    ]
    validation_table = comparison[validation_columns].to_string(
        index=False,
        formatters={
            column: "{:,.5f}".format
            for column in validation_columns
            if column != "candidate"
        },
    )
    stage5_cv_std = selected_candidate["cv_rmsle_std"]
    lines = [
        "Final House Price Model Report",
        "",
        f"Training source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        f"Rows used for final fit: {training_rows}",
        "SalePrice was used only as the target; Id was excluded from model inputs.",
        "Feature engineering, imputation, one-hot encoding, and Gradient Boosting are in one pipeline.",
        "All candidate validation metrics used the same 80/20 split and random_state=42.",
        f"Candidates used the same {CV_SPLITS}-fold shuffled cross-validation splits.",
        "RMSLE clips negative predictions to zero before computing the log error.",
        "MAE, RMSE, and R2 use the unmodified validation predictions.",
        "",
        "Candidate comparison:",
        "Lower RMSLE, MAE, and RMSE are better; higher R2 is better.",
        validation_table,
        "",
        f"Selected candidate: {selected_candidate['candidate']}",
        f"Validation RMSLE: {selected_candidate['validation_rmsle']:.5f}",
        f"Mean CV RMSLE: {selected_candidate['cv_rmsle_mean']:.5f} "
        f"(fold standard deviation {stage5_cv_std:.5f})",
        f"Validation MAE: {selected_candidate['validation_mae']:,.2f}",
        f"Validation RMSE: {selected_candidate['validation_rmse']:,.2f}",
        f"Validation R2: {selected_candidate['validation_r2']:.5f}",
        "Selection used validation RMSLE as the primary metric, with CV RMSLE "
        "considered as a stability check.",
        "",
        "Selected Gradient Boosting parameters:",
        parameter_lines,
        "",
        f"A fresh pipeline was fitted on all {training_rows} rows of train.csv after "
        "candidate selection. The Kaggle test data was not used for selection or training.",
        f"The final pipeline was saved separately at {MODEL_PATH.relative_to(PROJECT_ROOT)}.",
        "The validation scores estimate performance on a held-out split; the final full-data "
        "pipeline was not evaluated on its training rows as if they were unseen.",
        "",
        "Limitations and overfitting concerns:",
        "Stage 5.1 showed a large gap between training-fold and held-out-fold RMSE for "
        "the tuned Gradient Boosting model. The present split/CV evaluation still has "
        "sampling variability, so the selected validation RMSLE is not a guarantee of "
        "Kaggle leaderboard performance.",
    ]
    write_new_text(path, "\n".join(lines) + "\n")


def write_submission_validation_report(
    path: Path,
    submission: pd.DataFrame,
    original_ids: pd.Series,
    raw_prediction_count: int,
) -> None:
    """Document checks on the saved CSV, including row order and ID validity."""
    validation_passed = (
        len(submission) == EXPECTED_TEST_ROWS
        and list(submission.columns) == [IDENTIFIER, TARGET]
        and not submission.isna().any().any()
        and not submission[IDENTIFIER].duplicated().any()
        and not (submission[TARGET] < 0).any()
        and np.isfinite(submission[TARGET]).all()
        and submission[IDENTIFIER]
        .reset_index(drop=True)
        .equals(original_ids.reset_index(drop=True))
    )
    report = [
        "Kaggle Submission Validation Report",
        "",
        f"File: {SUBMISSION_PATH.relative_to(PROJECT_ROOT)}",
        f"Rows: {len(submission)} (expected {EXPECTED_TEST_ROWS})",
        f"Columns: {list(submission.columns)}",
        f"Missing values: {int(submission.isna().sum().sum())}",
        f"Missing IDs: {int(submission[IDENTIFIER].isna().sum())}",
        f"Duplicate IDs: {int(submission[IDENTIFIER].duplicated().sum())}",
        f"Negative raw predictions clipped to zero: {raw_prediction_count}",
        f"Negative saved predictions: {int((submission[TARGET] < 0).sum())}",
        f"Non-finite saved predictions: {int((~np.isfinite(submission[TARGET])).sum())}",
        f"IDs match original test.csv values and order: "
        f"{submission[IDENTIFIER].reset_index(drop=True).equals(original_ids.reset_index(drop=True))}",
        f"Minimum SalePrice prediction: {submission[TARGET].min():,.2f}",
        f"Maximum SalePrice prediction: {submission[TARGET].max():,.2f}",
        "",
        f"Validation passed: {validation_passed}",
        "No file was uploaded to Kaggle.",
    ]
    write_new_text(path, "\n".join(report) + "\n")


def main() -> None:
    """Stop the deprecated combined workflow without training or writing files."""
    raise SystemExit(
        "advanced_ml.final_model is deprecated and will not train or generate "
        "submissions. Use advanced_ml.train_model and, separately, "
        "advanced_ml.generate_submission."
    )


if __name__ == "__main__":
    main()
