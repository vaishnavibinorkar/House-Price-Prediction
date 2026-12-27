"""Analyze Gradient Boosting generalization with controlled complexity changes.

Run from the project root with:
    python -m advanced_ml.overfitting_analysis

The analysis reuses the Stage 4 split and five-fold scheme, reads only
data/train.csv, and saves all outputs inside advanced_ml/.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_validate, train_test_split

from advanced_ml.feature_engineering import create_features
from advanced_ml.model_tuning import (
    BASELINE_PARAMETERS,
    create_gradient_boosting_pipeline,
    evaluate_predictions,
)
from advanced_ml.preprocessing import (
    IDENTIFIER,
    RANDOM_STATE,
    TARGET,
    VALIDATION_SIZE,
    identify_feature_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
STAGE5_PARAMETERS_PATH = (
    Path(__file__).resolve().parent
    / "model_tuning_outputs"
    / "best_parameters.json"
)
OUTPUT_DIR = Path(__file__).resolve().parent / "overfitting_analysis_outputs"
CV_SPLITS = 5

SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


def load_stage5_parameters() -> dict[str, object]:
    """Load and validate the selected Stage 5 Gradient Boosting parameters."""
    if not STAGE5_PARAMETERS_PATH.is_file():
        raise FileNotFoundError(
            f"Stage 5 parameter file was not found: {STAGE5_PARAMETERS_PATH}"
        )

    parameters = json.loads(STAGE5_PARAMETERS_PATH.read_text(encoding="utf-8"))
    expected_names = set(BASELINE_PARAMETERS)
    if set(parameters) != expected_names:
        raise ValueError(
            "Stage 5 parameters do not contain the expected Gradient Boosting settings."
        )
    return parameters


def create_complexity_scenarios(
    tuned_parameters: dict[str, object],
) -> dict[str, dict[str, object]]:
    """Create one-factor comparisons and one combined regularized setting."""
    scenarios = {
        "Stage 4 baseline": dict(BASELINE_PARAMETERS),
        "Stage 5 tuned": dict(tuned_parameters),
    }

    shallower = dict(tuned_parameters)
    shallower["max_depth"] = 2
    scenarios["Lower max_depth (2)"] = shallower

    larger_leaf = dict(tuned_parameters)
    larger_leaf["min_samples_leaf"] = 4
    scenarios["Higher min_samples_leaf (4)"] = larger_leaf

    fewer_estimators = dict(tuned_parameters)
    fewer_estimators["n_estimators"] = 200
    scenarios["Lower n_estimators (200)"] = fewer_estimators

    lower_learning_rate = dict(tuned_parameters)
    lower_learning_rate["learning_rate"] = 0.03
    scenarios["Lower learning_rate (0.03)"] = lower_learning_rate

    subsampled = dict(tuned_parameters)
    subsampled["subsample"] = 0.8
    scenarios["Lower subsample (0.8)"] = subsampled

    regularized = dict(tuned_parameters)
    regularized.update(
        {
            "n_estimators": 300,
            "max_depth": 2,
            "min_samples_split": 10,
            "min_samples_leaf": 4,
            "subsample": 0.8,
        }
    )
    scenarios["Combined regularization"] = regularized
    return scenarios


def positive_scores(scores: np.ndarray, metric: str) -> np.ndarray:
    """Convert sklearn's negative loss scores back to positive error values."""
    return -scores if metric in {"mae", "rmse"} else scores


def evaluate_scenario(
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
    """Measure training-fold, held-out-fold, fit-training, and outer validation scores."""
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
        scoring=SCORING,
        return_train_score=True,
        n_jobs=1,
    )

    pipeline.fit(X_train, y_train)
    fit_training_metrics = evaluate_predictions(pipeline, X_train, y_train)
    validation_metrics = evaluate_predictions(pipeline, X_validation, y_validation)

    row: dict[str, object] = {"configuration": name, **parameters}
    for metric in ("mae", "rmse", "r2"):
        train_scores = positive_scores(cv_scores[f"train_{metric}"], metric)
        validation_scores = positive_scores(cv_scores[f"test_{metric}"], metric)
        row[f"cv_train_{metric}_mean"] = float(np.mean(train_scores))
        row[f"cv_train_{metric}_std"] = float(np.std(train_scores, ddof=1))
        row[f"cv_{metric}_mean"] = float(np.mean(validation_scores))
        row[f"cv_{metric}_std"] = float(np.std(validation_scores, ddof=1))
        row[f"fit_train_{metric}"] = fit_training_metrics[metric]
        row[f"validation_{metric}"] = validation_metrics[metric]

    row["cv_rmse_gap"] = row["cv_rmse_mean"] - row["cv_train_rmse_mean"]
    row["cv_rmse_gap_percent"] = (
        row["cv_rmse_gap"] / row["cv_train_rmse_mean"] * 100
        if row["cv_train_rmse_mean"]
        else float("nan")
    )
    row["holdout_rmse_gap"] = row["validation_rmse"] - row["fit_train_rmse"]
    return row


def write_report(
    results: pd.DataFrame,
    output_path: Path,
    training_rows: int,
    validation_rows: int,
) -> None:
    """Explain the measured generalization gaps and complexity comparisons."""
    stage5 = results.loc[results["configuration"] == "Stage 5 tuned"].iloc[0]
    lowest_cv = results.loc[results["cv_rmse_mean"].idxmin()]
    candidates = results.loc[
        ~results["configuration"].isin(["Stage 4 baseline", "Stage 5 tuned"])
    ].copy()
    candidates["beats_stage5_cv_and_validation"] = (
        (candidates["cv_rmse_mean"] < stage5["cv_rmse_mean"])
        & (candidates["validation_rmse"] < stage5["validation_rmse"])
    )
    candidates["narrows_cv_gap"] = candidates["cv_rmse_gap"] < stage5["cv_rmse_gap"]
    improvements = candidates.loc[
        candidates["beats_stage5_cv_and_validation"], "configuration"
    ].tolist()
    narrowed_gaps = candidates.loc[
        candidates["narrows_cv_gap"], "configuration"
    ].tolist()

    display_columns = [
        "configuration",
        "fit_train_mae",
        "fit_train_rmse",
        "fit_train_r2",
        "cv_train_mae_mean",
        "cv_train_rmse_mean",
        "cv_train_r2_mean",
        "cv_mae_mean",
        "cv_rmse_mean",
        "cv_rmse_gap_percent",
        "cv_r2_mean",
        "validation_mae",
        "validation_rmse",
        "validation_r2",
    ]
    display_table = results[display_columns].to_string(
        index=False,
        formatters={
            column: "{:,.3f}".format
            for column in display_columns
            if column != "configuration"
        },
    )

    if stage5["cv_rmse_gap"] > 0:
        overfitting_result = (
            f"Stage 5 has a clear train-to-fold-validation gap: mean fold-training "
            f"RMSE {stage5['cv_train_rmse_mean']:,.2f} versus mean held-out-fold "
            f"RMSE {stage5['cv_rmse_mean']:,.2f}, a gap of "
            f"{stage5['cv_rmse_gap']:,.2f} ({stage5['cv_rmse_gap_percent']:.1f}%)."
        )
    else:
        overfitting_result = (
            "Stage 5 does not show a positive fold-training to held-out-fold RMSE gap."
        )

    holdout_gap = stage5["validation_rmse"] - stage5["fit_train_rmse"]
    if holdout_gap > 0:
        outer_gap_note = (
            f"On the outer split, its training RMSE is {stage5['fit_train_rmse']:,.2f} "
            f"and validation RMSE is {stage5['validation_rmse']:,.2f}, a gap of "
            f"{holdout_gap:,.2f}."
        )
    else:
        outer_gap_note = (
            "The outer validation RMSE is not higher than the training RMSE."
        )

    improvement_note = (
        ", ".join(improvements)
        if improvements
        else "None of the tested complexity variants improved both mean CV RMSE "
        "and outer validation RMSE over Stage 5."
    )
    improvement_details = []
    for configuration in improvements:
        candidate = candidates.loc[
            candidates["configuration"] == configuration
        ].iloc[0]
        cv_rmse_gain = stage5["cv_rmse_mean"] - candidate["cv_rmse_mean"]
        validation_rmse_gain = (
            stage5["validation_rmse"] - candidate["validation_rmse"]
        )
        improvement_details.append(
            f"  {configuration}: CV RMSE lower by {cv_rmse_gain:,.2f}; "
            f"outer validation RMSE lower by {validation_rmse_gain:,.2f}; "
            f"CV fold RMSE standard deviation {candidate['cv_rmse_std']:,.2f}."
        )
    gap_note = (
        ", ".join(narrowed_gaps)
        if narrowed_gaps
        else "None of the tested complexity variants narrowed the CV RMSE gap."
    )

    lines = [
        "Overfitting Analysis and Model Generalization",
        "",
        f"Source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        "Only train.csv was read; Kaggle test.csv was not used.",
        "The Stage 4/5 80/20 split and random_state=42 were reused.",
        f"Rows: {training_rows} training, {validation_rows} validation.",
        "All configurations use the same shuffled five-fold KFold splits.",
        "Feature engineering, imputation, one-hot encoding, and the estimator are in one pipeline.",
        "Preprocessing is refit inside each cross-validation fold; no model is fit on all rows.",
        "Training metrics below are reported for fitted training data and fold training subsets.",
        "CV metrics are computed on the corresponding held-out folds; validation metrics use the fixed outer holdout.",
        "",
        "RMSE/MAE are errors where lower is better; R2 is better when higher.",
        "The training scores are diagnostic only; lower training error alone is not evidence of a better model.",
        "",
        display_table,
        "",
        f"Lowest mean CV RMSE: {lowest_cv['configuration']} "
        f"({lowest_cv['cv_rmse_mean']:,.2f}).",
        overfitting_result,
        outer_gap_note,
        "These gaps are signs of possible overfitting/generalization difficulty, not proof by themselves.",
        "",
        "Generalization comparison against Stage 5 tuned:",
        f"Variants with both lower CV RMSE and lower outer validation RMSE: {improvement_note}",
        *improvement_details,
        "Compare these differences with fold-to-fold variation before treating a small mean-score change as robust.",
        f"Variants that narrowed the CV RMSE train-to-fold gap: {gap_note}",
        "A configuration is not called better based only on its training score.",
        "",
        "Controlled settings tested:",
        "  Lower max_depth: 2",
        "  Higher min_samples_leaf: 4",
        "  Lower n_estimators: 200",
        "  Lower learning_rate: 0.03",
        "  Lower subsample: 0.8",
        "  Combined regularization: shallower trees, larger leaves, fewer estimators, and subsampling.",
        "",
        "No final all-data fit, model artifact, or Kaggle submission was created.",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run a controlled generalization analysis on the training data only."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    tuned_parameters = load_stage5_parameters()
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
    scenarios = create_complexity_scenarios(tuned_parameters)

    results = pd.DataFrame(
        evaluate_scenario(
            name,
            parameters,
            X_train,
            y_train,
            X_validation,
            y_validation,
            numeric_columns,
            categorical_columns,
            folds,
        )
        for name, parameters in scenarios.items()
    )
    results = results.sort_values("cv_rmse_mean").reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "generalization_comparison.csv", index=False)
    write_report(
        results,
        OUTPUT_DIR / "overfitting_analysis_report.txt",
        len(X_train),
        len(X_validation),
    )

    stage5 = results.loc[results["configuration"] == "Stage 5 tuned"].iloc[0]
    lowest_cv = results.iloc[0]
    print(f"Training rows: {len(X_train)}; validation rows: {len(X_validation)}")
    print(f"Configurations evaluated: {len(results)}")
    print(f"Lowest mean CV RMSE: {lowest_cv['configuration']}")
    print(
        "Stage 5 tuned CV train RMSE / CV RMSE / validation RMSE: "
        f"{stage5['cv_train_rmse_mean']:.2f} / "
        f"{stage5['cv_rmse_mean']:.2f} / {stage5['validation_rmse']:.2f}"
    )
    print(results.to_string(index=False))
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
