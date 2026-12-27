"""Explain one training-row prediction with the saved house-price pipeline.

Run from the project root with:
    python -m explainable_ai.prediction_explanation

The saved model and preprocessing steps are reused without fitting them again.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse

from explainable_ai.shap_analysis import (
    IDENTIFIER,
    MODEL_PATH,
    OUTPUT_DIR,
    PROJECT_ROOT,
    TARGET,
    TRAIN_PATH,
    load_saved_pipeline,
    unwrap_shap_values,
)


WATERFALL_PATH = OUTPUT_DIR / "prediction_explanation_waterfall.png"
REPORT_PATH = OUTPUT_DIR / "prediction_explanation_details.txt"
CONTRIBUTIONS_PATH = OUTPUT_DIR / "prediction_explanation_contributions.csv"
RANDOM_STATE = 42
ADDITIVITY_RTOL = 1e-6
ADDITIVITY_ATOL = 0.01
MAX_DISPLAY = 20


def ensure_outputs_are_new() -> None:
    """Stop rather than replace outputs from an earlier individual explanation."""
    existing = [
        path
        for path in (WATERFALL_PATH, REPORT_PATH, CONTRIBUTIONS_PATH)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing prediction explanation output(s): "
            + ", ".join(str(path) for path in existing)
        )


def main() -> int:
    """Explain one labeled training example and save validated outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_outputs_are_new()

    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    pipeline = load_saved_pipeline()
    training_data = pd.read_csv(TRAIN_PATH)
    if TARGET not in training_data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {TRAIN_PATH}")
    if training_data.empty:
        raise ValueError(f"Training data file contains no rows: {TRAIN_PATH}")

    # Keep the target for comparison, but exclude it and Id from model inputs.
    sample = training_data.sample(n=1, random_state=RANDOM_STATE)
    actual_price = float(sample[TARGET].iloc[0])
    sample_id = sample[IDENTIFIER].iloc[0] if IDENTIFIER in sample.columns else None
    model_input = sample.drop(columns=[TARGET, IDENTIFIER], errors="ignore")

    # Transform with the already-fitted pipeline steps; never call fit or fit_transform.
    feature_step = pipeline.named_steps["feature_engineering"]
    preprocessing_step = pipeline.named_steps["preprocessing"]
    engineered_input = feature_step.transform(model_input)
    transformed = preprocessing_step.transform(engineered_input)
    if sparse.issparse(transformed):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=float)

    feature_transformer = preprocessing_step.named_steps["preprocessor"]
    feature_names = feature_transformer.get_feature_names_out().tolist()
    if transformed.shape != (1, len(feature_names)):
        raise ValueError(
            "The transformed house features do not match the fitted feature names: "
            f"received {transformed.shape}, expected (1, {len(feature_names)})."
        )

    # Use the full pipeline for its prediction and the final fitted tree model for SHAP.
    predicted_price = float(pipeline.predict(model_input)[0])
    if not np.isfinite([actual_price, predicted_price]).all():
        raise ValueError("Actual and predicted prices must both be finite.")

    regressor = pipeline.named_steps["regressor"]
    explainer = shap.TreeExplainer(regressor, model_output="raw")
    shap_values = unwrap_shap_values(
        explainer.shap_values(transformed),
        (1, len(feature_names)),
    )
    expected_values = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    if expected_values.size != 1 or not np.isfinite(expected_values[0]):
        raise ValueError(
            "Expected one finite SHAP baseline value for this regression model."
        )

    base_value = float(expected_values[0])
    contribution_sum = float(shap_values[0].sum())
    reconstructed_price = base_value + contribution_sum
    absolute_difference = abs(reconstructed_price - predicted_price)
    additivity_passed = bool(
        np.isclose(
            reconstructed_price,
            predicted_price,
            rtol=ADDITIVITY_RTOL,
            atol=ADDITIVITY_ATOL,
        )
    )
    if not additivity_passed:
        raise ValueError(
            "SHAP additivity check failed: baseline plus feature contributions "
            f"was {reconstructed_price:.10f}, but the pipeline predicted "
            f"{predicted_price:.10f} (absolute difference "
            f"{absolute_difference:.10f})."
        )

    contribution_table = pd.DataFrame(
        {
            "feature": feature_names,
            "transformed_feature_value": transformed[0],
            "shap_contribution": shap_values[0],
            "absolute_shap_contribution": np.abs(shap_values[0]),
        }
    ).sort_values(
        "absolute_shap_contribution",
        ascending=False,
        ignore_index=True,
    )

    # The waterfall shows each feature pushing the prediction up or down from baseline.
    explanation = shap.Explanation(
        values=shap_values[0],
        base_values=base_value,
        data=transformed[0],
        feature_names=feature_names,
    )
    shap.plots.waterfall(explanation, max_display=MAX_DISPLAY, show=False)
    figure = plt.gcf()
    figure.tight_layout()
    try:
        # Exclusive file creation prevents accidental replacement of a prior plot.
        with WATERFALL_PATH.open("xb") as image_file:
            figure.savefig(image_file, format="png", dpi=160, bbox_inches="tight")
    finally:
        plt.close(figure)

    contribution_table.to_csv(CONTRIBUTIONS_PATH, index=False, mode="x")

    actual_error = predicted_price - actual_price
    percentage_error = (
        actual_error / actual_price * 100 if actual_price != 0 else float("nan")
    )
    positive_contributions = contribution_table.loc[
        contribution_table["shap_contribution"] > 0
    ].head(10)
    negative_contributions = (
        contribution_table.loc[contribution_table["shap_contribution"] < 0]
        .sort_values("shap_contribution")
        .head(10)
    )

    def contribution_lines(rows: pd.DataFrame) -> list[str]:
        if rows.empty:
            return ["  None"]
        return [
            f"  {row.feature}: {row.shap_contribution:+,.2f}"
            for row in rows.itertuples(index=False)
        ]

    id_line = (
        f"Training row Id: {sample_id}"
        if sample_id is not None
        else "Training row Id: not present in the source data"
    )
    report_lines = [
        "Individual House Prediction Explanation",
        "",
        f"Saved model: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
        f"Estimator: {type(regressor).__name__}",
        f"Training source: {TRAIN_PATH.relative_to(PROJECT_ROOT)}",
        "The model and preprocessing steps were reused without retraining or refitting.",
        "",
        "Selected training example:",
        id_line,
        f"Actual SalePrice: ${actual_price:,.2f}",
        f"Model-predicted SalePrice: ${predicted_price:,.2f}",
        f"Prediction minus actual: ${actual_error:+,.2f} ({percentage_error:+.2f}%)",
        "",
        "SHAP contribution reconciliation:",
        f"Expected model output (baseline): ${base_value:,.6f}",
        f"Sum of feature contributions: ${contribution_sum:+,.6f}",
        f"Baseline plus contributions: ${reconstructed_price:,.6f}",
        f"Pipeline prediction: ${predicted_price:,.6f}",
        f"Absolute difference: ${absolute_difference:.10f}",
        f"Numerical tolerance: rtol={ADDITIVITY_RTOL}, atol=${ADDITIVITY_ATOL:.2f}",
        f"Reconciliation passed: {additivity_passed}",
        "",
        "Largest positive contributions (push the model prediction higher):",
        *contribution_lines(positive_contributions),
        "",
        "Largest negative contributions (push the model prediction lower):",
        *contribution_lines(negative_contributions),
        "",
        "How to read the waterfall:",
        "Start at the baseline prediction, then follow each feature's contribution. "
        "Positive contributions move the prediction higher; negative contributions "
        "move it lower. The displayed 'other features' group combines smaller "
        "contributions when more than 20 features are present.",
        "The actual SalePrice is the recorded value for this home; the SHAP sum "
        "reconciles to the model prediction, not to the actual value.",
        "SHAP describes how this fitted model produced its prediction; it does not "
        "show that a feature caused the real-world sale price.",
        "",
        f"Waterfall plot: {WATERFALL_PATH.name}",
        f"Full feature contribution table: {CONTRIBUTIONS_PATH.name}",
    ]
    with REPORT_PATH.open("x", encoding="utf-8", newline="") as report_file:
        report_file.write("\n".join(report_lines) + "\n")

    print(f"Training Id: {sample_id}")
    print(f"Actual SalePrice: ${actual_price:,.2f}")
    print(f"Predicted SalePrice: ${predicted_price:,.2f}")
    print(
        f"SHAP additivity check passed (absolute difference "
        f"${absolute_difference:.10f})."
    )
    print(f"Explanation outputs saved to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
