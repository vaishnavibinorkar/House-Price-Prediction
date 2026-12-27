"""Explain the saved house-price pipeline with SHAP, when available.

Run from the project root with:
    python -m explainable_ai.shap_analysis

This script does not retrain the model and reads only data/train.csv.
"""

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pickle
from scipy import sparse
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "advanced_ml" / "house_price_model_advanced.pkl"
TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
REPORT_PATH = OUTPUT_DIR / "shap_analysis_report.txt"
SUMMARY_PLOT_PATH = OUTPUT_DIR / "shap_summary.png"
IMPORTANCE_PLOT_PATH = OUTPUT_DIR / "shap_feature_importance.png"
IMPORTANCE_CSV_PATH = OUTPUT_DIR / "shap_feature_importance.csv"
SAMPLE_SIZE = 300
RANDOM_STATE = 42
TARGET = "SalePrice"
IDENTIFIER = "Id"


def load_saved_pipeline() -> Pipeline:
    """Load and verify the existing serialized model pipeline."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Saved final pipeline was not found: {MODEL_PATH}")

    with MODEL_PATH.open("rb") as model_file:
        pipeline = pickle.load(model_file)

    if not isinstance(pipeline, Pipeline):
        raise TypeError(
            f"Expected a scikit-learn Pipeline, found {type(pipeline).__name__}."
        )
    required_steps = {"feature_engineering", "preprocessing", "regressor"}
    if set(pipeline.named_steps) != required_steps:
        raise ValueError(
            "The saved pipeline does not have the expected feature, preprocessing, "
            "and regressor steps."
        )
    if not isinstance(
        pipeline.named_steps["regressor"], GradientBoostingRegressor
    ):
        raise TypeError(
            "The saved pipeline estimator is not a GradientBoostingRegressor."
        )
    return pipeline


def ensure_outputs_are_new() -> None:
    """Avoid overwriting reports or plots from an earlier analysis."""
    existing = [
        path
        for path in (
            REPORT_PATH,
            SUMMARY_PLOT_PATH,
            IMPORTANCE_PLOT_PATH,
            IMPORTANCE_CSV_PATH,
        )
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing SHAP output(s): "
            + ", ".join(str(path) for path in existing)
        )


def write_report(lines: list[str]) -> None:
    """Create the analysis report without replacing an existing file."""
    with REPORT_PATH.open("x", encoding="utf-8", newline="") as report_file:
        report_file.write("\n".join(lines) + "\n")


def shap_version() -> str:
    """Return the installed SHAP distribution version."""
    try:
        return version("shap")
    except PackageNotFoundError:
        return "version metadata unavailable"


def get_training_sample(
    pipeline: Pipeline,
) -> tuple[np.ndarray, list[str], int]:
    """Transform a deterministic training-only sample with the saved pipeline."""
    if not TRAIN_PATH.is_file():
        raise FileNotFoundError(f"Training data file was not found: {TRAIN_PATH}")

    training_data = pd.read_csv(TRAIN_PATH)
    if TARGET not in training_data.columns:
        raise ValueError(f"Expected target column {TARGET!r} in {TRAIN_PATH}")

    features = training_data.drop(columns=[TARGET, IDENTIFIER], errors="ignore")
    sample = features.sample(
        n=min(SAMPLE_SIZE, len(features)),
        random_state=RANDOM_STATE,
    )

    # Reuse the fitted feature and preprocessing steps; do not fit them again.
    engineered = pipeline.named_steps["feature_engineering"].transform(sample)
    transformed = pipeline.named_steps["preprocessing"].transform(engineered)
    if sparse.issparse(transformed):
        transformed = transformed.toarray()

    transformer = pipeline.named_steps["preprocessing"].named_steps["preprocessor"]
    feature_names = transformer.get_feature_names_out().tolist()
    if transformed.shape != (len(sample), len(feature_names)):
        raise ValueError(
            "The transformed training sample shape does not match the fitted "
            "preprocessor's feature names."
        )
    return np.asarray(transformed), feature_names, len(sample)


def unwrap_shap_values(shap_values: object, expected_shape: tuple[int, int]) -> np.ndarray:
    """Normalize supported SHAP regression outputs into a 2D array."""
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise ValueError(
                "Expected one SHAP output for regression, but received multiple outputs."
            )
        shap_values = shap_values[0]
    elif hasattr(shap_values, "values"):
        shap_values = shap_values.values

    values = np.asarray(shap_values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    if values.shape != expected_shape:
        raise ValueError(
            f"SHAP returned shape {values.shape}; expected {expected_shape}."
        )
    if not np.isfinite(values).all():
        raise ValueError("SHAP returned non-finite feature contributions.")
    return values


def main() -> int:
    """Create SHAP plots, or report clearly when SHAP is unavailable."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_outputs_are_new()
    pipeline = load_saved_pipeline()
    regressor_name = type(pipeline.named_steps["regressor"]).__name__

    if find_spec("shap") is None:
        write_report(
            [
                "SHAP Analysis Status: Not Run",
                "",
                f"Saved pipeline: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
                f"Estimator: {regressor_name}",
                "SHAP is not installed in the selected Python environment.",
                "No training or test data was used for SHAP computation.",
                "No SHAP plots or feature-importance CSV were generated.",
                "No packages were installed automatically.",
                "To generate plots, install SHAP manually in this environment and rerun this script.",
            ]
        )
        print(
            "ERROR: SHAP is not installed. No plots were generated; "
            f"status report saved to {REPORT_PATH}"
        )
        return 2

    try:
        import shap
    except ImportError as error:
        write_report(
            [
                "SHAP Analysis Status: Import Failed",
                "",
                f"Saved pipeline: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
                f"Estimator: {regressor_name}",
                f"SHAP import failed: {type(error).__name__}: {error}",
                "No packages were installed automatically.",
            ]
        )
        raise RuntimeError(
            "SHAP is present but could not be imported; see the SHAP analysis report."
        ) from error

    try:
        transformed, feature_names, sample_rows = get_training_sample(pipeline)
        explainer = shap.TreeExplainer(pipeline.named_steps["regressor"])
        shap_values = unwrap_shap_values(
            explainer.shap_values(transformed),
            (sample_rows, len(feature_names)),
        )

        shap.summary_plot(
            shap_values,
            transformed,
            feature_names=feature_names,
            max_display=20,
            show=False,
        )
        summary_figure = plt.gcf()
        summary_figure.tight_layout()
        summary_figure.savefig(SUMMARY_PLOT_PATH, dpi=160, bbox_inches="tight")
        plt.close(summary_figure)

        shap.summary_plot(
            shap_values,
            transformed,
            feature_names=feature_names,
            plot_type="bar",
            max_display=20,
            show=False,
        )
        importance_figure = plt.gcf()
        importance_figure.tight_layout()
        importance_figure.savefig(
            IMPORTANCE_PLOT_PATH,
            dpi=160,
            bbox_inches="tight",
        )
        plt.close(importance_figure)

        importance = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
            }
        ).sort_values("mean_absolute_shap", ascending=False, ignore_index=True)
        importance.to_csv(IMPORTANCE_CSV_PATH, index=False, mode="x")
    except (AttributeError, ImportError, TypeError, ValueError, RuntimeError) as error:
        write_report(
            [
                "SHAP Analysis Status: Compatibility Error",
                "",
                f"Saved pipeline: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
                f"Estimator: {regressor_name}",
                f"Error: {type(error).__name__}: {error}",
                "The installed SHAP API or model interface was incompatible with this analysis.",
                "No packages were installed automatically.",
            ]
        )
        raise RuntimeError(
            "SHAP could not explain this saved pipeline; see the SHAP analysis report."
        ) from error

    try:
        installed_shap_version = shap_version()
        write_report(
            [
                "SHAP Analysis Status: Complete",
                "",
                f"Saved pipeline: {MODEL_PATH.relative_to(PROJECT_ROOT)}",
                f"Estimator: {regressor_name}",
                f"SHAP version: {installed_shap_version}",
                f"Training rows explained: {sample_rows} (sampled from train.csv only)",
                f"Transformed feature count: {len(feature_names)}",
                "The saved feature-engineering and preprocessing stages were reused without refitting.",
                "TreeExplainer calculated contributions for the fitted GradientBoostingRegressor.",
                "Categorical inputs are represented as one-hot encoded features in the plots and CSV.",
                "The summary plot shows contribution direction and spread; the bar plot ranks mean absolute SHAP values.",
                "SHAP values describe model contribution, not causation.",
                "",
                f"Summary plot: {SUMMARY_PLOT_PATH.name}",
                f"Feature-importance plot: {IMPORTANCE_PLOT_PATH.name}",
                f"Feature-importance table: {IMPORTANCE_CSV_PATH.name}",
            ]
        )
    except (OSError, FileExistsError) as error:
        raise RuntimeError(f"Could not save the SHAP report: {error}") from error

    print(f"SHAP analysis completed using {sample_rows} training rows.")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
