"""Build a SHAP explanation for one prediction made by the saved pipeline."""

from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from threading import Lock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.pipeline import Pipeline

from explainable_ai.shap_analysis import unwrap_shap_values


ADDITIVITY_RTOL = 1e-6
ADDITIVITY_ATOL = 0.01
MAX_DISPLAY = 20
CONTRIBUTION_COUNT = 5
_PLOT_LOCK = Lock()


class ShapExplanationError(RuntimeError):
    """A safe, user-facing explanation failure after a prediction is available."""


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    value: float


@dataclass(frozen=True)
class PredictionExplanation:
    top_features: tuple[FeatureContribution, ...]
    positive_features: tuple[FeatureContribution, ...]
    negative_features: tuple[FeatureContribution, ...]
    waterfall_image: str


def create_prediction_explanation(
    pipeline: Pipeline,
    raw_features: pd.DataFrame,
    prediction: float,
) -> PredictionExplanation:
    """Explain the exact prediction without fitting any part of the pipeline."""
    try:
        import shap
        from shap.utils._exceptions import ExplainerError
    except (
        AttributeError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise ShapExplanationError(
            "SHAP is unavailable in the application environment."
        ) from error

    try:
        if len(raw_features) != 1:
            raise ValueError("A single submitted house is required for SHAP.")

        feature_step = pipeline.named_steps["feature_engineering"]
        preprocessing_step = pipeline.named_steps["preprocessing"]
        engineered_features = feature_step.transform(raw_features)
        transformed = preprocessing_step.transform(engineered_features)
        if sparse.issparse(transformed):
            transformed = transformed.toarray()
        transformed = np.asarray(transformed, dtype=float)

        feature_transformer = preprocessing_step.named_steps["preprocessor"]
        feature_names = feature_transformer.get_feature_names_out().tolist()
        if transformed.shape != (1, len(feature_names)):
            raise ValueError(
                "The transformed house features do not match the fitted "
                "preprocessor's feature names."
            )

        explainer = shap.TreeExplainer(
            pipeline.named_steps["regressor"],
            model_output="raw",
        )
        shap_values = unwrap_shap_values(
            explainer.shap_values(transformed),
            (1, len(feature_names)),
        )
        expected_values = np.asarray(
            explainer.expected_value, dtype=float
        ).reshape(-1)
        if expected_values.size != 1 or not np.isfinite(expected_values[0]):
            raise ValueError(
                "The SHAP explainer did not return one finite baseline value."
            )

        base_value = float(expected_values[0])
        explained_prediction = base_value + float(shap_values[0].sum())
        if not np.isclose(
            explained_prediction,
            prediction,
            rtol=ADDITIVITY_RTOL,
            atol=ADDITIVITY_ATOL,
        ):
            raise ValueError(
                "SHAP contributions do not reconcile with the displayed prediction."
            )

        values = shap_values[0]
        top_indices = np.argsort(np.abs(values))[::-1][:CONTRIBUTION_COUNT]
        positive_indices = np.argsort(values)[::-1]
        positive_indices = [
            index for index in positive_indices if values[index] > 0
        ][:CONTRIBUTION_COUNT]
        negative_indices = np.argsort(values)
        negative_indices = [
            index for index in negative_indices if values[index] < 0
        ][:CONTRIBUTION_COUNT]

        def contributions(indices: list[int] | np.ndarray) -> tuple[FeatureContribution, ...]:
            return tuple(
                FeatureContribution(
                    feature=str(feature_names[index]),
                    value=float(values[index]),
                )
                for index in indices
            )

        waterfall = shap.Explanation(
            values=values,
            base_values=base_value,
            data=transformed[0],
            feature_names=feature_names,
        )
        with _PLOT_LOCK:
            shap.plots.waterfall(waterfall, max_display=MAX_DISPLAY, show=False)
            figure = plt.gcf()
            figure.tight_layout()
            try:
                image_buffer = BytesIO()
                figure.savefig(
                    image_buffer,
                    format="png",
                    dpi=140,
                    bbox_inches="tight",
                )
                waterfall_image = b64encode(image_buffer.getvalue()).decode("ascii")
            finally:
                plt.close(figure)

        return PredictionExplanation(
            top_features=contributions(top_indices),
            positive_features=contributions(positive_indices),
            negative_features=contributions(negative_indices),
            waterfall_image=waterfall_image,
        )
    except (
        AttributeError,
        ExplainerError,
        ImportError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        raise ShapExplanationError(
            f"SHAP could not explain this prediction: {type(error).__name__}: {error}"
        ) from error
