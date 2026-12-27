from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import os

import numpy as np
import pandas as pd
from flask import Flask, abort, flash, redirect, render_template, request, url_for
from flask_wtf.csrf import CSRFProtect
from werkzeug.datastructures import MultiDict

from explainable_ai.shap_analysis import (
    IDENTIFIER,
    TARGET,
    TRAIN_PATH,
    load_saved_pipeline,
)
from history_store import (
    DATABASE_PATH,
    HistoryStorageError,
    delete_history_record,
    get_history_record,
    list_history_records,
    save_comparison_prediction,
    save_single_prediction,
)
from explainable_ai.web_explanations import (
    PredictionExplanation,
    ShapExplanationError,
    create_prediction_explanation,
)


app = Flask(__name__)
secret_key = os.environ.get("FLASK_SECRET_KEY")
if not secret_key:
    raise RuntimeError(
        "Set the FLASK_SECRET_KEY environment variable before starting the app."
    )
app.config["SECRET_KEY"] = secret_key
app.config["HISTORY_DATABASE_PATH"] = DATABASE_PATH
CSRFProtect(app)


@dataclass(frozen=True)
class NumericField:
    feature: str
    label: str
    minimum: int
    maximum: int


@dataclass(frozen=True)
class HousePrediction:
    price: float
    explanation: PredictionExplanation | None
    explanation_error: str | None


NUMERIC_INPUTS = {
    "quality": NumericField("OverallQual", "House Quality", 1, 10),
    "area": NumericField("GrLivArea", "Living Area", 334, 5642),
    "garage": NumericField("GarageCars", "Garage Capacity", 0, 4),
    "OverallCond": NumericField("OverallCond", "Overall Condition", 1, 9),
    "YearBuilt": NumericField("YearBuilt", "Year Built", 1872, 2010),
    "YearRemodAdd": NumericField("YearRemodAdd", "Year Remodeled", 1950, 2010),
    "YrSold": NumericField("YrSold", "Year Sold", 2006, 2010),
    "LotArea": NumericField("LotArea", "Lot Area", 1300, 215245),
    "TotalBsmtSF": NumericField("TotalBsmtSF", "Basement Area", 0, 6110),
    "BsmtFullBath": NumericField("BsmtFullBath", "Basement Full Bathrooms", 0, 3),
    "BsmtHalfBath": NumericField("BsmtHalfBath", "Basement Half Bathrooms", 0, 2),
    "FullBath": NumericField("FullBath", "Full Bathrooms Above Ground", 0, 3),
    "HalfBath": NumericField("HalfBath", "Half Bathrooms Above Ground", 0, 2),
    "Fireplaces": NumericField("Fireplaces", "Fireplaces", 0, 3),
    "1stFlrSF": NumericField("1stFlrSF", "First-Floor Area", 334, 4692),
    "BedroomAbvGr": NumericField("BedroomAbvGr", "Bedrooms Above Ground", 0, 8),
}
CATEGORICAL_INPUTS = ("KitchenQual", "Neighborhood")
FEATURE_LABELS = {
    "TotalSF": "Total House Area",
    "HouseAge": "House Age",
    "TotalBathrooms": "Total Bathrooms",
    "TotalPorchSF": "Total Porch Area",
    "OverallQual": "House Quality",
    "GrLivArea": "Above-Ground Living Area",
    "GarageCars": "Garage Capacity",
    "YearRemodAdd": "Year Remodeled",
    "YearBuilt": "Year Built",
    "OverallCond": "Overall Condition",
    "LotArea": "Lot Area",
    "TotalBsmtSF": "Basement Area",
    "BsmtFullBath": "Basement Full Bathrooms",
    "BsmtHalfBath": "Basement Half Bathrooms",
    "FullBath": "Above-Ground Full Bathrooms",
    "HalfBath": "Above-Ground Half Bathrooms",
    "Fireplaces": "Fireplaces",
    "1stFlrSF": "First-Floor Area",
    "2ndFlrSF": "Second-Floor Area",
    "BedroomAbvGr": "Bedrooms Above Ground",
    "KitchenQual": "Kitchen Quality",
    "Neighborhood": "Neighborhood",
    "GarageFinish": "Garage Finish",
    "BsmtQual": "Basement Quality",
}

# The app predicts with the same saved final pipeline that the SHAP helper explains.
model = load_saved_pipeline()
training_data = pd.read_csv(TRAIN_PATH)
X_reference = training_data.drop(columns=[TARGET, IDENTIFIER], errors="ignore")

# Unspecified features keep a typical training value; submitted fields override these.
reference = {}
for column in X_reference.columns:
    if pd.api.types.is_numeric_dtype(X_reference[column]):
        reference[column] = X_reference[column].median()
    else:
        modes = X_reference[column].mode(dropna=True)
        reference[column] = modes.iloc[0] if not modes.empty else np.nan


def feature_display_name(feature_name: str) -> str:
    """Replace pipeline feature prefixes with readable labels for the dashboard."""
    group, separator, name = feature_name.partition("__")
    if not separator:
        name = feature_name

    category = None
    if group == "categorical" and separator:
        column, category_separator, category_value = name.rpartition("_")
        if category_separator:
            name = column
            category = category_value

    label = FEATURE_LABELS.get(name, name.replace("_", " "))
    return f"{label}: {category}" if category is not None else label


# Dropdown options come directly from observed, non-missing training values.
CATEGORICAL_OPTIONS = {
    column: tuple(sorted(training_data[column].dropna().unique().tolist()))
    for column in CATEGORICAL_INPUTS
}


def render_input_form(
    form_values=None,
    field_errors=None,
    error_summary=None,
    status_code=200,
):
    """Render the form with training-derived choices and any validation feedback."""
    return (
        render_template(
            "index.html",
            dropdown_options=CATEGORICAL_OPTIONS,
            form_values=form_values or {},
            field_errors=field_errors or {},
            error_summary=error_summary,
        ),
        status_code,
    )


def validate_submission(form_data: MultiDict | None = None):
    """Validate required numeric and categorical form values on the server."""
    if form_data is None:
        form_data = request.form

    numeric_values = {}
    categorical_values = {}
    field_errors = {}
    form_values = form_data.to_dict(flat=True)

    for input_name, specification in NUMERIC_INPUTS.items():
        submitted_values = form_data.getlist(input_name)
        if len(submitted_values) != 1 or not submitted_values[0].strip():
            field_errors[input_name] = "This field is required."
            continue

        try:
            decimal_value = Decimal(submitted_values[0].strip())
        except InvalidOperation:
            field_errors[input_name] = "Enter a whole number."
            continue

        if (
            not decimal_value.is_finite()
            or decimal_value != decimal_value.to_integral_value()
        ):
            field_errors[input_name] = "Enter a whole number."
            continue

        if not specification.minimum <= decimal_value <= specification.maximum:
            field_errors[input_name] = (
                f"Enter a value from {specification.minimum:,} "
                f"to {specification.maximum:,}."
            )
            continue
        numeric_values[input_name] = int(decimal_value)

    for feature in CATEGORICAL_INPUTS:
        submitted_values = form_data.getlist(feature)
        if len(submitted_values) != 1 or not submitted_values[0].strip():
            field_errors[feature] = "Choose a value."
            continue

        value = submitted_values[0].strip()
        if value not in CATEGORICAL_OPTIONS[feature]:
            field_errors[feature] = "Choose one of the listed training-data values."
            continue
        categorical_values[feature] = value

    year_fields = ("YearBuilt", "YearRemodAdd", "YrSold")
    if all(field in numeric_values for field in year_fields):
        year_built = numeric_values["YearBuilt"]
        year_remodeled = numeric_values["YearRemodAdd"]
        year_sold = numeric_values["YrSold"]

        if year_built > year_sold:
            field_errors["YearBuilt"] = "The house cannot be built after it was sold."
            field_errors["YrSold"] = "The sale year must be the year built or later."
        if year_remodeled < year_built:
            field_errors["YearRemodAdd"] = (
                "The remodel year must be the year built or later."
            )
        if year_remodeled > year_sold:
            field_errors["YearRemodAdd"] = (
                "The remodel year cannot be after the sale year."
            )
            field_errors["YrSold"] = (
                "The sale year must be the remodel year or later."
            )

    area_fields = ("area", "1stFlrSF")
    if all(field in numeric_values for field in area_fields):
        if numeric_values["1stFlrSF"] > numeric_values["area"]:
            field_errors["1stFlrSF"] = (
                "First-floor area cannot exceed total above-ground living area."
            )

    basement_fields = ("TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath")
    if (
        all(field in numeric_values for field in basement_fields)
        and numeric_values["TotalBsmtSF"] == 0
    ):
        for field in ("BsmtFullBath", "BsmtHalfBath"):
            if numeric_values[field] > 0:
                field_errors[field] = (
                    "Basement bathrooms must be 0 when basement area is 0."
                )

    if field_errors:
        return None, None, field_errors, form_values
    return numeric_values, categorical_values, field_errors, form_values


def extract_prefixed_form(form_data: MultiDict, prefix: str) -> MultiDict:
    """Isolate one house's prefixed fields for the shared validator."""
    return MultiDict(
        (key[len(prefix):], value)
        for key, value in form_data.items(multi=True)
        if key.startswith(prefix)
    )


def build_house_features(
    numeric_values: dict[str, int],
    categorical_values: dict[str, str],
) -> pd.DataFrame:
    """Build one raw model row using shared training defaults and submitted inputs."""
    house_features = pd.DataFrame([reference]).copy()
    for input_name, specification in NUMERIC_INPUTS.items():
        house_features.at[0, specification.feature] = numeric_values[input_name]
    for feature, value in categorical_values.items():
        house_features.at[0, feature] = value
    return house_features


def predict_house(
    numeric_values: dict[str, int],
    categorical_values: dict[str, str],
    house_label: str,
) -> HousePrediction:
    """Predict and explain one validated house with the saved pipeline."""
    house_features = build_house_features(numeric_values, categorical_values)
    predicted_price = float(model.predict(house_features)[0])
    explanation = None
    explanation_error = None
    try:
        explanation = create_prediction_explanation(
            model,
            house_features,
            predicted_price,
        )
    except ShapExplanationError:
        app.logger.exception("SHAP explanation generation failed for %s.", house_label)
        explanation_error = (
            f"The {house_label} prediction succeeded, but its SHAP explanation "
            "is temporarily unavailable."
        )

    return HousePrediction(
        price=predicted_price,
        explanation=explanation,
        explanation_error=explanation_error,
    )


def build_input_summary(
    numeric_values: dict[str, int],
    categorical_values: dict[str, str],
) -> list[dict[str, object]]:
    """Format the 18 submitted values for a single-house summary."""
    summary = [
        {
            "label": specification.label,
            "raw_value": numeric_values[input_name],
            "display_value": (
                str(numeric_values[input_name])
                if specification.feature in {"YearBuilt", "YearRemodAdd", "YrSold"}
                else f"{numeric_values[input_name]:,}"
            ),
        }
        for input_name, specification in NUMERIC_INPUTS.items()
    ]
    summary.extend(
        (
            {
                "label": "Kitchen Quality",
                "raw_value": categorical_values["KitchenQual"],
                "display_value": categorical_values["KitchenQual"],
            },
            {
                "label": "Neighborhood",
                "raw_value": categorical_values["Neighborhood"],
                "display_value": categorical_values["Neighborhood"],
            },
        )
    )
    return summary


def submitted_input_values(form_values: dict[str, str]) -> dict[str, str]:
    """Keep only the exact 18 validated values submitted for a house."""
    input_names = (*NUMERIC_INPUTS, *CATEGORICAL_INPUTS)
    return {input_name: form_values[input_name] for input_name in input_names}


def build_history_input_summary(
    submitted_inputs: dict[str, str],
) -> list[dict[str, str]]:
    """Format persisted form values without rebuilding or predicting a model row."""
    summary = []
    for input_name, specification in NUMERIC_INPUTS.items():
        value = submitted_inputs[input_name]
        display_value = (
            value
            if specification.feature in {"YearBuilt", "YearRemodAdd", "YrSold"}
            else f"{int(value):,}"
        )
        summary.append(
            {
                "label": specification.label,
                "display_value": display_value,
            }
        )
    summary.extend(
        (
            {
                "label": "Kitchen Quality",
                "display_value": submitted_inputs["KitchenQual"],
            },
            {
                "label": "Neighborhood",
                "display_value": submitted_inputs["Neighborhood"],
            },
        )
    )
    return summary


def display_utc_timestamp(timestamp_utc: str) -> str:
    """Format an ISO UTC timestamp with an explicit UTC label."""
    timestamp = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
    return timestamp.strftime("%Y-%m-%d %H:%M:%S UTC")


def build_shap_context(
    explanation: PredictionExplanation | None,
) -> dict[str, list[dict[str, object]]]:
    """Prepare readable SHAP contributors and chart bars for a result template."""
    top_features = []
    positive_features = []
    negative_features = []
    chart_features = []
    if explanation is None:
        return {
            "top_features": top_features,
            "positive_features": positive_features,
            "negative_features": negative_features,
            "chart_features": chart_features,
        }

    top_features = [
        {"feature": feature_display_name(item.feature), "value": item.value}
        for item in explanation.top_features
    ]
    positive_features = [
        {"feature": feature_display_name(item.feature), "value": item.value}
        for item in explanation.positive_features
    ]
    negative_features = [
        {"feature": feature_display_name(item.feature), "value": item.value}
        for item in explanation.negative_features
    ]
    directional_contributions = sorted(
        (*explanation.positive_features, *explanation.negative_features),
        key=lambda item: abs(item.value),
        reverse=True,
    )
    max_contribution = max(
        (abs(item.value) for item in directional_contributions),
        default=0.0,
    )
    for item in directional_contributions:
        bar_width = (
            round(abs(item.value) / max_contribution * 48, 1)
            if max_contribution > 0
            else 0
        )
        chart_features.append(
            {
                "feature": feature_display_name(item.feature),
                "value": item.value,
                "bar_width": bar_width,
                "bar_left": round(50 - bar_width, 1),
            }
        )

    return {
        "top_features": top_features,
        "positive_features": positive_features,
        "negative_features": negative_features,
        "chart_features": chart_features,
    }


def render_comparison_form(
    form_values_a=None,
    form_values_b=None,
    field_errors_a=None,
    field_errors_b=None,
    error_summary=None,
    status_code=200,
):
    """Render both comparison forms and their independent validation feedback."""
    return (
        render_template(
            "compare.html",
            dropdown_options=CATEGORICAL_OPTIONS,
            numeric_inputs=NUMERIC_INPUTS,
            categorical_inputs=CATEGORICAL_INPUTS,
            form_values_a=form_values_a or {},
            form_values_b=form_values_b or {},
            field_errors_a=field_errors_a or {},
            field_errors_b=field_errors_b or {},
            error_summary=error_summary,
        ),
        status_code,
    )


@app.route("/")
def home():
    return render_input_form()


@app.route("/predict", methods=["POST"])
def predict():
    numeric_values, categorical_values, field_errors, form_values = (
        validate_submission()
    )
    if field_errors:
        return render_input_form(
            form_values,
            field_errors,
            "Please correct the highlighted fields before predicting.",
            status_code=400,
        )

    house = predict_house(numeric_values, categorical_values, "house")
    history_warning = None
    try:
        save_single_prediction(
            house.price,
            submitted_input_values(form_values),
            database_path=app.config["HISTORY_DATABASE_PATH"],
        )
    except HistoryStorageError:
        app.logger.exception("Could not save the successful single prediction.")
        history_warning = (
            "Your prediction was generated, but it could not be saved to history."
        )

    return render_template(
        "result.html",
        price=house.price,
        history_warning=history_warning,
        explanation=house.explanation,
        explanation_error=house.explanation_error,
        input_summary=build_input_summary(numeric_values, categorical_values),
        **build_shap_context(house.explanation),
    )


@app.route("/compare", methods=["GET", "POST"])
def compare():
    if request.method == "GET":
        return render_comparison_form()

    form_a = extract_prefixed_form(request.form, "a_")
    form_b = extract_prefixed_form(request.form, "b_")
    numeric_a, categorical_a, errors_a, values_a = validate_submission(form_a)
    numeric_b, categorical_b, errors_b, values_b = validate_submission(form_b)

    if errors_a or errors_b:
        return render_comparison_form(
            values_a,
            values_b,
            errors_a,
            errors_b,
            "Please correct the highlighted fields for both houses before comparing.",
            status_code=400,
        )

    house_a = predict_house(numeric_a, categorical_a, "House A")
    house_b = predict_house(numeric_b, categorical_b, "House B")
    history_warning = None
    try:
        save_comparison_prediction(
            house_a.price,
            submitted_input_values(values_a),
            house_b.price,
            submitted_input_values(values_b),
            database_path=app.config["HISTORY_DATABASE_PATH"],
        )
    except HistoryStorageError:
        app.logger.exception("Could not save the successful house comparison.")
        history_warning = (
            "Both predictions were generated, but the comparison could not be saved "
            "to history."
        )

    displayed_price_a = Decimal(str(house_a.price)).quantize(Decimal("0.01"))
    displayed_price_b = Decimal(str(house_b.price)).quantize(Decimal("0.01"))
    price_difference = displayed_price_b - displayed_price_a
    if price_difference > 0:
        higher_message = "House B has the higher estimate."
    elif price_difference < 0:
        higher_message = "House A has the higher estimate."
    else:
        higher_message = "Both houses have the same estimate."

    max_price = max(house_a.price, house_b.price, 0.0)
    price_chart = [
        {
            "label": "House A",
            "price": house_a.price,
            "width": (
                round(max(house_a.price, 0.0) / max_price * 100, 1)
                if max_price > 0
                else 0
            ),
        },
        {
            "label": "House B",
            "price": house_b.price,
            "width": (
                round(max(house_b.price, 0.0) / max_price * 100, 1)
                if max_price > 0
                else 0
            ),
        },
    ]
    input_summary_a = build_input_summary(numeric_a, categorical_a)
    input_summary_b = build_input_summary(numeric_b, categorical_b)
    input_comparison = [
        {
            "label": item_a["label"],
            "value_a": item_a["display_value"],
            "value_b": item_b["display_value"],
            "different": item_a["raw_value"] != item_b["raw_value"],
        }
        for item_a, item_b in zip(input_summary_a, input_summary_b, strict=True)
    ]

    return render_template(
        "comparison_result.html",
        house_a=house_a,
        house_b=house_b,
        history_warning=history_warning,
        price_difference=price_difference,
        higher_message=higher_message,
        price_chart=price_chart,
        input_comparison=input_comparison,
        shap_a=build_shap_context(house_a.explanation),
        shap_b=build_shap_context(house_b.explanation),
    )


@app.route("/history")
def prediction_history():
    try:
        records = list_history_records(
            database_path=app.config["HISTORY_DATABASE_PATH"]
        )
    except HistoryStorageError:
        app.logger.exception("Could not load prediction history.")
        return (
            render_template(
                "history.html",
                records=[],
                history_error=(
                    "Prediction history is temporarily unavailable. "
                    "Your predictions can still be generated."
                ),
            ),
            503,
        )

    for record in records:
        record["timestamp_display"] = display_utc_timestamp(
            record["timestamp_utc"]
        )
    return render_template(
        "history.html",
        records=records,
        history_error=None,
    )


@app.route("/history/<int:record_id>")
def prediction_history_detail(record_id: int):
    try:
        record = get_history_record(
            record_id,
            database_path=app.config["HISTORY_DATABASE_PATH"],
        )
    except HistoryStorageError:
        app.logger.exception("Could not load prediction history record %s.", record_id)
        return (
            render_template(
                "history_detail.html",
                record=None,
                history_error=(
                    "This prediction history record is temporarily unavailable."
                ),
            ),
            503,
        )
    if record is None:
        abort(404)

    record["timestamp_display"] = display_utc_timestamp(record["timestamp_utc"])
    for house in record["houses"]:
        house["input_summary"] = build_history_input_summary(
            house["submitted_inputs"]
        )
    return render_template(
        "history_detail.html",
        record=record,
        history_error=None,
    )


@app.route("/history/<int:record_id>/delete", methods=["POST"])
def delete_prediction_history(record_id: int):
    try:
        deleted = delete_history_record(
            record_id,
            database_path=app.config["HISTORY_DATABASE_PATH"],
        )
    except HistoryStorageError:
        app.logger.exception("Could not delete prediction history record %s.", record_id)
        flash(
            "The history record could not be deleted. Please try again later.",
            "error",
        )
        return redirect(url_for("prediction_history_detail", record_id=record_id))
    if not deleted:
        abort(404)

    flash("Prediction history record deleted.", "success")
    return redirect(url_for("prediction_history"))


if __name__ == "__main__":
    app.run(debug=True)
