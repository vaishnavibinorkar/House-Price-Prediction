import re
import os
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FLASK_SECRET_KEY", "test-only-secret-key")

import appp
from explainable_ai.web_explanations import (
    FeatureContribution,
    PredictionExplanation,
    ShapExplanationError,
)


HOUSE_A = {
    "quality": "7",
    "area": "2000",
    "garage": "2",
    "OverallCond": "5",
    "YearBuilt": "2000",
    "YearRemodAdd": "2005",
    "YrSold": "2008",
    "LotArea": "10000",
    "TotalBsmtSF": "1000",
    "BsmtFullBath": "1",
    "BsmtHalfBath": "0",
    "FullBath": "2",
    "HalfBath": "0",
    "Fireplaces": "1",
    "1stFlrSF": "1200",
    "BedroomAbvGr": "3",
    "KitchenQual": "Gd",
    "Neighborhood": "CollgCr",
}

HOUSE_B = {
    "quality": "5",
    "area": "1500",
    "garage": "1",
    "OverallCond": "6",
    "YearBuilt": "1990",
    "YearRemodAdd": "2000",
    "YrSold": "2008",
    "LotArea": "8000",
    "TotalBsmtSF": "600",
    "BsmtFullBath": "0",
    "BsmtHalfBath": "0",
    "FullBath": "1",
    "HalfBath": "1",
    "Fireplaces": "0",
    "1stFlrSF": "900",
    "BedroomAbvGr": "3",
    "KitchenQual": "TA",
    "Neighborhood": "OldTown",
}


def comparison_form_data(house_a=None, house_b=None):
    """Create the prefixed form field names used by the comparison page."""
    house_a = HOUSE_A if house_a is None else house_a
    house_b = HOUSE_B if house_b is None else house_b
    return {
        **{f"a_{name}": value for name, value in house_a.items()},
        **{f"b_{name}": value for name, value in house_b.items()},
    }


def parse_price(page, element_id):
    match = re.search(
        rf'<h2 id="{element_id}">\s*[^0-9]*([\d,]+\.\d{{2}})\s*</h2>',
        page,
    )
    if match is None:
        raise AssertionError(f"Could not find rendered price element {element_id!r}.")
    return float(match.group(1).replace(",", ""))


class HouseComparisonTests(unittest.TestCase):
    def setUp(self):
        appp.app.config["TESTING"] = True
        appp.app.config["WTF_CSRF_ENABLED"] = False
        self.temporary_directory = tempfile.TemporaryDirectory()
        appp.app.config["HISTORY_DATABASE_PATH"] = (
            Path(self.temporary_directory.name) / "history.sqlite"
        )
        self.addCleanup(self.temporary_directory.cleanup)
        self.client = appp.app.test_client()
        self.explanation_calls = []
        self.explanation_patcher = patch(
            "appp.create_prediction_explanation",
            side_effect=self.make_explanation,
        )
        self.explanation_patcher.start()
        self.addCleanup(self.explanation_patcher.stop)

    def make_explanation(self, pipeline, raw_features, prediction):
        self.assertIs(pipeline, appp.model)
        self.explanation_calls.append((raw_features.copy(), prediction))
        quality = float(raw_features.iloc[0]["OverallQual"])
        top_features = (
            FeatureContribution("numeric__OverallQual", quality * 100),
            FeatureContribution("numeric__GrLivArea", -200.0),
            FeatureContribution("numeric__GarageCars", 100.0),
            FeatureContribution("numeric__LotArea", -50.0),
            FeatureContribution("numeric__YearBuilt", 25.0),
        )
        return PredictionExplanation(
            top_features=top_features,
            positive_features=(top_features[0], top_features[2], top_features[4]),
            negative_features=(top_features[1], top_features[3]),
            waterfall_image="dGVzdA==",
        )

    @staticmethod
    def house_sections(page):
        sections = re.findall(
            r'<fieldset class="compare-house-card(?: compare-house-b)?">(.*?)</fieldset>',
            page,
            re.DOTALL,
        )
        if len(sections) != 2:
            raise AssertionError(f"Expected two house sections, found {len(sections)}.")
        return sections

    def test_comparison_uses_independent_rows_and_calculates_b_minus_a(self):
        with patch.object(appp.model, "predict", wraps=appp.model.predict) as predict:
            response = self.client.post("/compare", data=comparison_form_data())

        self.assertEqual(response.status_code, 200)
        self.assertEqual(predict.call_count, 2)
        self.assertEqual(len(self.explanation_calls), 2)

        page = response.get_data(as_text=True)
        row_a, prediction_a = self.explanation_calls[0]
        row_b, prediction_b = self.explanation_calls[1]
        self.assertEqual(row_a.iloc[0]["OverallQual"], 7)
        self.assertEqual(row_b.iloc[0]["OverallQual"], 5)
        self.assertEqual(prediction_a, float(appp.model.predict(row_a)[0]))
        self.assertEqual(prediction_b, float(appp.model.predict(row_b)[0]))
        self.assertAlmostEqual(parse_price(page, "house-a-price"), prediction_a, places=2)
        self.assertAlmostEqual(parse_price(page, "house-b-price"), prediction_b, places=2)

        difference = re.search(r'id="price-difference" data-value="([^"]+)"', page)
        self.assertIsNotNone(difference)
        self.assertAlmostEqual(
            float(difference.group(1)),
            float(
                Decimal(f"{prediction_b:.2f}")
                - Decimal(f"{prediction_a:.2f}")
            ),
            places=2,
        )
        expected_higher_message = (
            "House B has the higher estimate."
            if prediction_b > prediction_a
            else "House A has the higher estimate."
            if prediction_a > prediction_b
            else "Both houses have the same estimate."
        )
        self.assertIn(expected_higher_message, page)

        self.assertEqual(page.count('class="input-comparison-table'), 1)
        self.assertEqual(page.count('data-field="'), 18)
        for input_name, specification in appp.NUMERIC_INPUTS.items():
            expected_a = (
                HOUSE_A[input_name]
                if specification.feature in {"YearBuilt", "YearRemodAdd", "YrSold"}
                else f"{int(HOUSE_A[input_name]):,}"
            )
            expected_b = (
                HOUSE_B[input_name]
                if specification.feature in {"YearBuilt", "YearRemodAdd", "YrSold"}
                else f"{int(HOUSE_B[input_name]):,}"
            )
            self.assertIn(
                f'<tr data-field="{specification.label}"',
                page,
            )
            row = re.search(
                rf'<tr data-field="{re.escape(specification.label)}".*?'
                rf'<td>{re.escape(expected_a)}</td>\s*<td>{re.escape(expected_b)}</td>',
                page,
                re.DOTALL,
            )
            self.assertIsNotNone(row, specification.label)
        self.assertIn('<tr data-field="Kitchen Quality"', page)
        self.assertIn('<tr data-field="Neighborhood"', page)
        self.assertRegex(
            page,
            r'(?s)<tr data-field="Kitchen Quality".*?<td>Gd</td>\s*<td>TA</td>',
        )
        self.assertRegex(
            page,
            r'(?s)<tr data-field="Neighborhood".*?<td>CollgCr</td>\s*<td>OldTown</td>',
        )
        self.assertIn("other 61 raw model predictors use identical training-data defaults", page)
        self.assertIn('id="house-a-shap"', page)
        self.assertIn('id="house-b-shap"', page)
        self.assertIn("House Quality", page)
        self.assertIn("Top 5 by absolute impact", page)

    def assert_invalid_house(self, form_data, house_index, error_text):
        with patch.object(appp.model, "predict") as predict:
            response = self.client.post("/compare", data=form_data)

        self.assertEqual(response.status_code, 400)
        self.assertEqual(predict.call_count, 0)
        self.assertEqual(self.explanation_calls, [])
        sections = self.house_sections(response.get_data(as_text=True))
        target_section = sections[house_index]
        other_section = sections[1 - house_index]
        self.assertIn(error_text, target_section)
        self.assertNotIn(error_text, other_section)
        return sections[0], sections[1]

    def test_missing_house_a_field_shows_error_and_preserves_both_values(self):
        form_data = comparison_form_data()
        del form_data["a_YrSold"]
        section_a, section_b = self.assert_invalid_house(
            form_data,
            0,
            "This field is required.",
        )
        self.assertRegex(section_a, r'(?s)name="a_quality".*?value="7"')
        self.assertRegex(section_b, r'(?s)name="b_quality".*?value="5"')

    def test_invalid_house_a_value_shows_range_error_and_preserves_value(self):
        form_data = comparison_form_data()
        form_data["a_quality"] = "99"
        section_a, _ = self.assert_invalid_house(
            form_data,
            0,
            "Enter a value from 1 to 10.",
        )
        self.assertRegex(section_a, r'(?s)name="a_quality".*?value="99"')

    def test_missing_house_b_field_shows_error_and_preserves_both_values(self):
        form_data = comparison_form_data()
        del form_data["b_Neighborhood"]
        section_a, section_b = self.assert_invalid_house(
            form_data,
            1,
            "Choose a value.",
        )
        self.assertRegex(section_a, r'(?s)name="a_quality".*?value="7"')
        self.assertRegex(section_b, r'(?s)name="b_quality".*?value="5"')

    def test_invalid_house_b_category_is_preserved_and_rejected(self):
        form_data = comparison_form_data()
        form_data["b_KitchenQual"] = "Unknown"
        section_a, section_b = self.assert_invalid_house(
            form_data,
            1,
            "Choose one of the listed training-data values.",
        )
        self.assertIn("Unrecognized value: Unknown", section_b)
        self.assertNotIn("Unrecognized value: Unknown", section_a)

    def test_house_b_shap_failure_does_not_hide_either_price_or_house_a_explanation(self):
        def fail_only_for_house_b(pipeline, raw_features, prediction):
            if raw_features.iloc[0]["OverallQual"] == 5:
                raise ShapExplanationError("test-only House B failure")
            return self.make_explanation(pipeline, raw_features, prediction)

        with patch(
            "appp.create_prediction_explanation",
            side_effect=fail_only_for_house_b,
        ):
            response = self.client.post("/compare", data=comparison_form_data())

        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIsNotNone(parse_price(page, "house-a-price"))
        self.assertIsNotNone(parse_price(page, "house-b-price"))
        self.assertIn("House A", page[page.index('id="house-a-shap"'):page.index('id="house-b-shap"')])
        self.assertIn(
            "House B prediction succeeded, but its SHAP explanation is temporarily unavailable.",
            page[page.index('id="house-b-shap"'):],
        )
        self.assertIn("House Quality", page[page.index('id="house-a-shap"'):page.index('id="house-b-shap"')])

    def test_existing_single_house_prediction_route_still_works(self):
        original_predict = appp.model.predict
        with patch.object(appp.model, "predict", wraps=original_predict) as predict:
            response = self.client.post("/predict", data=HOUSE_A)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(predict.call_count, 1)
        self.assertEqual(len(self.explanation_calls), 1)
        row, expected_price = self.explanation_calls[0]
        page = response.get_data(as_text=True)
        self.assertAlmostEqual(parse_price(page, "summary-title"), expected_price, places=2)
        self.assertIn("House Quality", page)
        self.assertIn("Top 5 by absolute impact", page)
        self.assertEqual(float(original_predict(row)[0]), expected_price)

    def test_comparison_form_has_two_complete_prefixed_input_sets(self):
        response = self.client.get("/compare")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn('name="a_quality"', page)
        self.assertIn('name="b_quality"', page)
        self.assertIn('name="a_Neighborhood"', page)
        self.assertIn('name="b_Neighborhood"', page)
        self.assertEqual(page.count('type="number"'), 32)
        self.assertEqual(page.count('name="a_KitchenQual"'), 1)
        self.assertEqual(page.count('name="b_KitchenQual"'), 1)
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn('href="/compare"', home.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
