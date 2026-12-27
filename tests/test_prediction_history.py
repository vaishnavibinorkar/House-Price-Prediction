import os
import re
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("FLASK_SECRET_KEY", "test-only-secret-key")

import appp
from explainable_ai.web_explanations import (
    FeatureContribution,
    PredictionExplanation,
)
from history_store import (
    HistoryStorageError,
    get_history_record,
    list_history_records,
    save_comparison_prediction,
    save_single_prediction,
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


def comparison_form_data():
    return {
        **{f"a_{name}": value for name, value in HOUSE_A.items()},
        **{f"b_{name}": value for name, value in HOUSE_B.items()},
    }


def rendered_price(page: str) -> float:
    match = re.search(
        r'<h2 id="summary-title">\s*₹\s*([\d,]+\.\d{2})\s*</h2>',
        page,
    )
    if match is None:
        raise AssertionError("The prediction dashboard price was not rendered.")
    return float(match.group(1).replace(",", ""))


class PredictionHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "history.sqlite"
        self.original_config = {
            "TESTING": appp.app.config.get("TESTING"),
            "WTF_CSRF_ENABLED": appp.app.config.get("WTF_CSRF_ENABLED"),
            "SECRET_KEY": appp.app.config.get("SECRET_KEY"),
            "HISTORY_DATABASE_PATH": appp.app.config.get("HISTORY_DATABASE_PATH"),
        }
        appp.app.config.update(
            TESTING=True,
            WTF_CSRF_ENABLED=False,
            SECRET_KEY="test-only-secret-key",
            HISTORY_DATABASE_PATH=self.database_path,
        )
        self.client = appp.app.test_client()
        self.explanation_patcher = patch(
            "appp.create_prediction_explanation",
            return_value=PredictionExplanation(
                top_features=(FeatureContribution("numeric__OverallQual", 100.0),),
                positive_features=(FeatureContribution("numeric__OverallQual", 100.0),),
                negative_features=(),
                waterfall_image="dGVzdA==",
            ),
        )
        self.explanation_patcher.start()

    def tearDown(self):
        self.explanation_patcher.stop()
        for key, value in self.original_config.items():
            appp.app.config[key] = value
        self.temporary_directory.cleanup()

    def test_single_prediction_saves_price_and_exact_submitted_inputs(self):
        response = self.client.post("/predict", data=HOUSE_A)
        self.assertEqual(response.status_code, 200)

        records = list_history_records(database_path=self.database_path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["prediction_type"], "single")
        saved = get_history_record(records[0]["id"], database_path=self.database_path)
        self.assertEqual(saved["houses"][0]["house_label"], "single")
        self.assertEqual(saved["houses"][0]["submitted_inputs"], HOUSE_A)
        self.assertAlmostEqual(
            saved["houses"][0]["predicted_price"],
            rendered_price(response.get_data(as_text=True)),
            places=2,
        )
        self.assertTrue(records[0]["timestamp_utc"].endswith("Z"))

    def test_comparison_saves_both_predictions_and_exact_input_sets(self):
        response = self.client.post("/compare", data=comparison_form_data())
        self.assertEqual(response.status_code, 200)

        records = list_history_records(database_path=self.database_path)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["prediction_type"], "comparison")
        saved = get_history_record(records[0]["id"], database_path=self.database_path)
        houses = saved["houses"]
        self.assertEqual([house["house_label"] for house in houses], ["A", "B"])
        self.assertEqual(houses[0]["submitted_inputs"], HOUSE_A)
        self.assertEqual(houses[1]["submitted_inputs"], HOUSE_B)
        self.assertTrue(all(len(house["submitted_inputs"]) == 18 for house in houses))

    def test_history_list_is_newest_first(self):
        older = datetime(2026, 1, 1, tzinfo=timezone.utc)
        newer = datetime(2026, 2, 1, tzinfo=timezone.utc)
        first_id = save_single_prediction(
            100000,
            HOUSE_A,
            database_path=self.database_path,
            timestamp_utc=older,
        )
        second_id = save_single_prediction(
            200000,
            HOUSE_B,
            database_path=self.database_path,
            timestamp_utc=newer,
        )

        records = list_history_records(database_path=self.database_path)
        self.assertEqual([record["id"] for record in records], [second_id, first_id])

    def test_history_detail_displays_saved_values_without_predicting_again(self):
        record_id = save_single_prediction(
            234567.89,
            HOUSE_A,
            database_path=self.database_path,
        )
        with patch.object(appp.model, "predict") as predict:
            response = self.client.get(f"/history/{record_id}")

        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("₹ 234,567.89", page)
        self.assertIn("Living Area", page)
        self.assertIn("2000", page)
        self.assertIn("UTC", page)
        predict.assert_not_called()

    def test_comparison_history_detail_shows_both_saved_houses(self):
        response = self.client.post("/compare", data=comparison_form_data())
        records = list_history_records(database_path=self.database_path)
        detail = self.client.get(f"/history/{records[0]['id']}")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(detail.status_code, 200)
        page = detail.get_data(as_text=True)
        self.assertIn("House A", page)
        self.assertIn("House B", page)
        self.assertIn("House Quality", page)
        self.assertIn("<td>7</td>", page)
        self.assertIn("<td>5</td>", page)
        self.assertEqual(page.count("<tbody>"), 1)
        self.assertEqual(page.count("<tr>"), 19)

    def test_delete_is_confirmed_post_only_and_requires_csrf(self):
        record_id = save_single_prediction(
            234567.89,
            HOUSE_A,
            database_path=self.database_path,
        )
        detail_url = f"/history/{record_id}"

        self.assertEqual(self.client.get(f"{detail_url}/delete").status_code, 405)
        page_response = self.client.get(detail_url)
        page = page_response.get_data(as_text=True)
        self.assertIn("confirm('Delete this prediction history record?')", page)
        self.assertIn("name=\"csrf_token\"", page)

        appp.app.config["WTF_CSRF_ENABLED"] = True
        rejected = self.client.post(f"{detail_url}/delete")
        self.assertEqual(rejected.status_code, 400)
        self.assertIsNotNone(
            get_history_record(record_id, database_path=self.database_path)
        )

        token_match = re.search(r'name="csrf_token" value="([^"]+)"', page)
        self.assertIsNotNone(token_match)
        deleted = self.client.post(
            f"{detail_url}/delete",
            data={"csrf_token": token_match.group(1)},
        )
        self.assertEqual(deleted.status_code, 302)
        self.assertIsNone(get_history_record(record_id, database_path=self.database_path))
        with closing(sqlite3.connect(self.database_path)) as connection:
            linked_houses = connection.execute(
                "SELECT COUNT(*) FROM prediction_history_houses WHERE history_id = ?",
                (record_id,),
            ).fetchone()[0]
        self.assertEqual(linked_houses, 0)

    def test_comparison_write_rolls_back_if_second_house_insert_fails(self):
        list_history_records(database_path=self.database_path)
        with closing(sqlite3.connect(self.database_path)) as connection:
            connection.execute(
                """
                CREATE TRIGGER reject_house_b
                BEFORE INSERT ON prediction_history_houses
                WHEN NEW.house_label = 'B'
                BEGIN
                    SELECT RAISE(ABORT, 'simulated second-house failure');
                END;
                """
            )

        with self.assertRaises(HistoryStorageError):
            save_comparison_prediction(
                100000,
                HOUSE_A,
                200000,
                HOUSE_B,
                database_path=self.database_path,
            )

        with closing(sqlite3.connect(self.database_path)) as connection:
            record_count = connection.execute(
                "SELECT COUNT(*) FROM prediction_history"
            ).fetchone()[0]
            house_count = connection.execute(
                "SELECT COUNT(*) FROM prediction_history_houses"
            ).fetchone()[0]
        self.assertEqual(record_count, 0)
        self.assertEqual(house_count, 0)

    def test_prediction_forms_include_csrf_tokens_and_accept_valid_posts(self):
        appp.app.config["WTF_CSRF_ENABLED"] = True
        home_page = self.client.get("/")
        home_token = re.search(
            r'name="csrf_token" value="([^"]+)"',
            home_page.get_data(as_text=True),
        )
        self.assertIsNotNone(home_token)
        single = self.client.post(
            "/predict",
            data={**HOUSE_A, "csrf_token": home_token.group(1)},
        )
        self.assertEqual(single.status_code, 200)

        compare_page = self.client.get("/compare")
        compare_token = re.search(
            r'name="csrf_token" value="([^"]+)"',
            compare_page.get_data(as_text=True),
        )
        self.assertIsNotNone(compare_token)
        comparison = self.client.post(
            "/compare",
            data={
                **comparison_form_data(),
                "csrf_token": compare_token.group(1),
            },
        )
        self.assertEqual(comparison.status_code, 200)

    def test_missing_history_record_returns_404(self):
        self.assertEqual(self.client.get("/history/987654").status_code, 404)

    def test_single_prediction_survives_history_write_failure(self):
        with patch(
            "appp.save_single_prediction",
            side_effect=HistoryStorageError("simulated database write failure"),
        ):
            response = self.client.post("/predict", data=HOUSE_A)

        self.assertEqual(response.status_code, 200)
        self.assertIn(
            "Your prediction was generated, but it could not be saved to history.",
            response.get_data(as_text=True),
        )

    def test_comparison_survives_history_write_failure(self):
        with patch(
            "appp.save_comparison_prediction",
            side_effect=HistoryStorageError("simulated database write failure"),
        ):
            response = self.client.post("/compare", data=comparison_form_data())

        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("house-a-price", page)
        self.assertIn("house-b-price", page)
        self.assertIn("could not be saved to history", page)

    def test_history_read_failure_shows_clear_error(self):
        with patch(
            "appp.list_history_records",
            side_effect=HistoryStorageError("simulated database read failure"),
        ):
            response = self.client.get("/history")

        self.assertEqual(response.status_code, 503)
        self.assertIn(
            "Prediction history is temporarily unavailable.",
            response.get_data(as_text=True),
        )

    def test_existing_single_and_comparison_workflows_still_render(self):
        single = self.client.post("/predict", data=HOUSE_A)
        comparison = self.client.post("/compare", data=comparison_form_data())

        self.assertEqual(single.status_code, 200)
        self.assertEqual(comparison.status_code, 200)
        self.assertIn("Prediction <span>dashboard</span>", single.get_data(as_text=True))
        self.assertIn("House <span>comparison</span>", comparison.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
