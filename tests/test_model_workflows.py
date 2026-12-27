import hashlib
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from advanced_ml.final_model import main as deprecated_final_model_main
from advanced_ml.generate_submission import (
    build_parser,
    build_submission,
    generate_submission,
    validate_paths,
)
from advanced_ml.train_model import (
    artifact_paths,
    build_manifest,
    load_training_config,
    load_training_data,
    validate_version,
    write_new_artifact_bundle,
)


VALID_CONFIG = {
    "target_column": "SalePrice",
    "identifier_column": "Id",
    "random_seed": 42,
    "estimator_parameters": {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 3,
        "min_samples_split": 5,
        "min_samples_leaf": 4,
        "subsample": 1.0,
    },
}


class StubPipeline:
    def __init__(self, predictions):
        self.predictions = predictions
        self.received_features = None

    def predict(self, features):
        self.received_features = features.copy()
        return self.predictions


class ModelWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.addCleanup(self.temporary_directory.cleanup)

    def test_training_configuration_validation(self):
        config_path = self.root / "training_config.json"
        config_path.write_text(json.dumps(VALID_CONFIG), encoding="utf-8")
        self.assertEqual(load_training_config(config_path), VALID_CONFIG)

        invalid_config = dict(VALID_CONFIG)
        invalid_config["random_seed"] = -1
        config_path.write_text(json.dumps(invalid_config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "random_seed"):
            load_training_config(config_path)

    def test_version_identifier_and_unique_artifact_paths(self):
        self.assertEqual(validate_version("release_1.0"), "release_1.0")
        with self.assertRaises(ValueError):
            validate_version("../unsafe")

        first_model, first_manifest = artifact_paths("v1", self.root)
        second_model, second_manifest = artifact_paths("v2", self.root)
        self.assertNotEqual(first_model, second_model)
        self.assertNotEqual(first_manifest, second_manifest)
        self.assertEqual(first_model.name, "house_price_gb_v1.pkl")
        self.assertEqual(first_manifest.name, "house_price_gb_v1.pkl.json")

    def test_existing_artifact_collision_is_rejected(self):
        model_path, manifest_path = artifact_paths("v1", self.root)
        model_path.write_bytes(b"existing model")
        with self.assertRaises(FileExistsError):
            write_new_artifact_bundle(
                model_path, manifest_path, b"new model", b"new manifest"
            )
        self.assertEqual(model_path.read_bytes(), b"existing model")
        self.assertFalse(manifest_path.exists())

    def test_existing_manifest_collision_does_not_leave_partial_model(self):
        model_path, manifest_path = artifact_paths("v1", self.root)
        manifest_path.write_text("existing manifest", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_new_artifact_bundle(
                model_path, manifest_path, b"new model", b"new manifest"
            )
        self.assertFalse(model_path.exists())
        self.assertEqual(manifest_path.read_text(encoding="utf-8"), "existing manifest")

    def test_manifest_contains_versions_and_sha256_values(self):
        manifest = build_manifest(
            artifact_filename="house_price_gb_v1.pkl",
            training_rows=3,
            train_csv_sha256=hashlib.sha256(b"training").hexdigest(),
            model_artifact_sha256=hashlib.sha256(b"model").hexdigest(),
            random_seed=42,
            estimator_parameters={"n_estimators": 400, "random_state": 42},
            target_column="SalePrice",
        )
        expected_fields = {
            "python_version",
            "numpy_version",
            "pandas_version",
            "scipy_version",
            "scikit_learn_version",
            "random_seed",
            "estimator_parameters",
            "target_column",
            "training_row_count",
            "training_csv_sha256",
            "model_artifact_sha256",
            "artifact_filename",
        }
        self.assertEqual(set(manifest), expected_fields)
        for field in ("training_csv_sha256", "model_artifact_sha256"):
            self.assertRegex(manifest[field], re.compile(r"^[0-9a-f]{64}$"))

    def test_missing_training_csv_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "Training data"):
            load_training_data(self.root / "missing.csv")

    def test_submission_arguments_are_required(self):
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                build_parser().parse_args([])

    def test_deprecated_combined_entry_point_does_not_run(self):
        with self.assertRaisesRegex(SystemExit, "deprecated"):
            deprecated_final_model_main()

    def test_missing_input_paths_are_rejected_before_model_loading(self):
        model_path = self.root / "model.pkl"
        test_path = self.root / "test.csv"
        output_path = self.root / "output.csv"
        loader = Mock()
        with self.assertRaises(FileNotFoundError):
            generate_submission(
                model_path,
                test_path,
                output_path,
                model_loader=loader,
            )
        loader.assert_not_called()

    def test_existing_submission_output_is_rejected(self):
        model_path = self.root / "model.pkl"
        test_path = self.root / "input.csv"
        output_path = self.root / "output.csv"
        model_path.write_bytes(b"stub model path")
        test_path.write_text("Id,Feature\n1,10\n", encoding="utf-8")
        output_path.write_text("preserve me", encoding="utf-8")
        loader = Mock()

        with self.assertRaises(FileExistsError):
            generate_submission(
                model_path,
                test_path,
                output_path,
                model_loader=loader,
            )
        loader.assert_not_called()
        self.assertEqual(output_path.read_text(encoding="utf-8"), "preserve me")

    def test_stub_pipeline_submission_preserves_ids_and_row_count(self):
        test_data = pd.DataFrame(
            {"Id": [501, 203, 704], "Area": [1000, 1200, 1400]}
        )
        pipeline = StubPipeline([100000.0, 125000.0, 150000.0])

        submission = build_submission(pipeline, test_data)

        self.assertEqual(len(submission), len(test_data))
        self.assertEqual(list(submission.columns), ["Id", "SalePrice"])
        self.assertEqual(submission["Id"].tolist(), [501, 203, 704])
        self.assertEqual(
            pipeline.received_features["Area"].tolist(), [1000, 1200, 1400]
        )

    def test_submission_writer_creates_new_parent_directories(self):
        output_path = self.root / "new" / "nested" / "submission.csv"
        from advanced_ml.generate_submission import write_new_submission

        write_new_submission(
            pd.DataFrame({"Id": [9], "SalePrice": [101000.0]}),
            output_path,
        )
        saved = pd.read_csv(output_path)
        self.assertEqual(saved["Id"].tolist(), [9])
        self.assertEqual(saved["SalePrice"].tolist(), [101000.0])

    def test_stub_pipeline_with_wrong_prediction_count_is_rejected(self):
        test_data = pd.DataFrame({"Id": [1, 2], "Area": [900, 1100]})
        with self.assertRaisesRegex(ValueError, "one prediction"):
            build_submission(StubPipeline([100000.0]), test_data)

    def test_path_validation_rejects_output_collision(self):
        model_path = self.root / "model.pkl"
        test_path = self.root / "input.csv"
        model_path.write_bytes(b"stub model")
        test_path.write_text("Id,Area\n1,1000\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            validate_paths(model_path, test_path, test_path)


if __name__ == "__main__":
    unittest.main()
