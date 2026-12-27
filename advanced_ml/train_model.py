"""Train and save a versioned Gradient Boosting pipeline from data/train.csv.

Run from the project root with:
    python -m advanced_ml.train_model --version v1

This module does not read Kaggle test data or generate a submission.
"""

import argparse
import hashlib
import io
import json
import math
import pickle
import re
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import GradientBoostingRegressor

from advanced_ml.feature_engineering import create_features
from advanced_ml.model_tuning import create_gradient_boosting_pipeline
from advanced_ml.preprocessing import identify_feature_columns


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADVANCED_ML_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_CONFIG_PATH = ADVANCED_ML_DIR / "training_config.json"
DEFAULT_ARTIFACTS_DIR = ADVANCED_ML_DIR / "artifacts"
VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
EXPECTED_PARAMETER_NAMES = {
    "n_estimators",
    "learning_rate",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "subsample",
}


def validate_version(version: str) -> str:
    """Accept a simple version token that cannot escape the artifact directory."""
    if (
        not isinstance(version, str)
        or not VERSION_PATTERN.fullmatch(version)
        or version.endswith(".")
    ):
        raise ValueError(
            "Version must start with a letter or digit and contain only "
            "letters, digits, dots, underscores, or hyphens (maximum 64 characters)."
        )
    return version


def artifact_paths(
    version: str, artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR
) -> tuple[Path, Path]:
    """Return the new model and adjacent JSON manifest paths for a version."""
    safe_version = validate_version(version)
    stem = f"house_price_gb_{safe_version}.pkl"
    return artifacts_dir / stem, artifacts_dir / f"{stem}.json"


def load_training_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate the tracked training configuration."""
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Training configuration was not found: {config_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Training configuration is not valid JSON: {config_path}") from error

    expected_keys = {
        "target_column",
        "identifier_column",
        "random_seed",
        "estimator_parameters",
    }
    if not isinstance(config, dict) or set(config) != expected_keys:
        raise ValueError(
            "Training configuration must contain exactly: "
            + ", ".join(sorted(expected_keys))
        )
    if config["target_column"] != "SalePrice":
        raise ValueError("target_column must be 'SalePrice'.")
    if config["identifier_column"] != "Id":
        raise ValueError("identifier_column must be 'Id'.")

    random_seed = config["random_seed"]
    if isinstance(random_seed, bool) or not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer.")

    parameters = config["estimator_parameters"]
    if not isinstance(parameters, dict) or set(parameters) != EXPECTED_PARAMETER_NAMES:
        raise ValueError(
            "estimator_parameters must specify exactly the supported selected "
            "Gradient Boosting parameters."
        )
    for name in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"):
        value = parameters[name]
        minimum = 2 if name == "min_samples_split" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    learning_rate = parameters["learning_rate"]
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a finite positive number.")
    subsample = parameters["subsample"]
    if (
        isinstance(subsample, bool)
        or not isinstance(subsample, (int, float))
        or not math.isfinite(subsample)
        or not 0 < subsample <= 1
    ):
        raise ValueError("subsample must be a finite number greater than 0 and at most 1.")
    try:
        GradientBoostingRegressor(**parameters, random_state=random_seed)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid Gradient Boosting parameters: {error}") from error

    return config


def load_training_data(
    train_path: Path = DEFAULT_TRAIN_PATH,
    target_column: str = "SalePrice",
    identifier_column: str = "Id",
) -> tuple[pd.DataFrame, pd.Series, bytes]:
    """Read and validate the training CSV while retaining bytes for its checksum."""
    if not train_path.is_file():
        raise FileNotFoundError(f"Training data file was not found: {train_path}")

    csv_bytes = train_path.read_bytes()
    try:
        data = pd.read_csv(io.BytesIO(csv_bytes))
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Training CSV is empty: {train_path}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Training CSV could not be parsed: {train_path}") from error

    required_columns = {target_column, identifier_column}
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"Training CSV is missing required columns: {missing_columns}")
    if data.empty:
        raise ValueError("Training CSV must contain at least one row.")

    target = pd.to_numeric(data[target_column], errors="raise")
    target_values = target.to_numpy(dtype=float)
    if target.isna().any() or not np.isfinite(target_values).all():
        raise ValueError(f"Training target {target_column!r} must be finite and non-missing.")
    if data[identifier_column].isna().any() or data[identifier_column].duplicated().any():
        raise ValueError(f"Training identifier {identifier_column!r} must be non-missing and unique.")

    features = data.drop(columns=[target_column, identifier_column])
    if features.shape[1] == 0:
        raise ValueError("Training CSV must contain at least one predictor column.")
    return features, target, csv_bytes


def build_manifest(
    *,
    artifact_filename: str,
    training_rows: int,
    train_csv_sha256: str,
    model_artifact_sha256: str,
    random_seed: int,
    estimator_parameters: dict[str, Any],
    target_column: str,
) -> dict[str, Any]:
    """Build reproducibility metadata without recording machine-specific secrets."""
    return {
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "random_seed": random_seed,
        "estimator_parameters": estimator_parameters,
        "target_column": target_column,
        "training_row_count": training_rows,
        "training_csv_sha256": train_csv_sha256,
        "model_artifact_sha256": model_artifact_sha256,
        "artifact_filename": artifact_filename,
    }


def write_new_artifact_bundle(
    model_path: Path, manifest_path: Path, model_bytes: bytes, manifest_bytes: bytes
) -> None:
    """Create both output files exclusively, removing only partial files we created."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    created_paths: list[Path] = []
    try:
        with ExitStack() as stack:
            model_file = stack.enter_context(model_path.open("xb"))
            created_paths.append(model_path)
            manifest_file = stack.enter_context(manifest_path.open("xb"))
            created_paths.append(manifest_path)
            model_file.write(model_bytes)
            manifest_file.write(manifest_bytes)
    except Exception:
        for created_path in reversed(created_paths):
            try:
                created_path.unlink()
            except FileNotFoundError:
                pass
        raise


def train_and_save(
    version: str,
    *,
    train_path: Path = DEFAULT_TRAIN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
) -> tuple[Path, Path]:
    """Fit the configured pipeline on train.csv and save a new artifact bundle."""
    model_path, manifest_path = artifact_paths(version, artifacts_dir)
    if model_path.exists() or manifest_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing model or manifest for version {version!r}."
        )

    config = load_training_config(config_path)
    features, target, csv_bytes = load_training_data(
        train_path,
        config["target_column"],
        config["identifier_column"],
    )
    engineered_schema = create_features(features.iloc[:1])
    numeric_columns, categorical_columns = identify_feature_columns(engineered_schema)
    estimator_parameters = dict(config["estimator_parameters"])
    estimator = GradientBoostingRegressor(
        **estimator_parameters,
        random_state=config["random_seed"],
    )
    pipeline = create_gradient_boosting_pipeline(
        numeric_columns,
        categorical_columns,
        estimator,
    )
    pipeline.fit(features, target)

    model_bytes = pickle.dumps(pipeline, protocol=pickle.HIGHEST_PROTOCOL)
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    training_sha256 = hashlib.sha256(csv_bytes).hexdigest()
    manifest = build_manifest(
        artifact_filename=model_path.name,
        training_rows=len(features),
        train_csv_sha256=training_sha256,
        model_artifact_sha256=model_sha256,
        random_seed=config["random_seed"],
        estimator_parameters={
            **estimator_parameters,
            "random_state": config["random_seed"],
        },
        target_column=config["target_column"],
    )
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    write_new_artifact_bundle(model_path, manifest_path, model_bytes, manifest_bytes)
    return model_path, manifest_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a versioned Gradient Boosting model using data/train.csv."
    )
    parser.add_argument(
        "--version",
        required=True,
        help="New artifact version identifier, for example v1 or 2026-12-27.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    model_path, manifest_path = train_and_save(args.version)
    print(f"Model saved: {model_path}")
    print(f"Manifest saved: {manifest_path}")


if __name__ == "__main__":
    main()
