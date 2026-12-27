"""Generate a Kaggle-format CSV from an explicitly selected model and test file.

Run from the project root with:
    python -m advanced_ml.generate_submission --model MODEL.pkl \
        --test-data data/test.csv --output submissions/submission.csv

Only this module reads Kaggle test data. Pickle files can execute code when
loaded, so only use model artifacts from a trusted source.
"""

import argparse
import pickle
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


IDENTIFIER = "Id"
TARGET = "SalePrice"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a submission from an explicit model and test CSV."
    )
    parser.add_argument("--model", required=True, type=Path, help="Trusted model artifact.")
    parser.add_argument("--test-data", required=True, type=Path, help="Input test CSV.")
    parser.add_argument("--output", required=True, type=Path, help="New output CSV path.")
    return parser


def validate_paths(model_path: Path, test_data_path: Path, output_path: Path) -> None:
    """Validate all paths and refuse an existing output before loading a model."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact was not found: {model_path}")
    if not test_data_path.is_file():
        raise FileNotFoundError(f"Test data file was not found: {test_data_path}")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_path}")
    if output_path.resolve() in {
        model_path.resolve(),
        test_data_path.resolve(),
    }:
        raise ValueError("Output path must be different from model and test-data paths.")


def validate_test_data(test_data: pd.DataFrame) -> None:
    if IDENTIFIER not in test_data.columns:
        raise ValueError(f"Test data must contain the {IDENTIFIER!r} column.")
    if TARGET in test_data.columns:
        raise ValueError(
            f"Test data must not contain the target column {TARGET!r}."
        )
    if test_data.empty:
        raise ValueError("Test data must contain at least one row.")
    if test_data[IDENTIFIER].isna().any() or test_data[IDENTIFIER].duplicated().any():
        raise ValueError(f"Test identifiers {IDENTIFIER!r} must be non-missing and unique.")


def load_model(model_path: Path) -> Any:
    """Load the explicitly supplied trusted pickle artifact."""
    with model_path.open("rb") as model_file:
        return pickle.load(model_file)


def build_submission(pipeline: Any, test_data: pd.DataFrame) -> pd.DataFrame:
    """Predict one finite, non-negative price per row and preserve input IDs."""
    validate_test_data(test_data)
    features = test_data.drop(columns=[IDENTIFIER])
    predictions = np.asarray(pipeline.predict(features), dtype=float)
    if predictions.ndim != 1 or len(predictions) != len(test_data):
        raise ValueError(
            "The model must return exactly one prediction for each test-data row."
        )
    if not np.isfinite(predictions).all():
        raise ValueError("The model returned non-finite predictions.")

    submission = pd.DataFrame(
        {
            IDENTIFIER: test_data[IDENTIFIER].reset_index(drop=True),
            TARGET: np.clip(predictions, 0, None),
        }
    )
    if list(submission.columns) != [IDENTIFIER, TARGET]:
        raise AssertionError("Submission columns must be Id and SalePrice.")
    return submission


def write_new_submission(submission: pd.DataFrame, output_path: Path) -> None:
    """Write a submission with create-new semantics and clean up partial output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output_path.open("x", encoding="utf-8", newline="") as output_file:
            created = True
            submission.to_csv(output_file, index=False)
    except Exception:
        if created:
            try:
                output_path.unlink()
            except FileNotFoundError:
                pass
        raise


def generate_submission(
    model_path: Path,
    test_data_path: Path,
    output_path: Path,
    *,
    model_loader: Callable[[Path], Any] = load_model,
) -> Path:
    """Validate inputs, load the selected model, and create a new output CSV."""
    validate_paths(model_path, test_data_path, output_path)
    try:
        test_data = pd.read_csv(test_data_path)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"Test data CSV is empty: {test_data_path}") from error
    except pd.errors.ParserError as error:
        raise ValueError(f"Test data CSV could not be parsed: {test_data_path}") from error
    validate_test_data(test_data)

    pipeline = model_loader(model_path)
    submission = build_submission(pipeline, test_data)
    write_new_submission(submission, output_path)
    return output_path


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_path = generate_submission(args.model, args.test_data, args.output)
    print(f"Submission saved: {output_path}")


if __name__ == "__main__":
    main()
