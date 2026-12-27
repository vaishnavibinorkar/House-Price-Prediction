"""SQLite storage for successful house-price predictions."""

from collections.abc import Mapping, Sequence
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "instance" / "prediction_history.db"
INPUT_COUNT = 18


class HistoryStorageError(RuntimeError):
    """A history database operation failed."""


def _connect(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _ensure_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            prediction_type TEXT NOT NULL
                CHECK (prediction_type IN ('single', 'comparison'))
        );

        CREATE TABLE IF NOT EXISTS prediction_history_houses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            history_id INTEGER NOT NULL
                REFERENCES prediction_history(id) ON DELETE CASCADE,
            house_label TEXT NOT NULL
                CHECK (house_label IN ('single', 'A', 'B')),
            predicted_price REAL NOT NULL,
            submitted_inputs_json TEXT NOT NULL,
            UNIQUE (history_id, house_label)
        );

        CREATE INDEX IF NOT EXISTS idx_prediction_history_timestamp
            ON prediction_history(timestamp_utc DESC, id DESC);
        CREATE INDEX IF NOT EXISTS idx_prediction_history_houses_history_id
            ON prediction_history_houses(history_id);
        """
    )


def _serialize_inputs(submitted_inputs: Mapping[str, object]) -> str:
    if len(submitted_inputs) != INPUT_COUNT:
        raise HistoryStorageError(
            f"Prediction history requires exactly {INPUT_COUNT} submitted inputs."
        )
    try:
        return json.dumps(
            dict(submitted_inputs),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise HistoryStorageError(
            "Submitted inputs could not be encoded for prediction history."
        ) from error


def _save_record(
    prediction_type: str,
    houses: Sequence[tuple[str, float, Mapping[str, object]]],
    *,
    database_path: str | Path,
    timestamp_utc: datetime | None,
) -> int:
    if prediction_type == "single":
        expected_labels = ("single",)
    elif prediction_type == "comparison":
        expected_labels = ("A", "B")
    else:
        raise ValueError(f"Unsupported prediction type: {prediction_type!r}")
    if tuple(house[0] for house in houses) != expected_labels:
        raise ValueError("House labels do not match the prediction type.")

    serialized_houses = []
    for label, price, submitted_inputs in houses:
        numeric_price = float(price)
        if not math.isfinite(numeric_price):
            raise ValueError("Predicted prices must be finite numbers.")
        serialized_houses.append(
            (label, numeric_price, _serialize_inputs(submitted_inputs))
        )

    timestamp = timestamp_utc or datetime.now(timezone.utc)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Prediction history timestamps must include a timezone.")
    timestamp_text = (
        timestamp.astimezone(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )

    try:
        with closing(_connect(database_path)) as connection:
            _ensure_schema(connection)
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO prediction_history (timestamp_utc, prediction_type)
                    VALUES (?, ?)
                    """,
                    (timestamp_text, prediction_type),
                )
                history_id = int(cursor.lastrowid)
                connection.executemany(
                    """
                    INSERT INTO prediction_history_houses (
                        history_id,
                        house_label,
                        predicted_price,
                        submitted_inputs_json
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (history_id, label, price, inputs_json)
                        for label, price, inputs_json in serialized_houses
                    ],
                )
            return history_id
    except (OSError, sqlite3.Error) as error:
        raise HistoryStorageError("Prediction history could not be saved.") from error


def save_single_prediction(
    predicted_price: float,
    submitted_inputs: Mapping[str, object],
    *,
    database_path: str | Path = DATABASE_PATH,
    timestamp_utc: datetime | None = None,
) -> int:
    """Save one successful single-house prediction and its 18 submitted values."""
    return _save_record(
        "single",
        (("single", predicted_price, submitted_inputs),),
        database_path=database_path,
        timestamp_utc=timestamp_utc,
    )


def save_comparison_prediction(
    price_a: float,
    inputs_a: Mapping[str, object],
    price_b: float,
    inputs_b: Mapping[str, object],
    *,
    database_path: str | Path = DATABASE_PATH,
    timestamp_utc: datetime | None = None,
) -> int:
    """Atomically save both houses in one comparison history record."""
    return _save_record(
        "comparison",
        (
            ("A", price_a, inputs_a),
            ("B", price_b, inputs_b),
        ),
        database_path=database_path,
        timestamp_utc=timestamp_utc,
    )


def list_history_records(
    *, database_path: str | Path = DATABASE_PATH
) -> list[dict[str, object]]:
    """Return saved predictions newest first, including their displayed prices."""
    try:
        with closing(_connect(database_path)) as connection:
            _ensure_schema(connection)
            rows = connection.execute(
                """
                SELECT
                    history.id,
                    history.timestamp_utc,
                    history.prediction_type,
                    MAX(CASE WHEN houses.house_label = 'single'
                             THEN houses.predicted_price END) AS single_price,
                    MAX(CASE WHEN houses.house_label = 'A'
                             THEN houses.predicted_price END) AS price_a,
                    MAX(CASE WHEN houses.house_label = 'B'
                             THEN houses.predicted_price END) AS price_b
                FROM prediction_history AS history
                LEFT JOIN prediction_history_houses AS houses
                    ON houses.history_id = history.id
                GROUP BY history.id
                ORDER BY history.timestamp_utc DESC, history.id DESC
                """
            ).fetchall()
            return [dict(row) for row in rows]
    except (OSError, sqlite3.Error) as error:
        raise HistoryStorageError("Prediction history could not be loaded.") from error


def get_history_record(
    record_id: int, *, database_path: str | Path = DATABASE_PATH
) -> dict[str, object] | None:
    """Return one saved record and its inputs without running the model."""
    try:
        with closing(_connect(database_path)) as connection:
            _ensure_schema(connection)
            record = connection.execute(
                """
                SELECT id, timestamp_utc, prediction_type
                FROM prediction_history
                WHERE id = ?
                """,
                (record_id,),
            ).fetchone()
            if record is None:
                return None

            houses = connection.execute(
                """
                SELECT id, house_label, predicted_price, submitted_inputs_json
                FROM prediction_history_houses
                WHERE history_id = ?
                ORDER BY CASE house_label
                    WHEN 'single' THEN 0
                    WHEN 'A' THEN 1
                    ELSE 2
                END
                """,
                (record_id,),
            ).fetchall()
            result = dict(record)
            result["houses"] = [
                {
                    "id": house["id"],
                    "house_label": house["house_label"],
                    "predicted_price": house["predicted_price"],
                    "submitted_inputs": json.loads(
                        house["submitted_inputs_json"]
                    ),
                }
                for house in houses
            ]
            return result
    except (OSError, sqlite3.Error, json.JSONDecodeError) as error:
        raise HistoryStorageError("Prediction history details could not be loaded.") from error


def delete_history_record(
    record_id: int, *, database_path: str | Path = DATABASE_PATH
) -> bool:
    """Delete one record; linked house rows are removed by the foreign-key cascade."""
    try:
        with closing(_connect(database_path)) as connection:
            _ensure_schema(connection)
            with connection:
                cursor = connection.execute(
                    "DELETE FROM prediction_history WHERE id = ?",
                    (record_id,),
                )
            return cursor.rowcount > 0
    except (OSError, sqlite3.Error) as error:
        raise HistoryStorageError("Prediction history record could not be deleted.") from error
