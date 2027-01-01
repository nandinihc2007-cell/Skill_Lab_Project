from pathlib import Path
import sqlite3
from typing import Any, Dict, List

DB_PATH = Path("predictions.db")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id TEXT NOT NULL UNIQUE,
                image_name TEXT NOT NULL,
                status TEXT NOT NULL,
                detected_attributes TEXT NOT NULL,
                top_score REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_prediction(
    prediction_id: str,
    image_name: str,
    status: str,
    detected_attributes: str,
    top_score: float,
    timestamp: str,
) -> Dict[str, Any]:
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO predictions
                (prediction_id, image_name, status, detected_attributes, top_score, timestamp)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (prediction_id, image_name, status, detected_attributes, top_score, timestamp),
        )
        conn.commit()

    return {
        "prediction_id": prediction_id,
        "image_name": image_name,
        "status": status,
        "detected_attributes": detected_attributes,
        "top_score": top_score,
        "timestamp": timestamp,
    }


def fetch_history(limit: int = 200) -> List[Dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT prediction_id, image_name, status, detected_attributes, top_score, timestamp
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]