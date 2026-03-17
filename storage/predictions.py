"""
Postgres persistence for prediction history.

Uses asyncpg for async I/O. Connection pool is initialized at startup.
Schema is created on first use (no migration tool required for MVP).
"""

import json
import os
from typing import Optional

import asyncpg

from models.prediction import Prediction

_pool: Optional[asyncpg.Pool] = None

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/workflow_predictor",
)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id              SERIAL PRIMARY KEY,
    submitted_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    code_hash       TEXT NOT NULL,
    framework_detected TEXT NOT NULL,
    node_count      INTEGER NOT NULL,
    prediction_json JSONB NOT NULL,
    confidence_score FLOAT NOT NULL,
    feedback        TEXT DEFAULT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_code_hash ON predictions (code_hash);
CREATE INDEX IF NOT EXISTS idx_predictions_submitted_at ON predictions (submitted_at DESC);
"""


async def init_pool():
    """Initialize the connection pool. Call once at application startup."""
    global _pool
    _pool = await asyncpg.create_pool(DATABASE_URL, min_size=2, max_size=10)
    async with _pool.acquire() as conn:
        await conn.execute(CREATE_TABLE_SQL)


async def close_pool():
    """Gracefully close the connection pool. Call at application shutdown."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None


async def save_prediction(prediction: Prediction) -> int:
    """
    Persist a prediction to Postgres. Returns the new row ID.
    Raises if the pool is not initialized.
    """
    if _pool is None:
        raise RuntimeError("Database pool not initialized. Call init_pool() first.")

    prediction_json = json.loads(prediction.model_dump_json())

    async with _pool.acquire() as conn:
        row_id = await conn.fetchval(
            """
            INSERT INTO predictions
                (code_hash, framework_detected, node_count, prediction_json, confidence_score)
            VALUES ($1, $2, $3, $4, $5)
            RETURNING id
            """,
            prediction.code_hash,
            prediction.framework_detected,
            len(prediction.nodes),
            json.dumps(prediction_json),
            prediction.confidence_score,
        )
    return row_id


async def get_prediction(prediction_id: int) -> Optional[dict]:
    """Fetch a single prediction by ID."""
    if _pool is None:
        return None
    async with _pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM predictions WHERE id = $1", prediction_id
        )
    return dict(row) if row else None


async def record_feedback(prediction_id: int, feedback: str) -> bool:
    """
    Record developer feedback on a prediction.
    feedback: "correct" | "incorrect" | free-text
    """
    if _pool is None:
        return False
    async with _pool.acquire() as conn:
        result = await conn.execute(
            "UPDATE predictions SET feedback = $1 WHERE id = $2",
            feedback,
            prediction_id,
        )
    return result == "UPDATE 1"


async def get_recent_predictions(limit: int = 20) -> list[dict]:
    """Return the most recent predictions (for dashboard/debugging)."""
    if _pool is None:
        return []
    async with _pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT id, submitted_at, code_hash, framework_detected,
                   node_count, confidence_score, feedback
            FROM predictions
            ORDER BY submitted_at DESC
            LIMIT $1
            """,
            limit,
        )
    return [dict(r) for r in rows]
