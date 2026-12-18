"""Gestion SQLite : historique des prédictions et paramètres (requêtes paramétrées uniquement)."""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from utils.helpers import get_db_path
from utils.validators import FEATURE_COLS

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    batch_id TEXT,
    hour INTEGER NOT NULL,
    day_of_week INTEGER NOT NULL,
    month INTEGER NOT NULL,
    temperature REAL NOT NULL,
    humidity REAL NOT NULL,
    is_weekend INTEGER NOT NULL,
    is_holiday INTEGER NOT NULL,
    previous_consumption REAL NOT NULL,
    predicted_kwh REAL NOT NULL,
    model_info TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created ON predictions (created_at);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

HISTORY_COLUMNS = ["prediction_id", "created_at", "kind", "batch_id"] + FEATURE_COLS + ["predicted_kwh", "model_info"]
KINDS = {"manual": "Prédiction manuelle", "simulation": "Simulation de scénario", "csv_batch": "Prédiction CSV"}


def _path(db_path) -> Path:
    return Path(db_path) if db_path else get_db_path()


@contextmanager
def _connect(db_path=None):
    path = _path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=None) -> None:
    with _connect(db_path) as conn:
        conn.executescript(SCHEMA)


def new_id() -> str:
    return uuid.uuid4().hex[:12].upper()


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def save_predictions(records: list[dict], db_path=None) -> int:
    """Enregistre des prédictions. Chaque dict contient les 8 variables + predicted_kwh + kind."""
    if not records:
        return 0
    init_db(db_path)
    rows = []
    for r in records:
        rows.append((r["prediction_id"], r.get("created_at") or now_iso(), r["kind"], r.get("batch_id"),
                     *[r[c] for c in FEATURE_COLS], float(r["predicted_kwh"]), r.get("model_info")))
    sql = ("INSERT INTO predictions (prediction_id, created_at, kind, batch_id, " + ", ".join(FEATURE_COLS)
           + ", predicted_kwh, model_info) VALUES (" + ",".join(["?"] * (4 + len(FEATURE_COLS) + 2)) + ")")
    with _connect(db_path) as conn:
        conn.executemany(sql, rows)
    return len(rows)


def list_predictions(limit: int = 200, kind: str | None = None, db_path=None) -> pd.DataFrame:
    init_db(db_path)
    sql = "SELECT " + ", ".join(HISTORY_COLUMNS) + " FROM predictions"
    params: list = []
    if kind:
        sql += " WHERE kind = ?"
        params.append(kind)
    sql += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
    params.append(int(limit))
    with _connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def count_predictions(kind: str | None = None, db_path=None) -> int:
    init_db(db_path)
    sql, params = "SELECT COUNT(*) FROM predictions", []
    if kind:
        sql += " WHERE kind = ?"
        params.append(kind)
    with _connect(db_path) as conn:
        return int(conn.execute(sql, params).fetchone()[0])


def last_prediction(db_path=None) -> dict | None:
    df = list_predictions(limit=1, db_path=db_path)
    return None if df.empty else df.iloc[0].to_dict()


def export_history(db_path=None) -> pd.DataFrame:
    init_db(db_path)
    with _connect(db_path) as conn:
        return pd.read_sql_query("SELECT " + ", ".join(HISTORY_COLUMNS)
                                 + " FROM predictions ORDER BY created_at, rowid", conn)


def clear_history(db_path=None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM predictions")


def get_setting(key: str, default: str | None = None, db_path=None) -> str | None:
    init_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(key: str, value: str, db_path=None) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("INSERT INTO settings (key, value) VALUES (?, ?) "
                     "ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))
