"""Persistence helpers.

Processed features are stored as Parquet (best for analytics) and forecasts /
metrics / monitoring snapshots are written to SQLite for local development.
In Docker Compose a PostgreSQL service is provided as the production
warehouse (see docker-compose.yml / README); the code paths exercised here
work unchanged with only the storage backend swapped.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import SQLITE_DB


def connect(db_path: str | Path = SQLITE_DB) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS forecasts (
            store_id INTEGER, product_id INTEGER, date TEXT,
            prediction REAL, lower_bound REAL, upper_bound REAL,
            model_version TEXT, created_at TEXT);
        CREATE TABLE IF NOT EXISTS model_metrics (
            model_name TEXT, model_version TEXT, metric TEXT,
            value REAL, created_at TEXT);
        CREATE TABLE IF NOT EXISTS monitoring_snapshots (
            created_at TEXT, wape REAL, max_psi REAL,
            retrain_recommended INTEGER, payload_json TEXT);
    """)
    conn.commit()


def save_features_parquet(df: pd.DataFrame, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def write_forecasts(df: pd.DataFrame, model_version: str,
                    db_path: str | Path = SQLITE_DB) -> int:
    if df.empty:
        return 0
    conn = connect(db_path)
    init_db(conn)
    now = datetime.now(UTC).isoformat()
    records = [{
        "store_id": int(r.store_id), "product_id": int(r.product_id),
        "date": str(pd.Timestamp(r.date).date()),
        "prediction": float(r.prediction), "lower_bound": float(r.lower_bound),
        "upper_bound": float(r.upper_bound),
        "model_version": model_version, "created_at": now,
    } for r in df.itertuples(index=False)]
    conn.executemany(
        "INSERT INTO forecasts VALUES (:store_id,:product_id,:date,:prediction,"
        ":lower_bound,:upper_bound,:model_version,:created_at)", records)
    conn.commit()
    conn.close()
    return len(records)


def write_metrics(metric_rows: list[dict], db_path: str | Path = SQLITE_DB) -> None:
    conn = connect(db_path)
    init_db(conn)
    now = datetime.now(UTC).isoformat()
    conn.executemany(
        "INSERT INTO model_metrics VALUES (?,?,?,?,?)",
        [(r["model_name"], r.get("model_version", ""), r["metric"],
          float(r["value"]) if r["value"] is not None else None, now)
         for r in metric_rows])
    conn.commit()
    conn.close()


def write_monitoring_snapshot(snapshot: dict, db_path: str | Path = SQLITE_DB) -> None:
    conn = connect(db_path)
    init_db(conn)
    drift = snapshot.get("drift", [])
    max_psi = max([d["psi"] for d in drift], default=None)
    conn.execute(
        "INSERT INTO monitoring_snapshots VALUES (?,?,?,?,?)",
        (snapshot["generated_at"], snapshot.get("wape"), max_psi,
         int(bool(snapshot.get("retraining_recommendation", {}).get("recommended"))),
         json.dumps(snapshot)))
    conn.commit()
    conn.close()
