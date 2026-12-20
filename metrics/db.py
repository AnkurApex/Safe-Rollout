import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd

DB_PATH = Path("metrics.db")

REQUESTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, user_id TEXT, mode TEXT, bucket INTEGER, served TEXT,
    pred_v1 REAL, pred_v2 REAL, lat_v1_ms REAL, lat_v2_ms REAL,
    disagreement REAL, actual REAL,
    distance_km REAL, traffic_level INTEGER, is_rain INTEGER
)"""
EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL, stage INTEGER, action TEXT, reason TEXT
)"""
COLS = ["ts", "user_id", "mode", "bucket", "served", "pred_v1", "pred_v2",
        "lat_v1_ms", "lat_v2_ms", "disagreement", "actual",
        "distance_km", "traffic_level", "is_rain"]


def connect():
    return sqlite3.connect(DB_PATH, timeout=10)


def init_db():
    with closing(connect()) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute(REQUESTS_SCHEMA)
        c.execute(EVENTS_SCHEMA)
        c.execute("CREATE INDEX IF NOT EXISTS idx_req_ts ON requests(ts)")
        c.commit()


def insert_request(row: dict) -> int:
    with closing(connect()) as c:
        cur = c.execute(
            f"INSERT INTO requests ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})",
            [row.get(k) for k in COLS],
        )
        c.commit()
        return cur.lastrowid


def update_label(request_id: int, actual: float):
    with closing(connect()) as c:
        c.execute("UPDATE requests SET actual=? WHERE id=?", (actual, request_id))
        c.commit()


def insert_event(stage: int, action: str, reason: str):
    with closing(connect()) as c:
        c.execute("INSERT INTO events (ts, stage, action, reason) VALUES (?,?,?,?)",
                  (time.time(), stage, action, reason))
        c.commit()


def fetch_v2_rows(since_ts: float) -> pd.DataFrame:
    """Rows served by v2 since the current stage began."""
    with closing(connect()) as c:
        return pd.read_sql(
            "SELECT * FROM requests WHERE served='v2' AND ts >= ?", c, params=(since_ts,))

