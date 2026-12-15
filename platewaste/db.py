"""SQLite scan log: one scan per plate, one leftover row per dish."""
from __future__ import annotations

import os
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

# Set PLATEWASTE_DB=data/demo.db to view the synthetic demo data instead of real scans.
DB_PATH = Path(os.environ.get("PLATEWASTE_DB", Path(__file__).resolve().parent.parent / "data" / "scans.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    meal TEXT,
    image_path TEXT
);
CREATE TABLE IF NOT EXISTS leftovers (
    scan_id INTEGER NOT NULL REFERENCES scans(id),
    dish TEXT NOT NULL,
    pct_left REAL,
    grams_left REAL,
    cost_left REAL
);
"""


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    return con


def save_scan(rows: list[dict], meal: str, image_path: str | None = None,
              ts: datetime | None = None, path: Path = DB_PATH) -> int:
    with connect(path) as con:
        cur = con.execute("INSERT INTO scans (ts, meal, image_path) VALUES (?, ?, ?)",
                          ((ts or datetime.now()).isoformat(timespec="seconds"), meal, image_path))
        scan_id = cur.lastrowid
        con.executemany(
            "INSERT INTO leftovers VALUES (?, ?, ?, ?, ?)",
            [(scan_id, r["dish"], r["pct_left"], r["grams_left"], r["cost_left"]) for r in rows
             if r["grams_left"] == r["grams_left"]],  # skip NaN (no reference yet)
        )
        return scan_id


def load(path: Path = DB_PATH) -> pd.DataFrame:
    with connect(path) as con:
        df = pd.read_sql_query(
            "SELECT s.id AS scan_id, s.ts, s.meal, l.dish, l.pct_left, l.grams_left, l.cost_left "
            "FROM leftovers l JOIN scans s ON s.id = l.scan_id", con)
    df["ts"] = pd.to_datetime(df["ts"])
    df["day"] = df["ts"].dt.date
    return df
