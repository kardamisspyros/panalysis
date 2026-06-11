"""
signal_logger.py
================
Persists every entry signal to a local SQLite database and provides helpers
for querying history and exporting to CSV.

Schema: signals(id, timestamp, asset, tf, signal, mtf_score, stf_score, price, ml_conf)

Performance design:
  - log() is non-blocking: rows are enqueued and flushed by a background writer.
  - Writer batches rows in one executemany() per drain cycle (reduces lock contention).
  - WAL journal mode lets reads and writes proceed concurrently without blocking each other.
  - PRAGMA synchronous=NORMAL cuts fsync overhead while staying crash-safe for our use case.
"""

import csv
import logging
import queue
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("QuantBot.SignalLogger")

from app_paths import PROJECT_ROOT
DB_PATH = PROJECT_ROOT / "signals.db"


class SignalLogger:
    """Persists every entry signal to a local SQLite database.

    Write path (log):  enqueue → return immediately (never blocks the caller).
    Background thread: drains the queue, batches rows, commits in one shot.
    Read path (get_history, export_csv): opens a fresh WAL-mode read connection.
    """

    def __init__(self, db_path=None):
        self.db_path = str(db_path or DB_PATH)
        self._init_db()

        self._write_queue: queue.Queue = queue.Queue()
        self._writer = threading.Thread(
            target=self._drain_queue,
            daemon=True,
            name="SignalLogWriter",
        )
        self._writer.start()

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _connect(self, timeout: float = 5.0) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=timeout)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id        INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT    NOT NULL,
                    asset     TEXT    NOT NULL,
                    tf        TEXT    NOT NULL,
                    signal    TEXT    NOT NULL,
                    mtf_score REAL,
                    stf_score REAL,
                    price     REAL,
                    ml_conf   REAL
                )
            """)
            # Migration: add ml_conf to existing databases that don't have it yet
            try:
                conn.execute("ALTER TABLE signals ADD COLUMN ml_conf REAL")
            except sqlite3.OperationalError:
                pass  # column already exists

    def _drain_queue(self):
        """Background worker: block until a row arrives, batch-flush, repeat."""
        conn = self._connect()
        while True:
            try:
                # Block until at least one row is available (5 s timeout so the
                # thread stays alive even when idle, without spinning)
                first = self._write_queue.get(timeout=5)
            except queue.Empty:
                continue

            # Drain any additional rows that arrived while we were waiting
            batch = [first]
            while True:
                try:
                    batch.append(self._write_queue.get_nowait())
                except queue.Empty:
                    break

            try:
                conn.executemany(
                    "INSERT INTO signals "
                    "(timestamp, asset, tf, signal, mtf_score, stf_score, price, ml_conf) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    batch,
                )
                conn.commit()
            except Exception as e:
                logger.warning("SignalLogger write batch failed (%d rows): %s", len(batch), e)
                try:
                    conn.rollback()
                except Exception:
                    pass

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def log(self, asset: str, tf: str, signal: str,
            mtf_score: float = None, stf_score: float = None,
            price: float = None, ml_conf: float = None):
        """Enqueue one signal row. Returns immediately — never blocks the caller."""
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._write_queue.put((ts, asset, tf, signal, mtf_score, stf_score, price, ml_conf))

    def get_history(self, limit: int = 200):
        """Return most-recent signals, newest first."""
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    "SELECT timestamp, asset, tf, signal, "
                    "mtf_score, stf_score, price, ml_conf "
                    "FROM signals ORDER BY id DESC LIMIT ?",
                    (limit,),
                )
                return cursor.fetchall()
        except Exception as e:
            logger.warning("SignalLogger.get_history failed: %s", e)
            return []

    def export_csv(self, path: str = "signal_history.csv") -> str:
        """Export entire history to CSV. Returns the file path written."""
        rows = self.get_history(limit=10_000)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Asset", "TF", "Signal",
                             "MTF %", "STF %", "Price", "ML Conf%"])
            writer.writerows(rows)
        logger.info("Signal history exported to %s (%d rows)", path, len(rows))
        return path

    def clear(self):
        """Wipe all rows (use with caution)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM signals")
            conn.commit()
