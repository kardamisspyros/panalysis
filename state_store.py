"""
state_store.py
==============
SQLite-backed persistence for order records and audit events.

Design principles
-----------------
- Single source of truth for all order state.
- Thread-safe: one connection shared, writes serialised with a Lock.
- WAL mode: concurrent readers don't block the writer.
- Atomic transitions: status updates check the current status before writing,
  preventing race conditions on concurrent threads.
- Audit log: every status change is recorded in order_events with a timestamp.
- Schema migration: a version table lets future migrations run exactly once.

This module is intentionally decoupled from order_manager.py types.
It speaks plain Python dicts so it can be used by any layer above.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 2

_DDL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER PRIMARY KEY,
    applied_at  REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key  TEXT    NOT NULL UNIQUE,
    order_link_id    TEXT    NOT NULL,
    exchange_id      TEXT,
    symbol           TEXT    NOT NULL,
    side             TEXT    NOT NULL,
    order_type       TEXT    NOT NULL,
    qty              REAL    NOT NULL,
    price            REAL,
    tp_price         REAL,
    sl_price         REAL,
    reduce_only      INTEGER NOT NULL DEFAULT 0,
    status           TEXT    NOT NULL DEFAULT 'PENDING',
    filled_qty       REAL    NOT NULL DEFAULT 0.0,
    avg_fill_price   REAL,
    source           TEXT    NOT NULL DEFAULT '',
    error_msg        TEXT,
    created_at       REAL    NOT NULL,
    submitted_at     REAL,
    filled_at        REAL,
    closed_at        REAL
);

CREATE INDEX IF NOT EXISTS idx_orders_symbol ON orders (symbol);
CREATE INDEX IF NOT EXISTS idx_orders_status ON orders (status);
CREATE INDEX IF NOT EXISTS idx_orders_exchid ON orders (exchange_id);

CREATE TABLE IF NOT EXISTS order_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    order_key   TEXT    NOT NULL,
    event       TEXT    NOT NULL,
    detail      TEXT    NOT NULL DEFAULT '',
    ts          REAL    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_key ON order_events (order_key);
"""

_NOTES_DDL = """
CREATE TABLE IF NOT EXISTS trade_notes (
    note_key   TEXT PRIMARY KEY,
    body       TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);
"""

# Columns returned by get_order* methods — defines the public dict contract.
_ORDER_COLS = (
    "idempotency_key", "order_link_id", "exchange_id",
    "symbol", "side", "order_type",
    "qty", "price", "tp_price", "sl_price", "reduce_only",
    "status", "filled_qty", "avg_fill_price",
    "source", "error_msg",
    "created_at", "submitted_at", "filled_at", "closed_at",
)


class StateStore:
    """
    Thread-safe SQLite store for order lifecycle state.

    Usage
    -----
        store = StateStore()                # default path: trading_state.db
        store = StateStore("data/prod.db")  # custom path

        store.save_order({
            "idempotency_key": "abc123",
            "order_link_id":   "abc123",
            "symbol":          "BTCUSDT",
            "side":            "Buy",
            "order_type":      "Market",
            "qty":             0.001,
            "status":          "PENDING",
            "created_at":      time.time(),
        })

        store.transition("abc123", from_status="PENDING",
                         to_status="SUBMITTED",
                         exchange_id="bybit-order-999",
                         submitted_at=time.time())
    """

    def __init__(self, db_path: str = "trading_state.db") -> None:
        self._db_path = db_path
        self._lock    = threading.Lock()
        self._conn    = self._connect()
        self._apply_schema()

    # ── Connection & schema ───────────────────────────────────────────────────

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self._db_path,
            check_same_thread = False,   # we serialise writes ourselves
            isolation_level   = None,    # autocommit; we manage transactions
        )
        conn.row_factory = sqlite3.Row
        return conn

    def _apply_schema(self) -> None:
        # executescript() issues an implicit COMMIT before executing, so it
        # cannot run inside _write()'s BEGIN IMMEDIATE transaction.  Apply DDL
        # first, then insert the version row under a normal _write() transaction.
        self._conn.executescript(_DDL)
        self._conn.executescript(_NOTES_DDL)   # additive — safe on v1 databases
        with self._write() as cur:
            row = cur.execute(
                "SELECT version FROM schema_version WHERE version = ?",
                (_SCHEMA_VERSION,)).fetchone()
            if row is None:
                cur.execute(
                    "INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                    (_SCHEMA_VERSION, time.time()))
        logger.debug("StateStore ready  db=%s  schema_v=%d",
                     self._db_path, _SCHEMA_VERSION)

    @contextmanager
    def _write(self) -> Generator[sqlite3.Cursor, None, None]:
        """Serialised write context — acquires Lock and wraps in a transaction."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.cursor()
                yield cur
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _row_to_dict(self, row: Optional[sqlite3.Row]) -> Optional[dict]:
        if row is None:
            return None
        return dict(row)

    # ── Writes ────────────────────────────────────────────────────────────────

    def save_order(self, data: dict) -> None:
        """
        Insert a new order record.
        ``data`` must include at minimum: idempotency_key, order_link_id,
        symbol, side, order_type, qty, status, created_at.
        """
        fields  = [k for k in _ORDER_COLS if k in data]
        placeholders = ", ".join("?" * len(fields))
        cols    = ", ".join(fields)
        values  = [data[f] for f in fields]

        with self._write() as cur:
            cur.execute(
                f"INSERT INTO orders ({cols}) VALUES ({placeholders})",
                values)
            self._log_event_cur(cur, data["idempotency_key"],
                                "CREATED", data.get("status", "PENDING"))

    def transition(
        self,
        idempotency_key: str,
        from_status:     str,
        to_status:       str,
        **updates: Any,
    ) -> bool:
        """
        Atomically move an order from ``from_status`` to ``to_status``.

        Returns True if the row was updated, False if the status check failed
        (i.e. another thread already moved it).  Callers must check the return
        value — silent False means a concurrent update won; the caller should
        re-read the record and decide what to do.

        Extra keyword args are written to the matching columns (e.g.
        ``exchange_id="abc"`` sets the exchange_id column).
        """
        updates["status"] = to_status
        allowed = {c for c in _ORDER_COLS} - {"idempotency_key", "created_at"}
        safe    = {k: v for k, v in updates.items() if k in allowed}

        set_clause = ", ".join(f"{k} = ?" for k in safe)
        values     = list(safe.values()) + [idempotency_key, from_status]

        with self._write() as cur:
            cur.execute(
                f"UPDATE orders SET {set_clause} "
                "WHERE idempotency_key = ? AND status = ?",
                values)
            changed = cur.rowcount == 1
            if changed:
                self._log_event_cur(
                    cur, idempotency_key,
                    f"{from_status}→{to_status}",
                    str({k: v for k, v in updates.items() if k != "status"}))
            else:
                logger.warning(
                    "transition(%s): expected status=%s, update skipped",
                    idempotency_key, from_status)
        return changed

    def update_fill(
        self,
        idempotency_key: str,
        filled_qty:      float,
        avg_fill_price:  float,
        new_status:      str,
        filled_at:       Optional[float] = None,
    ) -> None:
        """Unconditional fill update — used when we receive a confirmed fill."""
        ts = filled_at or time.time()
        with self._write() as cur:
            cur.execute(
                "UPDATE orders SET filled_qty=?, avg_fill_price=?, "
                "status=?, filled_at=? "
                "WHERE idempotency_key=?",
                (filled_qty, avg_fill_price, new_status, ts, idempotency_key))
            self._log_event_cur(
                cur, idempotency_key, f"FILL→{new_status}",
                f"qty={filled_qty} price={avg_fill_price}")

    def set_error(self, idempotency_key: str, error_msg: str) -> None:
        with self._write() as cur:
            cur.execute(
                "UPDATE orders SET status='ERROR', error_msg=?, closed_at=? "
                "WHERE idempotency_key=?",
                (error_msg, time.time(), idempotency_key))
            self._log_event_cur(cur, idempotency_key, "ERROR", error_msg)

    # ── Reads (no lock needed — WAL allows concurrent readers) ────────────────

    def get_order(self, idempotency_key: str) -> Optional[dict]:
        """Fetch a single order by its idempotency key."""
        row = self._conn.execute(
            "SELECT * FROM orders WHERE idempotency_key = ?",
            (idempotency_key,)).fetchone()
        return self._row_to_dict(row)

    def get_order_by_exchange_id(self, exchange_id: str) -> Optional[dict]:
        """Fetch a single order by the exchange-assigned order ID."""
        row = self._conn.execute(
            "SELECT * FROM orders WHERE exchange_id = ?",
            (exchange_id,)).fetchone()
        return self._row_to_dict(row)

    def get_order_by_link_id(self, order_link_id: str) -> Optional[dict]:
        """Fetch a single order by the client-supplied order_link_id."""
        row = self._conn.execute(
            "SELECT * FROM orders WHERE order_link_id = ?",
            (order_link_id,)).fetchone()
        return self._row_to_dict(row)

    def get_orders_by_status(
        self,
        status:  str | tuple[str, ...],
        symbol:  Optional[str] = None,
    ) -> list[dict]:
        """Return all orders matching ``status`` (single value or tuple)."""
        if isinstance(status, str):
            status = (status,)
        placeholders = ", ".join("?" * len(status))
        params: list = list(status)

        query = f"SELECT * FROM orders WHERE status IN ({placeholders})"
        if symbol:
            query  += " AND symbol = ?"
            params += [symbol]
        query += " ORDER BY created_at DESC"

        rows = self._conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_events(self, idempotency_key: str) -> list[dict]:
        """Return the full audit trail for one order."""
        rows = self._conn.execute(
            "SELECT event, detail, ts FROM order_events "
            "WHERE order_key = ? ORDER BY ts",
            (idempotency_key,)).fetchall()
        return [dict(r) for r in rows]

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _log_event_cur(
        cur:   sqlite3.Cursor,
        key:   str,
        event: str,
        detail: str = "",
    ) -> None:
        """Write an audit event row using an already-open cursor."""
        cur.execute(
            "INSERT INTO order_events (order_key, event, detail, ts) "
            "VALUES (?, ?, ?, ?)",
            (key, event, detail, time.time()))

    # ── Trade notes ───────────────────────────────────────────────────────────

    def save_note(self, note_key: str, body: str) -> None:
        """Upsert a trade note.  ``note_key`` is typically "SYMBOL_HH:MM:SS"."""
        with self._write() as cur:
            cur.execute(
                "INSERT INTO trade_notes (note_key, body, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(note_key) DO UPDATE"
                "   SET body = excluded.body, updated_at = excluded.updated_at",
                (note_key, body, time.time()),
            )

    def load_notes(self) -> dict:
        """Return all trade notes as {note_key: body}."""
        rows = self._conn.execute(
            "SELECT note_key, body FROM trade_notes"
        ).fetchall()
        return {r["note_key"]: r["body"] for r in rows}

    def close(self) -> None:
        """Close the database connection. Call on clean shutdown."""
        try:
            self._conn.close()
        except Exception:
            pass
