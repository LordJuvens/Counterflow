"""SQLite storage. One file, data/counterflow.db.

The ledger table is the single source of truth for money. Cash and positions
are always re-derived from it. Nothing else can change the balance.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading

SCHEMA = """
PRAGMA journal_mode=WAL;

-- Money. Append-only, hash-chained. Types: DEPOSIT (exactly once), FILL, FEE.
CREATE TABLE IF NOT EXISTS ledger (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    kind        TEXT NOT NULL,
    symbol      TEXT,
    qty         REAL NOT NULL DEFAULT 0,     -- signed share change (+buy / -sell)
    price       REAL NOT NULL DEFAULT 0,     -- fill price incl. costs
    cash_delta  REAL NOT NULL,               -- signed cash change
    evidence    TEXT NOT NULL,               -- JSON: the live quote this fill used
    trade_id    INTEGER,
    prev_hash   TEXT NOT NULL,
    hash        TEXT NOT NULL
);

-- Trade bookkeeping (intent, exits). Money lives in the ledger, not here.
CREATE TABLE IF NOT EXISTS trades (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id    INTEGER,
    symbol       TEXT NOT NULL,
    side         TEXT NOT NULL,              -- LONG / SHORT
    playbook     TEXT NOT NULL,              -- RIDE / FADE
    qty          REAL NOT NULL,
    entry_price  REAL NOT NULL,
    entry_ts     REAL NOT NULL,
    take_profit  REAL NOT NULL,
    stop_loss    REAL NOT NULL,
    deadline_ts  REAL NOT NULL,
    exit_price   REAL,
    exit_ts      REAL,
    exit_reason  TEXT,
    pnl          REAL,
    ret_pct      REAL,
    status       TEXT NOT NULL DEFAULT 'OPEN'
);

CREATE TABLE IF NOT EXISTS news (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    guid        TEXT UNIQUE NOT NULL,
    ts_pub      REAL NOT NULL,
    ts_seen     REAL NOT NULL,
    source      TEXT,
    title       TEXT NOT NULL,
    link        TEXT,
    tickers     TEXT,                        -- JSON list
    event_type  TEXT,
    direction   INTEGER,                     -- +1 / -1 / 0
    impulse     REAL,                        -- predicted algo move, % (signed)
    confidence  REAL,
    classifier  TEXT,                        -- rules / ollama:<model> / anthropic:<model>
    rationale   TEXT,
    origin      TEXT NOT NULL DEFAULT 'live', -- live / history (warm start)
    backlog     INTEGER NOT NULL DEFAULT 0    -- 1 = already in the feed when the app started (lag not meaningful)
);

-- One row per (headline, ticker) the agent considered.
CREATE TABLE IF NOT EXISTS signals (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    news_id       INTEGER NOT NULL,
    symbol        TEXT NOT NULL,
    event_type    TEXT NOT NULL,
    created_ts    REAL NOT NULL,
    status        TEXT NOT NULL DEFAULT 'PENDING',   -- PENDING / WATCHING / DECIDED / EXPIRED
    sources       INTEGER NOT NULL DEFAULT 1,
    impulse_typ   REAL,                              -- predicted algo move for a typical stock, %
    impulse_pred  REAL,                              -- ... rescaled to this stock's volatility, %
    sigma30       REAL,                              -- this stock's typical 30-min move, %
    move_realized REAL,                              -- abnormal move since news, %
    ratio         REAL,
    ref_price     REAL,
    first_seen_ts REAL,                              -- first look during a session
    fade_levels   TEXT,                              -- JSON: overshoot levels already crossed
    decided_ts    REAL,
    decision      TEXT,                              -- RIDE / FADE / DRIFT / SKIP
    reason        TEXT,
    trade_id      INTEGER,
    origin        TEXT NOT NULL DEFAULT 'live'
);

-- Episodic memory: what happened after each signal, for each playbook.
CREATE TABLE IF NOT EXISTS episodes (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_id    INTEGER NOT NULL,
    symbol       TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    playbook     TEXT NOT NULL,
    tag          TEXT NOT NULL,                       -- first_sight / cross_1.5 ... (when it entered)
    direction    INTEGER NOT NULL,
    entry_ts     REAL NOT NULL,
    entry_price  REAL NOT NULL,
    impulse_pred REAL,
    move_at_entry REAL,
    ratio        REAL,
    impulse_sigma REAL,                               -- predicted algo move in units of the stock's volatility
    move_sigma   REAL,                                -- actual move at entry, same units
    tp_pct       REAL,                                -- exits for this episode (volatility-scaled)
    sl_pct       REAL,
    deadline_ts  REAL,
    origin       TEXT NOT NULL DEFAULT 'live',
    real         INTEGER NOT NULL DEFAULT 0,          -- 1 = actually traded
    status       TEXT NOT NULL DEFAULT 'OPEN',
    exit_ts      REAL,
    exit_price   REAL,
    ret_pct      REAL,                                -- after costs
    exit_reason  TEXT,
    followup_abn REAL                                 -- abnormal move over the window, % (learns algo impulse)
);

-- Semantic memory: beliefs distilled from episodes. kind = BELIEF / CONTRADICTION / PATTERN
CREATE TABLE IF NOT EXISTS beliefs (
    key         TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    stats       TEXT NOT NULL,
    confidence  REAL NOT NULL,
    updated_ts  REAL NOT NULL
);

-- Procedural memory: tunable strategy parameters and their history.
CREATE TABLE IF NOT EXISTS procedural (
    key         TEXT PRIMARY KEY,
    value       REAL NOT NULL,
    updated_ts  REAL NOT NULL,
    reason      TEXT
);

-- Hypotheses: one per (event type or '*', playbook). Real money only goes to PROMOTED ones.
CREATE TABLE IF NOT EXISTS cells (
    key           TEXT PRIMARY KEY,
    event_type    TEXT NOT NULL,
    playbook      TEXT NOT NULL,
    status        TEXT NOT NULL,      -- COLLECTING / NO_EDGE / TESTING / PROMOTED
    checkpoint_ts REAL,               -- TESTING: only fresh live episodes after this count as the test
    promoted_ts   REAL,
    stats         TEXT NOT NULL,
    note          TEXT,
    updated_ts    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS journal (
    id    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts    REAL NOT NULL,
    kind  TEXT NOT NULL,          -- INFO / TRADE / REFLECTION / WARN / ERROR
    text  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equity (
    ts          REAL PRIMARY KEY,
    equity      REAL NOT NULL,
    cash        REAL NOT NULL,
    benchmark   REAL                       -- what $start in the benchmark would be worth
);

CREATE TABLE IF NOT EXISTS kv (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_signals_status ON signals(status);
CREATE INDEX IF NOT EXISTS idx_episodes_status ON episodes(status);
CREATE INDEX IF NOT EXISTS idx_episodes_pb ON episodes(playbook, tag, status);
CREATE INDEX IF NOT EXISTS idx_news_pub ON news(ts_pub);
"""


SCHEMA_VERSION = 2


def open_store(path: str) -> "Store":
    """Open the database, archiving it first if it was made by an older, incompatible version.
    Nothing is deleted: the old run is kept as data/archive-v1-<time>.db."""
    if path != ":memory:" and os.path.exists(path):
        try:
            con = sqlite3.connect(path)
            row = con.execute("SELECT value FROM kv WHERE key='schema_version'").fetchone()
            con.close()
            version = json.loads(row[0]) if row else 1
        except Exception:
            version = 1
        if version != SCHEMA_VERSION:
            import time as _t
            dest = os.path.join(os.path.dirname(path), f"archive-v{version}-{_t.strftime('%Y%m%d-%H%M%S')}.db")
            for ext in ("", "-wal", "-shm"):
                if os.path.exists(path + ext):
                    os.replace(path + ext, dest + ext)
    store = Store(path)
    store.kv_set("schema_version", SCHEMA_VERSION)
    return store


class Store:
    """Thread-safe wrapper around one SQLite connection."""

    def __init__(self, path: str):
        if path != ":memory:":
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def execute(self, sql: str, params: tuple | list = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query(self, sql: str, params: tuple | list = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple | list = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def kv_get(self, key: str, default=None):
        row = self.one("SELECT value FROM kv WHERE key=?", (key,))
        return json.loads(row["value"]) if row else default

    def kv_set(self, key: str, value) -> None:
        self.execute("INSERT INTO kv(key,value) VALUES(?,?) "
                     "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, json.dumps(value)))

    def log(self, kind: str, text: str, ts: float) -> None:
        self.execute("INSERT INTO journal(ts,kind,text) VALUES(?,?,?)", (ts, kind, text))
