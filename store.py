"""Small SQLite store for SpotWatch events, sessions and payment tickets.

Runs on the machine or on the cloud. If the filesystem is read-only it quietly
falls back to in-memory storage so detection and payments keep working.
"""
from __future__ import annotations

import json
import os
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_PATH = os.getenv("SPOTWATCH_DB", str(HERE / "spotwatch.db"))
_lock = threading.RLock()
_memory = False


def _connect():
    global _memory
    if _memory:
        c = sqlite3.connect(":memory:", timeout=5, check_same_thread=False)
        c.row_factory = sqlite3.Row
        return c
    try:
        c = sqlite3.connect(DB_PATH, timeout=5, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA busy_timeout=5000")
        return c
    except sqlite3.OperationalError:
        _memory = True
        return sqlite3.connect(":memory:", timeout=5, check_same_thread=False)


@contextmanager
def _db():
    c = _connect()
    try:
        with c:
            yield c
    finally:
        c.close()


def mode():
    return "memory" if _memory else "sqlite"


def init():
    with _lock, _db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL NOT NULL,
            kind TEXT NOT NULL,
            device TEXT NOT NULL DEFAULT '',
            spot INTEGER,
            session TEXT NOT NULL DEFAULT '',
            plate TEXT NOT NULL DEFAULT '',
            plate_confidence REAL NOT NULL DEFAULT 0,
            vehicle TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL DEFAULT '',
            detail TEXT NOT NULL DEFAULT '',
            data TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            spot INTEGER NOT NULL,
            state TEXT NOT NULL DEFAULT 'car',
            started REAL NOT NULL,
            ended REAL,
            plate TEXT NOT NULL DEFAULT '',
            plate_confidence REAL NOT NULL DEFAULT 0,
            vehicle TEXT NOT NULL DEFAULT '',
            review INTEGER NOT NULL DEFAULT 0,
            paid_seconds INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active'
        );
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket TEXT NOT NULL UNIQUE,
            session TEXT NOT NULL,
            spot INTEGER NOT NULL,
            plate TEXT NOT NULL DEFAULT '',
            minutes INTEGER NOT NULL,
            created REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'paid'
        );
        CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
        CREATE INDEX IF NOT EXISTS idx_sessions_spot ON sessions(spot, started);
        CREATE INDEX IF NOT EXISTS idx_tickets_session ON tickets(session);
        """)


def add_event(kind, *, device="", spot=None, session="", plate="", plate_confidence=0.0,
              vehicle="", state="", detail="", data=None):
    with _lock, _db() as c:
        c.execute(
            "INSERT INTO events (ts,kind,device,spot,session,plate,plate_confidence,vehicle,state,detail,data) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), str(kind), str(device), spot, str(session), str(plate),
             float(plate_confidence or 0), str(vehicle), str(state), str(detail),
             json.dumps(data) if data is not None else ""),
        )


def open_session(session, spot, started=None, plate="", vehicle=""):
    with _lock, _db() as c:
        c.execute(
            "INSERT OR IGNORE INTO sessions (id,spot,state,started,plate,vehicle) "
            "VALUES (?,?,?,?,?,?)",
            (str(session), int(spot), "car", started or time.time(), str(plate), str(vehicle)),
        )


def close_session(session, status="completed", ended=None):
    with _lock, _db() as c:
        c.execute(
            "UPDATE sessions SET ended=?, status=? WHERE id=? AND ended IS NULL",
            (ended or time.time(), str(status), str(session)),
        )


def close_all_active(status="interrupted"):
    """A restarted process cannot prove old cars are still there."""
    with _lock, _db() as c:
        c.execute("UPDATE sessions SET ended=?, status=? WHERE ended IS NULL",
                  (time.time(), str(status)))


def active_session(spot):
    with _lock, _db() as c:
        r = c.execute(
            "SELECT id FROM sessions WHERE spot=? AND ended IS NULL ORDER BY started DESC LIMIT 1",
            (int(spot),),
        ).fetchone()
    return r["id"] if r else ""


def get_session(session):
    with _lock, _db() as c:
        r = c.execute("SELECT * FROM sessions WHERE id=?", (str(session),)).fetchone()
    return dict(r) if r else None


def attach_plate(session, plate, confidence):
    """Keep the best plate seen for this session."""
    old = get_session(session) or {}
    if old.get("plate") and float(old.get("plate_confidence") or 0) >= float(confidence):
        return False
    with _lock, _db() as c:
        c.execute("UPDATE sessions SET plate=?, plate_confidence=? WHERE id=?",
                  (str(plate), float(confidence), str(session)))
    return True


def set_review(session, review):
    with _lock, _db() as c:
        c.execute("UPDATE sessions SET review=? WHERE id=?", (int(bool(review)), str(session)))


def payment(session, spot, plate, minutes):
    """Create one receipt per payment; repeated calls are safe for the same session."""
    number = "SW-" + time.strftime("%Y%m%d", time.gmtime()) + "-" + secrets.token_hex(2).upper()
    with _lock, _db() as c:
        c.execute(
            "INSERT INTO tickets (ticket,session,spot,plate,minutes,created) VALUES (?,?,?,?,?,?)",
            (number, str(session), int(spot), str(plate), int(minutes), time.time()),
        )
        c.execute(
            "UPDATE sessions SET paid_seconds=paid_seconds+?, plate=CASE WHEN plate='' THEN ? ELSE plate END "
            "WHERE id=?",
            (int(minutes) * 60, str(plate), str(session)),
        )
    return {"ticket": number, "session": str(session), "spot": int(spot), "minutes": int(minutes)}


def recent(limit=20):
    with _lock, _db() as c:
        rows = c.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def sessions(limit=20):
    with _lock, _db() as c:
        rows = c.execute("SELECT * FROM sessions ORDER BY started DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def tickets(limit=20):
    with _lock, _db() as c:
        rows = c.execute("SELECT * FROM tickets ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def counts():
    with _lock, _db() as c:
        out = {}
        for table in ("events", "sessions", "tickets"):
            out[table] = c.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()["n"]
        out["active"] = c.execute("SELECT COUNT(*) AS n FROM sessions WHERE ended IS NULL").fetchone()["n"]
    return out
