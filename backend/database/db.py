"""SQLite persistence for jobs and alerts (stdlib sqlite3, one connection per call)."""
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone

from backend import config

_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    status TEXT NOT NULL,              -- queued | running | completed | failed
    stage TEXT,
    progress REAL DEFAULT 0,
    video_name TEXT, video_path TEXT,
    audio_name TEXT, audio_path TEXT,
    model_versions TEXT,               -- JSON
    result TEXT,                       -- JSON
    alert_status TEXT,
    error TEXT,
    runtime_s REAL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT,
    created_at TEXT NOT NULL,
    rule TEXT NOT NULL,
    dedup_key TEXT,
    status TEXT NOT NULL,              -- sent | not_configured | cooldown | duplicate | failed | test
    message TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_alerts_rule_time ON alerts(rule, created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at);
"""

JSON_FIELDS = ("model_versions", "result")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    con = sqlite3.connect(config.DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with connect() as con:
        con.executescript(SCHEMA)
        # migrations for databases created before the CCTV extension
        cols = {r[1] for r in con.execute("PRAGMA table_info(jobs)")}
        if "source" not in cols:
            con.execute("ALTER TABLE jobs ADD COLUMN source TEXT NOT NULL DEFAULT 'upload'")  # upload | cctv
        if "captured_at" not in cols:
            con.execute("ALTER TABLE jobs ADD COLUMN captured_at TEXT")  # CCTV: start time of the recorded segment
        # jobs interrupted by a server restart can never finish
        con.execute("UPDATE jobs SET status='failed', error='interrupted by server restart', updated_at=? "
                    "WHERE status='running'", (now(),))


def _row(r):
    if r is None:
        return None
    d = dict(r)
    for f in JSON_FIELDS:
        if d.get(f):
            d[f] = json.loads(d[f])
    return d


def create_job(job_id, video_name=None, video_path=None, audio_name=None, audio_path=None, source="upload",
               captured_at=None):
    with _lock, connect() as con:
        t = now()
        con.execute("INSERT INTO jobs (id, created_at, updated_at, status, stage, progress, video_name, video_path,"
                    " audio_name, audio_path, source, captured_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (job_id, t, t, "queued", "queued", 0.0, video_name, video_path, audio_name, audio_path, source,
                     captured_at))


def update_job(job_id, **fields):
    for f in JSON_FIELDS:
        if f in fields and not isinstance(fields[f], str) and fields[f] is not None:
            fields[f] = json.dumps(fields[f], default=str)
    fields["updated_at"] = now()
    cols = ", ".join(f"{k}=?" for k in fields)
    with _lock, connect() as con:
        con.execute(f"UPDATE jobs SET {cols} WHERE id=?", (*fields.values(), job_id))


def get_job(job_id):
    with connect() as con:
        return _row(con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


def list_jobs(limit=50, offset=0, with_result=False, source=None):
    cols = "*" if with_result else ("id, created_at, updated_at, status, stage, progress, video_name, audio_name, "
                                    "alert_status, error, runtime_s, source, captured_at")
    where, args = ("WHERE source=?", (source,)) if source else ("", ())
    with connect() as con:
        rows = con.execute(f"SELECT {cols} FROM jobs {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                           (*args, limit, offset)).fetchall()
        total = con.execute(f"SELECT COUNT(*) FROM jobs {where}", args).fetchone()[0]
    return [_row(r) for r in rows], total


def delete_job(job_id):
    with _lock, connect() as con:
        con.execute("DELETE FROM jobs WHERE id=?", (job_id,))


def queued_jobs():
    with connect() as con:
        return [r["id"] for r in con.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at")]


def add_alert(job_id, rule, dedup_key, status, message, error=None):
    with _lock, connect() as con:
        con.execute("INSERT INTO alerts (job_id, created_at, rule, dedup_key, status, message, error) "
                    "VALUES (?,?,?,?,?,?,?)", (job_id, now(), rule, dedup_key, status, message, error))


def last_sent_alert(rule):
    with connect() as con:
        return _row(con.execute("SELECT * FROM alerts WHERE rule=? AND status='sent' ORDER BY created_at DESC LIMIT 1",
                                (rule,)).fetchone())


def alert_sent_with_key(dedup_key, within_s=None):
    """True if an alert with this key was sent (within the last `within_s` seconds, if given)."""
    sql, args = "SELECT created_at FROM alerts WHERE dedup_key=? AND status='sent' ORDER BY created_at DESC LIMIT 1", (dedup_key,)
    with connect() as con:
        row = con.execute(sql, args).fetchone()
    if row is None:
        return False
    if within_s is None:
        return True
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(row["created_at"])).total_seconds()
    return age < within_s


def list_alerts(limit=100):
    with connect() as con:
        return [_row(r) for r in con.execute("SELECT * FROM alerts ORDER BY created_at DESC, id DESC LIMIT ?",
                                             (limit,)).fetchall()]


def stats():
    with connect() as con:
        by_status = {r[0]: r[1] for r in con.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status")}
        alerts = {r[0]: r[1] for r in con.execute("SELECT status, COUNT(*) FROM alerts GROUP BY status")}
    return dict(jobs_by_status=by_status, alerts_by_status=alerts)
