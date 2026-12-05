"""SQLite persistence; credentials never enter the database or export schema."""
import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from .experiment import canonical, make_tasks, validate_config


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        with self.connect() as db:
            db.executescript('''
              PRAGMA journal_mode=WAL;
              CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, created TEXT, updated TEXT, status TEXT,
                config TEXT, tasks TEXT, error TEXT DEFAULT '', training TEXT
              );
              CREATE TABLE IF NOT EXISTS decisions (
                experiment_id TEXT, decision_id TEXT, payload TEXT,
                PRIMARY KEY (experiment_id, decision_id)
              );
              CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, experiment_id TEXT,
                decision_id TEXT, payload TEXT
              );
            ''')
            db.execute("UPDATE experiments SET status='paused', error='Server restarted. Saved decisions are intact; resume when ready.' WHERE status IN ('running','pausing')")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, data, simulation=False):
        config = validate_config(data, simulation=simulation)
        ident = uuid.uuid4().hex[:12]
        stamp = now()
        tasks = make_tasks(config)
        with self.lock, self.connect() as db:
            db.execute("INSERT INTO experiments(id,created,updated,status,config,tasks) VALUES(?,?,?,?,?,?)", (ident, stamp, stamp, "ready", canonical(config), canonical(tasks)))
        return self.get(ident)

    def get(self, ident):
        with self.connect() as db:
            row = db.execute("SELECT * FROM experiments WHERE id=?", (ident,)).fetchone()
            if row is None:
                raise KeyError("Experiment not found.")
            result = dict(row)
            for field in ("config", "tasks", "training"):
                result[field] = json.loads(result[field]) if result[field] else None
            result["decisions"] = [json.loads(r[0]) for r in db.execute("SELECT payload FROM decisions WHERE experiment_id=? ORDER BY rowid", (ident,))]
            result["attempts"] = [json.loads(r[0]) for r in db.execute("SELECT payload FROM attempts WHERE experiment_id=? ORDER BY id", (ident,))]
        return result

    def list(self):
        with self.connect() as db:
            rows = db.execute("SELECT id,created,updated,status,config,error FROM experiments ORDER BY created DESC").fetchall()
            counts = dict(db.execute("SELECT experiment_id,COUNT(*) FROM decisions GROUP BY experiment_id"))
        return [{**dict(row), "config": json.loads(row["config"]), "completed": counts.get(row["id"], 0)} for row in rows]

    def status(self, ident, status, error=""):
        with self.lock, self.connect() as db:
            db.execute("UPDATE experiments SET status=?,error=?,updated=? WHERE id=?", (status, error[:1500], now(), ident))

    def record(self, ident, payload, valid=True):
        with self.lock, self.connect() as db:
            if valid:
                # Decisions are immutable, including after a page refresh/resubmission.
                cursor = db.execute("INSERT OR IGNORE INTO decisions VALUES(?,?,?)", (ident, payload["decision_id"], canonical(payload)))
                if cursor.rowcount == 0:
                    raise ValueError("That decision is already saved. Refresh the queue to continue.")
            db.execute("INSERT INTO attempts(experiment_id,decision_id,payload) VALUES(?,?,?)", (ident, payload["decision_id"], canonical(payload)))
            db.execute("UPDATE experiments SET updated=?,training=NULL WHERE id=?", (now(), ident))

    def save_training(self, ident, result):
        with self.lock, self.connect() as db:
            db.execute("UPDATE experiments SET training=?,updated=? WHERE id=?", (canonical(result), now(), ident))
