import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

DB_PATH = Path(os.getenv("AGENTBENCH_DB_PATH", "agentbench.db"))


def connect():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def initialize():
    with closing(connect()) as db:
        with db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    score REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    cost_tokens INTEGER NOT NULL DEFAULT 0,
                    generated_tokens INTEGER NOT NULL DEFAULT 0,
                    benchmark_id TEXT,
                    failure_category TEXT,
                    trace TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(evaluations)")}
            if "generated_tokens" not in columns:
                db.execute("ALTER TABLE evaluations ADD COLUMN generated_tokens INTEGER NOT NULL DEFAULT 0")
                if "cost_tokens" in columns:
                    db.execute("UPDATE evaluations SET generated_tokens = cost_tokens")
            if "benchmark_id" not in columns:
                db.execute("ALTER TABLE evaluations ADD COLUMN benchmark_id TEXT")
            if "failure_category" not in columns:
                db.execute("ALTER TABLE evaluations ADD COLUMN failure_category TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS idx_evaluations_benchmark ON evaluations(benchmark_id)")
            db.execute("CREATE INDEX IF NOT EXISTS idx_evaluations_task ON evaluations(task_type)")


def save_evaluation(item):
    with closing(connect()) as db:
        with db:
            cursor = db.execute(
                """INSERT INTO evaluations
                (model, task_type, prompt, response, score, latency_ms, cost_tokens,
                 generated_tokens, benchmark_id, failure_category, trace)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["model"],
                    item["task_type"],
                    item["prompt"],
                    item["response"],
                    item["score"],
                    item["latency_ms"],
                    item["generated_tokens"],
                    item["generated_tokens"],
                    item["benchmark_id"],
                    item["failure_category"],
                    json.dumps(item["trace"])
                )
            )
            return cursor.lastrowid


def get_evaluations(limit=100, benchmark_id=None):
    with closing(connect()) as db:
        if benchmark_id:
            rows = db.execute(
                "SELECT * FROM evaluations WHERE benchmark_id = ? ORDER BY id DESC LIMIT ?",
                (benchmark_id, limit)
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM evaluations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
    records = [dict(row) for row in rows]
    for record in records:
        record["trace"] = json.loads(record["trace"])
    return records
