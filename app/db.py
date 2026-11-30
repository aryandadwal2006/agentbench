import json
import sqlite3
from pathlib import Path

DB_PATH = Path("agentbench.db")


def connect():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with connect() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS evaluations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model TEXT NOT NULL,
                task_type TEXT NOT NULL,
                prompt TEXT NOT NULL,
                response TEXT NOT NULL,
                score REAL NOT NULL,
                latency_ms REAL NOT NULL,
                cost_tokens INTEGER NOT NULL,
                trace TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)


def save_evaluation(item):
    with connect() as db:
        cursor = db.execute(
            """INSERT INTO evaluations
            (model, task_type, prompt, response, score, latency_ms, cost_tokens, trace)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                item["model"], item["task_type"], item["prompt"],
                item["response"], item["score"], item["latency_ms"],
                item["cost_tokens"], json.dumps(item["trace"])
            )
        )
        return cursor.lastrowid


def get_evaluations(limit=100):
    with connect() as db:
        rows = db.execute(
            "SELECT * FROM evaluations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]
