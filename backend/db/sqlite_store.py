import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional


class SQLiteStore:
    """Lightweight SQLite store for voice/text command history and JSON outputs."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or Path(__file__).resolve().parents[2] / "peaches_history.db"
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS commands (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    input_mode TEXT NOT NULL DEFAULT 'text',
                    raw_text TEXT NOT NULL,
                    wake_word TEXT,
                    bucket TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'normal',
                    response_json TEXT NOT NULL,
                    total_ms REAL NOT NULL DEFAULT 0.0
                )
                """
            )
            conn.commit()

    def save_command(self, response_dict: Dict[str, Any], input_mode: str = "text") -> int:
        timings = response_dict.get("timings_ms", {})
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO commands (
                    timestamp, input_mode, raw_text, wake_word,
                    bucket, confidence, priority, response_json, total_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response_dict.get("timestamp", ""),
                    input_mode,
                    response_dict.get("raw_text", ""),
                    response_dict.get("wake_word"),
                    response_dict.get("bucket", "general_unclear"),
                    float(response_dict.get("confidence", 0.0)),
                    response_dict.get("priority", "normal"),
                    json.dumps(response_dict),
                    float(timings.get("total", 0.0)),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_history(self, limit: int = 50, bucket: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT id, input_mode, response_json FROM commands"
        params: List[Any] = []
        if bucket:
            query += " WHERE bucket = ?"
            params.append(bucket)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            data = json.loads(row["response_json"])
            data["id"] = row["id"]
            data["input_mode"] = row["input_mode"]
            results.append(data)
        return results
