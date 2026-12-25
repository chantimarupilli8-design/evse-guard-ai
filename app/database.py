"""SQLite database storage module matching Report Module 6 (Database Storage)."""

import json
import sqlite3
from datetime import datetime
from typing import Optional

from app.config import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS detection_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                total_records INTEGER NOT NULL,
                normal_count INTEGER NOT NULL DEFAULT 0,
                dos_count INTEGER NOT NULL DEFAULT 0,
                tampering_count INTEGER NOT NULL DEFAULT 0,
                unauth_count INTEGER NOT NULL DEFAULT 0,
                malware_count INTEGER NOT NULL DEFAULT 0,
                avg_confidence REAL NOT NULL DEFAULT 0.0,
                accuracy REAL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER,
                timestamp TEXT NOT NULL,
                source_type TEXT NOT NULL,
                flow_duration REAL,
                protocol_code INTEGER,
                source_port INTEGER,
                dest_port INTEGER,
                packet_count INTEGER,
                byte_count INTEGER,
                avg_packet_size REAL,
                failed_auth_count INTEGER,
                data_change_flag INTEGER,
                predicted_class INTEGER NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                status TEXT NOT NULL,
                severity TEXT NOT NULL,
                probabilities_json TEXT,
                true_class INTEGER,
                FOREIGN KEY (batch_id) REFERENCES detection_batches(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_detections_class ON detections(predicted_class);
            CREATE INDEX IF NOT EXISTS idx_detections_batch ON detections(batch_id);
            CREATE INDEX IF NOT EXISTS idx_detections_status ON detections(status);
            """
        )
        conn.commit()
    finally:
        conn.close()


def save_batch_results(
    batch_name: str,
    source_type: str,
    results: list[dict],
    batch_accuracy: Optional[float] = None,
) -> int:
    """Save a batch of classification predictions and individual records into SQLite."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    counts = [0, 0, 0, 0, 0]
    conf_sum = 0.0
    for r in results:
        counts[r["predicted_class"]] += 1
        conf_sum += r["confidence"]
    avg_conf = round(conf_sum / max(len(results), 1), 2)

    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO detection_batches (
                batch_name, source_type, total_records,
                normal_count, dos_count, tampering_count, unauth_count, malware_count,
                avg_confidence, accuracy, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_name,
                source_type,
                len(results),
                counts[0],
                counts[1],
                counts[2],
                counts[3],
                counts[4],
                avg_conf,
                batch_accuracy,
                now,
            ),
        )
        batch_id = cur.lastrowid

        rows_to_insert = []
        for r in results:
            f = r["features"]
            probs_json = json.dumps(r.get("prob_array", []))
            rows_to_insert.append((
                batch_id,
                now,
                source_type,
                f.get("flow_duration"),
                f.get("protocol_code"),
                f.get("source_port"),
                f.get("dest_port"),
                f.get("packet_count"),
                f.get("byte_count"),
                f.get("avg_packet_size"),
                f.get("failed_auth_count"),
                f.get("data_change_flag"),
                r["predicted_class"],
                r["predicted_label"],
                r["confidence"],
                r["status"],
                r["severity"],
                probs_json,
                r.get("true_class"),
            ))

        conn.executemany(
            """
            INSERT INTO detections (
                batch_id, timestamp, source_type,
                flow_duration, protocol_code, source_port, dest_port,
                packet_count, byte_count, avg_packet_size, failed_auth_count, data_change_flag,
                predicted_class, predicted_label, confidence, status, severity,
                probabilities_json, true_class
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
        return int(batch_id)
    finally:
        conn.close()


def get_dashboard_summary() -> dict:
    """Return aggregate KPIs, class counts, recent batches, and recent records."""
    conn = get_connection()
    try:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        counts = [0, 0, 0, 0, 0]
        for row in conn.execute("SELECT predicted_class, COUNT(*) as cnt FROM detections GROUP BY predicted_class"):
            if 0 <= row["predicted_class"] < 5:
                counts[row["predicted_class"]] = row["cnt"]

        attacks_total = sum(counts[1:])
        avg_conf_row = conn.execute("SELECT AVG(confidence) FROM detections").fetchone()[0]
        avg_conf = round(float(avg_conf_row), 2) if avg_conf_row is not None else 0.0
        batches_count = conn.execute("SELECT COUNT(*) FROM detection_batches").fetchone()[0]

        recent_batches = [
            dict(r) for r in conn.execute(
                "SELECT * FROM detection_batches ORDER BY id DESC LIMIT 6"
            ).fetchall()
        ]

        recent_records = []
        for r in conn.execute("SELECT * FROM detections ORDER BY id DESC LIMIT 12").fetchall():
            d = dict(r)
            d["probabilities"] = json.loads(d["probabilities_json"]) if d["probabilities_json"] else []
            recent_records.append(d)

        return {
            "total_records": total,
            "normal_count": counts[0],
            "dos_count": counts[1],
            "tampering_count": counts[2],
            "unauth_count": counts[3],
            "malware_count": counts[4],
            "attacks_total": attacks_total,
            "threat_rate": round((attacks_total / total * 100.0) if total > 0 else 0.0, 2),
            "avg_confidence": avg_conf,
            "batches_count": batches_count,
            "class_counts": counts,
            "recent_batches": recent_batches,
            "recent_records": recent_records,
        }
    finally:
        conn.close()


def query_history(
    class_filter: Optional[int] = None,
    status_filter: Optional[str] = None,
    batch_id: Optional[int] = None,
    search: Optional[str] = None,
    limit: int = 200,
    offset: int = 0,
) -> dict:
    """Query persistent detection records from SQLite with optional filters."""
    clauses = []
    params = []

    if class_filter is not None and 0 <= class_filter <= 4:
        clauses.append("predicted_class = ?")
        params.append(class_filter)
    if status_filter in {"Safe", "Attack"}:
        clauses.append("status = ?")
        params.append(status_filter)
    if batch_id is not None:
        clauses.append("batch_id = ?")
        params.append(batch_id)
    if search:
        clauses.append("(predicted_label LIKE ? OR source_type LIKE ? OR timestamp LIKE ?)")
        like = f"%{search}%"
        params.extend([like, like, like])

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    conn = get_connection()
    try:
        total = conn.execute(f"SELECT COUNT(*) FROM detections {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM detections {where_sql} ORDER BY id DESC LIMIT ? OFFSET ?",
            params + [limit, offset],
        ).fetchall()

        items = []
        for r in rows:
            d = dict(r)
            d["probabilities"] = json.loads(d["probabilities_json"]) if d["probabilities_json"] else []
            items.append(d)

        batches = [
            dict(b) for b in conn.execute("SELECT id, batch_name, total_records, created_at FROM detection_batches ORDER BY id DESC LIMIT 30").fetchall()
        ]
        return {"total": total, "items": items, "batches": batches}
    finally:
        conn.close()


def clear_history(batch_id: Optional[int] = None) -> int:
    conn = get_connection()
    try:
        if batch_id is not None:
            cur = conn.execute("DELETE FROM detections WHERE batch_id = ?", (batch_id,))
            conn.execute("DELETE FROM detection_batches WHERE id = ?", (batch_id,))
            deleted = cur.rowcount
        else:
            cur = conn.execute("DELETE FROM detections")
            conn.execute("DELETE FROM detection_batches")
            deleted = cur.rowcount
        conn.commit()
        return int(deleted)
    finally:
        conn.close()
