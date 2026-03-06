# DRISHTI Conversation Store
# Saves every conversation for self-improvement / periodic fine-tuning
# Runs in-memory during session, writes to JSON file for persistence

import json
import os
import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = os.getenv("DRISHTI_DB", "/tmp/drishti_conversations.db")


def init_db():
    """Create the conversations table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            user_message TEXT,
            assistant_message TEXT,
            model_used TEXT,
            model_type TEXT,
            rating INTEGER DEFAULT NULL,
            timestamp TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_turn(session_id: str, user_message: str, assistant_message: str,
              model_used: str, model_type: str):
    """Save one conversation turn to the database."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO conversations (session_id, user_message, assistant_message, model_used, model_type, timestamp) VALUES (?,?,?,?,?,?)",
        (session_id, user_message, assistant_message, model_used, model_type, datetime.utcnow().isoformat())
    )
    conn.commit()
    conn.close()


def rate_turn(turn_id: int, rating: int):
    """User rates a response (1=bad, 2=ok, 3=good). Used for DPO fine-tuning."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE conversations SET rating=? WHERE id=?", (rating, turn_id))
    conn.commit()
    conn.close()


def export_for_finetuning(output_path: str = "/tmp/drishti_training_data.jsonl",
                          min_rating: int = 2):
    """
    Export conversations as JSONL for fine-tuning.
    Format: {"instruction": "...", "response": "..."}
    Only exports turns rated >= min_rating (or unrated turns with long responses).
    """
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT user_message, assistant_message, model_used, rating
        FROM conversations
        WHERE rating >= ? OR (rating IS NULL AND length(assistant_message) > 200)
        ORDER BY timestamp DESC
        LIMIT 10000
    """, (min_rating,)).fetchall()
    conn.close()

    with open(output_path, "w", encoding="utf-8") as f:
        for user_msg, asst_msg, model, rating in rows:
            record = {
                "instruction": user_msg,
                "response": asst_msg,
                "model_source": model,
                "quality": rating or "unrated"
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(rows)} conversations to {output_path}")
    return output_path


def get_stats() -> dict:
    """Get conversation statistics."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    total = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
    by_model = conn.execute(
        "SELECT model_type, COUNT(*) FROM conversations GROUP BY model_type"
    ).fetchall()
    rated = conn.execute(
        "SELECT COUNT(*) FROM conversations WHERE rating IS NOT NULL"
    ).fetchone()[0]
    conn.close()
    return {
        "total_conversations": total,
        "rated_conversations": rated,
        "by_model": dict(by_model),
    }
