# DRISHTI Conversation Store
# Saves every conversation for self-improvement / periodic fine-tuning
# Runs in-memory during session, writes to JSON file for persistence

import json
import os
import sqlite3
import re
from datetime import datetime
from pathlib import Path

DB_PATH = os.getenv("DRISHTI_DB", "/tmp/drishti_conversations.db")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")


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


def _normalize_snippet(text: str, max_len: int = 220) -> str:
    """Normalize whitespace and clip to a compact preview."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def get_recent_turns(session_id: str, limit: int = 12) -> list[dict]:
    """Return recent turns for a session in chronological order."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT id, user_message, assistant_message, model_used, model_type, rating, timestamp
        FROM conversations
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (session_id, limit),
    ).fetchall()
    conn.close()

    rows = list(reversed(rows))
    return [
        {
            "id": row[0],
            "user_message": row[1],
            "assistant_message": row[2],
            "model_used": row[3],
            "model_type": row[4],
            "rating": row[5],
            "timestamp": row[6],
        }
        for row in rows
    ]


def build_context_memory(
    session_id: str,
    query: str,
    *,
    max_chars: int = 2600,
    recent_turns: int = 4,
    candidate_window: int = 80,
    max_relevant_items: int = 4,
) -> str:
    """
    Build compact, relevance-aware session memory text for prompt injection.

    Strategy:
    - include a tiny recap of the most recent turns for continuity
    - retrieve older turns by lexical overlap + rating + recency
    - keep output tightly bounded so context remains efficient
    """
    init_db()
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        """
        SELECT id, user_message, assistant_message, rating
        FROM conversations
        WHERE session_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (session_id, candidate_window),
    ).fetchall()
    conn.close()

    if not rows:
        return ""

    recent_rows_desc = rows[: max(0, recent_turns)]
    older_rows_desc = rows[max(0, recent_turns):]

    lines: list[str] = []

    if recent_rows_desc:
        lines.append("Recent session recap:")
        for row in reversed(recent_rows_desc):
            user_text = _normalize_snippet(row[1], 180)
            assistant_text = _normalize_snippet(row[2], 220)
            if user_text:
                lines.append(f"- User: {user_text}")
            if assistant_text:
                lines.append(f"  Assistant: {assistant_text}")

    query_tokens = _tokenize(query)
    scored: list[tuple[float, tuple]] = []

    for idx, row in enumerate(older_rows_desc):
        user_text = row[1] or ""
        assistant_text = row[2] or ""
        rating = row[3]

        corpus_tokens = _tokenize(user_text + " " + assistant_text)
        if query_tokens:
            overlap = len(query_tokens & corpus_tokens) / max(1, len(query_tokens))
        else:
            overlap = 0.0

        rating_boost = 0.0
        if rating == 3:
            rating_boost = 0.35
        elif rating == 2:
            rating_boost = 0.12
        elif rating == 1:
            rating_boost = -0.2

        recency_boost = max(0.0, 1.0 - (idx / max(1, len(older_rows_desc)))) * 0.12
        score = overlap * 1.3 + rating_boost + recency_boost

        # Keep only meaningfully relevant candidates.
        if score >= 0.10:
            scored.append((score, row))

    scored.sort(key=lambda item: item[0], reverse=True)
    top = scored[: max(0, max_relevant_items)]

    if top:
        lines.append("Older relevant memories:")
        for i, (_, row) in enumerate(top, start=1):
            rating = row[3]
            rating_tag = f" (rating {rating}/3)" if rating is not None else ""
            lines.append(f"- Memory {i}{rating_tag}:")
            lines.append(f"  user: {_normalize_snippet(row[1], 170)}")
            lines.append(f"  assistant: {_normalize_snippet(row[2], 220)}")

    context = "\n".join(lines).strip()
    if len(context) <= max_chars:
        return context
    return context[: max_chars - 3].rstrip() + "..."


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
