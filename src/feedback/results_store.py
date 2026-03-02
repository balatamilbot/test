"""
SQLite-based results store for classification outputs and corrections.
Lightweight — upgradeable to PostgreSQL when volume demands it.
"""
import sqlite3
import json
import time
from pathlib import Path
from datetime import datetime
from loguru import logger
from src.utils.config import config

DB_PATH = config.DATA_DIR / "results.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.executescript("""
        CREATE TABLE IF NOT EXISTS classifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_path TEXT NOT NULL,
            video_name TEXT NOT NULL,
            tag TEXT NOT NULL,
            confidence REAL NOT NULL,
            reasoning TEXT,
            policy_evidence TEXT,
            failed_conditions TEXT,
            safety_flag INTEGER DEFAULT 0,
            safety_details TEXT,
            policy_version INTEGER,
            stage3_model TEXT,
            status TEXT DEFAULT 'auto_approved',
            reviewer_tag TEXT,
            reviewer_note TEXT,
            reviewed_at TEXT,
            descriptor_json TEXT,
            retrieval_json TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        
        CREATE TABLE IF NOT EXISTS corrections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            classification_id INTEGER REFERENCES classifications(id),
            original_tag TEXT,
            corrected_tag TEXT,
            reviewer_note TEXT,
            descriptor_summary TEXT,
            created_at TEXT DEFAULT (datetime('now'))
        );
        
        CREATE INDEX IF NOT EXISTS idx_status ON classifications(status);
        CREATE INDEX IF NOT EXISTS idx_tag ON classifications(tag);
        CREATE INDEX IF NOT EXISTS idx_video ON classifications(video_name);
    """)
    conn.commit()
    conn.close()


def save_result(
    video_path: str,
    descriptor: dict,
    retrieval: dict,
    classification: dict
) -> int:
    """Save a classification result. Returns the row id."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    confidence = classification.get("confidence", 0.0)
    safety_flag = classification.get("safety_flag", False)

    # Determine status
    if safety_flag:
        status = "hitl_safety"
    elif confidence >= config.CONFIDENCE_AUTO_APPROVE:
        status = "auto_approved"
    elif confidence >= config.CONFIDENCE_HIGH_PRIORITY:
        status = "hitl_normal"
    else:
        status = "hitl_high_priority"

    c.execute("""
        INSERT INTO classifications
        (video_path, video_name, tag, confidence, reasoning, policy_evidence,
         failed_conditions, safety_flag, safety_details, policy_version,
         stage3_model, status, descriptor_json, retrieval_json)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        video_path,
        Path(video_path).name,
        classification.get("tag", "out_of_scope"),
        confidence,
        classification.get("reasoning", ""),
        json.dumps(classification.get("policy_evidence", [])),
        json.dumps(classification.get("failed_conditions", [])),
        1 if safety_flag else 0,
        classification.get("safety_details"),
        retrieval.get("candidate_policies", [{}])[0].get("policy_version", 1) if retrieval.get("candidate_policies") else 1,
        classification.get("stage3_model", ""),
        status,
        json.dumps(descriptor),
        json.dumps(retrieval)
    ))
    row_id = c.lastrowid
    conn.commit()
    conn.close()
    logger.info(f"Saved result id={row_id} tag={classification.get('tag')} status={status}")
    return row_id


def get_hitl_queue() -> list[dict]:
    """Get all items pending human review."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("""
        SELECT * FROM classifications
        WHERE status IN ('hitl_normal', 'hitl_high_priority', 'hitl_safety')
        ORDER BY
            CASE status WHEN 'hitl_safety' THEN 0 WHEN 'hitl_high_priority' THEN 1 ELSE 2 END,
            confidence ASC
    """)
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


def apply_correction(classification_id: int, corrected_tag: str, reviewer_note: str = ""):
    """Apply a human correction to a classification."""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Get original
    c.execute("SELECT tag, descriptor_json FROM classifications WHERE id=?", (classification_id,))
    row = c.fetchone()
    if not row:
        conn.close()
        return

    original_tag, descriptor_json = row
    descriptor = json.loads(descriptor_json) if descriptor_json else {}
    summary = descriptor.get("transcript_summary") or descriptor.get("inferred_intent", "")

    # Update classification
    c.execute("""
        UPDATE classifications
        SET reviewer_tag=?, reviewer_note=?, reviewed_at=datetime('now'), status='reviewed'
        WHERE id=?
    """, (corrected_tag, reviewer_note, classification_id))

    # Log correction
    c.execute("""
        INSERT INTO corrections (classification_id, original_tag, corrected_tag, reviewer_note, descriptor_summary)
        VALUES (?, ?, ?, ?, ?)
    """, (classification_id, original_tag, corrected_tag, reviewer_note, summary))

    conn.commit()
    conn.close()
    logger.info(f"Correction saved: id={classification_id} {original_tag} → {corrected_tag}")


def get_all_results() -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM classifications ORDER BY created_at DESC")
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows


init_db()
