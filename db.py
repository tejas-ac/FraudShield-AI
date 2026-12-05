import sqlite3
from datetime import datetime

DB_NAME = "fraudshield.db"

def get_connection():
    return sqlite3.connect(DB_NAME)

def init_db():
    
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            amount REAL,
            actual_label INTEGER,
            score REAL,
            decision TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_transaction(amount, actual_label, score, decision):
    conn = get_connection()
    conn.execute(
        "INSERT INTO transactions (amount, actual_label, score, decision, created_at) VALUES (?, ?, ?, ?, ?)",
        (amount, actual_label, score, decision, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()

def get_history(limit=50):
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, amount, actual_label, score, decision, created_at FROM transactions ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return rows
def init_cases():
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cases (
            transaction_id INTEGER PRIMARY KEY,
            status TEXT,
            notes TEXT,
            updated_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def get_review_cases():
    conn = get_connection()
    rows = conn.execute("""
        SELECT t.id, t.amount, t.score,
               COALESCE(c.status, 'Open'),
               COALESCE(c.notes, ''),
               COALESCE(c.updated_at, '')
        FROM transactions t
        LEFT JOIN cases c ON c.transaction_id = t.id
        WHERE t.decision = 'Needs Review'
        ORDER BY t.id DESC
    """).fetchall()
    conn.close()
    return rows

def update_case(transaction_id, status, notes):
    conn = get_connection()
    conn.execute(
        "INSERT OR REPLACE INTO cases (transaction_id, status, notes, updated_at) VALUES (?, ?, ?, ?)",
        (transaction_id, status, notes, datetime.now().isoformat(timespec="seconds")),
    )
    conn.commit()
    conn.close()