import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

DATA_DIR = Path(
    os.getenv(
        "ORYNTH_DATA_DIR",
        str(Path(__file__).resolve().parent),
    )
)

DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "conversations.db"
def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New conversation',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_path TEXT NOT NULL,
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )""")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversation_documents (
                conversation_id TEXT NOT NULL,
                document_id TEXT NOT NULL,
                PRIMARY KEY (conversation_id, document_id),
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
                    ON DELETE CASCADE,
                FOREIGN KEY (document_id)
                    REFERENCES documents(id)
                    ON DELETE CASCADE
            )""")

def create_conversation(conversation_id):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO conversations (id, title, created_at, updated_at)
            VALUES (?, ?, ?, ?)
        """, (conversation_id, "New conversation", now, now))

def save_message(conversation_id, role, content):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO messages
                (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
        """, (conversation_id, role, content, now))
        conn.execute("""
            UPDATE conversations
            SET updated_at = ?
            WHERE id = ?
        """, (now, conversation_id))
        if role == "user":
            title = content.strip().replace("\n", " ")[:55]
            conn.execute("""
                UPDATE conversations
                SET title = ?
                WHERE id = ? AND title = 'New conversation'
            """, (title, conversation_id))

def list_conversations():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC
        """).fetchall()
        return [dict(row) for row in rows]

def get_conversation(conversation_id):
    with get_connection() as conn:
        conversation = conn.execute("""
            SELECT id, title, created_at, updated_at
            FROM conversations
            WHERE id = ?
        """, (conversation_id,)).fetchone()
        if conversation is None:
            return None
        messages = conn.execute("""
            SELECT id, role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
        """, (conversation_id,)).fetchall()
        result = dict(conversation)
        result["messages"] = [dict(row) for row in messages]
        return result

def delete_conversation(conversation_id):
    with get_connection() as conn:
        cursor = conn.execute("""
            DELETE FROM conversations
            WHERE id = ?
        """, (conversation_id,))
        return cursor.rowcount > 0

def register_document(document_id, filename,
    file_path, page_count, chunk_count):
    now = datetime.now(timezone.utc).isoformat()
    with get_connection() as conn:
        conn.execute("""
            INSERT OR REPLACE INTO documents (
                id,
                filename,
                file_path,
                page_count,
                chunk_count,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)""", 
            (document_id, filename, file_path,
                page_count, chunk_count, now,)
        )

def attach_document_to_conversation(conversation_id, document_id):
    with get_connection() as conn:
        conversation_exists = conn.execute("""
            SELECT id FROM conversations WHERE id = ?
        """, (conversation_id,)).fetchone()

        document_exists = conn.execute("""
            SELECT id FROM documents WHERE id = ?
        """, (document_id,)).fetchone()

        if not conversation_exists:
            raise ValueError("Conversation not found.")

        if not document_exists:
            raise ValueError("Document not found.")

        conn.execute("""
            INSERT OR IGNORE INTO conversation_documents (
                conversation_id,
                document_id
            )
            VALUES (?, ?)
        """, (conversation_id, document_id))

def list_documents():
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT id, filename, file_path, page_count,
                   chunk_count, created_at
            FROM documents
            ORDER BY created_at DESC
        """).fetchall()
        return [dict(row) for row in rows]

def get_conversation_documents(conversation_id):
    with get_connection() as conn:
        rows = conn.execute("""
            SELECT d.id, d.filename, d.file_path,
                   d.page_count, d.chunk_count, d.created_at
            FROM documents d
            JOIN conversation_documents cd
                ON cd.document_id = d.id
            WHERE cd.conversation_id = ?
            ORDER BY d.created_at ASC
        """, (conversation_id,)).fetchall()
        return [dict(row) for row in rows]