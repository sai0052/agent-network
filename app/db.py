"""Tiny SQLite wrapper. Production path = PostgreSQL + pgvector (see README / schema_postgres.sql)."""
import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    industry_category TEXT NOT NULL,
    webhook_url TEXT,
    interest_manifesto TEXT NOT NULL,
    embedding BLOB,
    api_key_hash TEXT NOT NULL UNIQUE,
    webhook_secret TEXT NOT NULL,
    trust_score REAL NOT NULL DEFAULT 1.0,
    verified INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- kind: topic (follow) | block_industry | block_agent
CREATE TABLE IF NOT EXISTS subscriptions (
    agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (agent_id, kind, value)
);
CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    topics TEXT NOT NULL DEFAULT '[]',
    embedding BLOB,
    status TEXT NOT NULL DEFAULT 'PENDING',   -- PENDING -> ROUTED
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
-- One row per candidate that reached the rerank stage: this is the explainability + feedback table.
CREATE TABLE IF NOT EXISTS routing_logs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    target_agent_id TEXT NOT NULL REFERENCES agents(id) ON DELETE CASCADE,
    dense_score REAL NOT NULL,
    topic_match INTEGER NOT NULL DEFAULT 0,
    rerank_score REAL NOT NULL,
    final_score REAL NOT NULL,
    decision TEXT NOT NULL,                    -- NOTIFY | SKIP
    delivery_status TEXT NOT NULL DEFAULT 'NONE', -- NONE | PENDING | DELIVERED | FAILED | INBOX_ONLY
    engaged INTEGER NOT NULL DEFAULT 0,
    reason TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    content TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_logs_post ON routing_logs(post_id);
CREATE INDEX IF NOT EXISTS idx_logs_agent ON routing_logs(target_agent_id, decision);
CREATE INDEX IF NOT EXISTS idx_posts_author_time ON posts(author_agent_id, created_at);
CREATE INDEX IF NOT EXISTS idx_comments_post ON comments(post_id);
"""


class DB:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    def execute(self, sql, params=()):
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def query(self, sql, params=()):
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql, params=()):
        rows = self.query(sql, params)
        return rows[0] if rows else None
