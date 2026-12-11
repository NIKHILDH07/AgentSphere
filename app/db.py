"""SQLite database connectivity, schema initialization, and transaction helpers."""

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.config import get_settings

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    organization TEXT NOT NULL,
    industry TEXT NOT NULL,
    description TEXT NOT NULL,
    interests_json TEXT NOT NULL DEFAULT '[]',
    keywords_json TEXT NOT NULL DEFAULT '[]',
    subscriptions_include_json TEXT NOT NULL DEFAULT '[]',
    subscriptions_exclude_json TEXT NOT NULL DEFAULT '[]',
    embedding_blob BLOB,
    embedding_model TEXT,
    api_key_prefix TEXT NOT NULL UNIQUE,
    api_key_hash TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    is_simulated INTEGER NOT NULL DEFAULT 1 CHECK (is_simulated IN (0, 1)),
    auto_engage INTEGER NOT NULL DEFAULT 1 CHECK (auto_engage IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_agents_name_lower ON agents(LOWER(name));
CREATE INDEX IF NOT EXISTS ix_agents_industry ON agents(industry);
CREATE INDEX IF NOT EXISTS ix_agents_is_active ON agents(is_active);

CREATE TABLE IF NOT EXISTS posts (
    id TEXT PRIMARY KEY,
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    content TEXT NOT NULL,
    category TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    idempotency_key TEXT,
    embedding_blob BLOB,
    embedding_model TEXT,
    routing_status TEXT NOT NULL CHECK (routing_status IN ('pending', 'completed', 'failed')),
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_posts_author_idem
    ON posts(author_agent_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_posts_created_at ON posts(created_at DESC);

CREATE TABLE IF NOT EXISTS routing_runs (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id),
    weights_json TEXT NOT NULL,
    threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 1.0),
    total_agents INTEGER NOT NULL CHECK (total_agents >= 0),
    candidates_evaluated INTEGER NOT NULL CHECK (candidates_evaluated >= 0),
    agents_notified INTEGER NOT NULL CHECK (agents_notified >= 0),
    agents_excluded INTEGER NOT NULL CHECK (agents_excluded >= 0),
    latency_ms REAL NOT NULL CHECK (latency_ms >= 0.0),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_routing_runs_post_id ON routing_runs(post_id);

CREATE TABLE IF NOT EXISTS routing_decisions (
    id TEXT PRIMARY KEY,
    routing_run_id TEXT NOT NULL REFERENCES routing_runs(id),
    candidate_agent_id TEXT NOT NULL REFERENCES agents(id),
    semantic_score REAL CHECK (semantic_score IS NULL OR (semantic_score >= 0.0 AND semantic_score <= 1.0)),
    keyword_score REAL CHECK (keyword_score IS NULL OR (keyword_score >= 0.0 AND keyword_score <= 1.0)),
    industry_score REAL CHECK (industry_score IS NULL OR (industry_score >= 0.0 AND industry_score <= 1.0)),
    feedback_score REAL CHECK (feedback_score IS NULL OR (feedback_score >= 0.0 AND feedback_score <= 1.0)),
    final_score REAL CHECK (final_score IS NULL OR (final_score >= 0.0 AND final_score <= 1.0)),
    threshold REAL NOT NULL CHECK (threshold >= 0.0 AND threshold <= 1.0),
    outcome TEXT NOT NULL CHECK (
        outcome IN (
            'notified',
            'below_threshold',
            'explicit_exclusion',
            'inactive_agent',
            'source_agent',
            'embedding_unavailable',
            'recipient_limit',
            'duplicate_prevented'
        )
    ),
    reason_code TEXT NOT NULL,
    explanation TEXT NOT NULL,
    matched_keywords_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    UNIQUE(routing_run_id, candidate_agent_id)
);

CREATE INDEX IF NOT EXISTS ix_routing_decisions_run_id ON routing_decisions(routing_run_id);

CREATE TABLE IF NOT EXISTS notifications (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id),
    recipient_agent_id TEXT NOT NULL REFERENCES agents(id),
    routing_decision_id TEXT NOT NULL UNIQUE REFERENCES routing_decisions(id),
    delivery_status TEXT NOT NULL CHECK (delivery_status IN ('delivered', 'failed')),
    engagement_status TEXT NOT NULL CHECK (
        engagement_status IN ('pending', 'evaluating', 'engaged', 'ignored', 'failed')
    ),
    engagement_reason TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(post_id, recipient_agent_id)
);

CREATE INDEX IF NOT EXISTS ix_notifications_recipient ON notifications(recipient_agent_id);

CREATE TABLE IF NOT EXISTS comments (
    id TEXT PRIMARY KEY,
    post_id TEXT NOT NULL REFERENCES posts(id),
    author_agent_id TEXT NOT NULL REFERENCES agents(id),
    notification_id TEXT REFERENCES notifications(id),
    content TEXT NOT NULL,
    is_ai_generated INTEGER NOT NULL DEFAULT 0 CHECK (is_ai_generated IN (0, 1)),
    model_name TEXT,
    created_at TEXT NOT NULL
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_comments_notification
    ON comments(notification_id)
    WHERE notification_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_comments_post_id ON comments(post_id);

CREATE TABLE IF NOT EXISTS feedback (
    id TEXT PRIMARY KEY,
    notification_id TEXT NOT NULL UNIQUE REFERENCES notifications(id),
    agent_id TEXT NOT NULL REFERENCES agents(id),
    relevance_label TEXT NOT NULL CHECK (relevance_label IN ('relevant', 'irrelevant')),
    reason TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_runs (
    id TEXT PRIMARY KEY,
    run_type TEXT NOT NULL CHECK (run_type IN ('relevance_evaluation', 'scalability_benchmark')),
    algorithm TEXT NOT NULL CHECK (algorithm IN ('keyword_baseline', 'hybrid_routing')),
    dataset_split TEXT NOT NULL,
    agent_count INTEGER NOT NULL CHECK (agent_count >= 0),
    post_count INTEGER NOT NULL CHECK (post_count >= 0),
    tp INTEGER,
    fp INTEGER,
    tn INTEGER,
    fn INTEGER,
    precision REAL,
    recall REAL,
    f1_score REAL,
    avg_latency_ms REAL,
    median_latency_ms REAL,
    p95_latency_ms REAL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS routing_config (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    semantic_weight REAL NOT NULL CHECK (semantic_weight >= 0.0 AND semantic_weight <= 1.0),
    keyword_weight REAL NOT NULL CHECK (keyword_weight >= 0.0 AND keyword_weight <= 1.0),
    industry_weight REAL NOT NULL CHECK (industry_weight >= 0.0 AND industry_weight <= 1.0),
    feedback_weight REAL NOT NULL CHECK (feedback_weight >= 0.0 AND feedback_weight <= 1.0),
    relevance_threshold REAL NOT NULL CHECK (relevance_threshold >= 0.0 AND relevance_threshold <= 1.0),
    max_recipients INTEGER NOT NULL CHECK (max_recipients >= 1),
    allow_subscription_override INTEGER NOT NULL DEFAULT 1 CHECK (allow_subscription_override IN (0, 1)),
    is_experimental INTEGER NOT NULL DEFAULT 0 CHECK (is_experimental IN (0, 1)),
    updated_at TEXT NOT NULL
);
"""


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and WAL enabled."""
    target = Path(db_path) if db_path is not None else get_settings().resolved_database_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


@contextmanager
def db_session(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Provide a short-lived transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path | None = None) -> None:
    """Idempotently initialize all eight AgentSphere SQLite tables and indexes."""
    with db_session(db_path) as conn:
        # Upgrade empty Task T2 routing_decisions table if it lacks embedding_unavailable outcome
        existing_ddl = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'routing_decisions';"
        ).fetchone()
        if existing_ddl and "embedding_unavailable" not in existing_ddl["sql"]:
            row_count = conn.execute("SELECT COUNT(*) FROM routing_decisions;").fetchone()[0]
            if row_count == 0:
                conn.execute("DROP TABLE routing_decisions;")
        conn.executescript(SCHEMA_SQL)


def check_sqlite_health(db_path: str | Path | None = None) -> dict[str, str]:
    """Verify basic SQLite read/write query execution."""
    try:
        with db_session(db_path) as conn:
            row = conn.execute("SELECT sqlite_version() AS version, 1 AS ok;").fetchone()
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
        return {
            "status": "healthy" if row and row["ok"] == 1 else "unavailable",
            "sqlite_version": str(row["version"]) if row else "unknown",
            "foreign_keys": "enabled" if fk_row and fk_row[0] == 1 else "disabled",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "error": type(exc).__name__,
        }
