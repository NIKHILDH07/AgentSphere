"""Tests for Task T2: SQLite schema, Bearer API-key auth, agent APIs, and demo seeding."""

import json
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.auth import hash_api_key
from app.config import get_settings
from app.db import db_session, init_db
from scripts.seed_demo import SIMULATED_AGENTS, seed_demo_agents

EXPECTED_TABLES = {
    "agents",
    "posts",
    "routing_runs",
    "routing_decisions",
    "notifications",
    "comments",
    "feedback",
    "evaluation_runs",
}


def _sample_agent_payload(name: str = "TestLogistics") -> dict:
    return {
        "name": name,
        "organization": f"{name} Corp",
        "industry": "Logistics",
        "description": "Simulated logistics agent tracking parcel delivery partnerships.",
        "interests": ["Last-mile delivery", "Supply chain", "Merchant partnerships"],
        "keywords": ["delivery", "shipping", "fleet"],
        "subscriptions_include": ["Last-mile delivery"],
        "subscriptions_exclude": ["Crypto mining"],
        "is_simulated": True,
        "auto_engage": True,
    }


def test_schema_initialization_and_idempotency(tmp_path: Path) -> None:
    db_file = tmp_path / "schema_test.db"
    init_db(db_file)
    init_db(db_file)  # Repeated call must stay idempotent

    with db_session(db_file) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%';"
        ).fetchall()
    table_names = {row["name"] for row in rows}
    assert EXPECTED_TABLES.issubset(table_names)


def test_foreign_key_enforcement(temp_db_path: Path) -> None:
    with pytest.raises(sqlite3.IntegrityError):
        with db_session(temp_db_path) as conn:
            conn.execute(
                """
                INSERT INTO posts (id, author_agent_id, content, routing_status, created_at)
                VALUES ('post-1', 'nonexistent-agent', 'Hello', 'pending', '2026-12-11T00:00:00Z');
                """
            )


def test_agent_registration_hashed_key_and_listing(
    client: TestClient, temp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from app import main as app_main

    fake_vec = np.ones(384, dtype=np.float32) / np.sqrt(384.0)
    monkeypatch.setattr(app_main, "embed_text", lambda *args, **kwargs: (fake_vec, 1.0))

    resp = client.post("/api/v1/agents", json=_sample_agent_payload("AcmePay"))
    assert resp.status_code == 201
    body = resp.json()["data"]
    agent = body["agent"]
    raw_key = body["api_key"]

    assert raw_key.startswith("as_")
    assert agent["name"] == "AcmePay"
    assert agent["is_active"] is True
    assert agent["is_simulated"] is True
    assert agent["has_embedding"] is True
    assert agent["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"

    # Verify only hash is persisted in SQLite (no plaintext key)
    with db_session(temp_db_path) as conn:
        row = conn.execute(
            "SELECT api_key_prefix, api_key_hash FROM agents WHERE id = ?;",
            (agent["id"],),
        ).fetchone()
    assert row is not None
    assert row["api_key_hash"] == hash_api_key(raw_key)
    assert raw_key not in row["api_key_hash"]
    assert raw_key not in row["api_key_prefix"]

    # Listing & detail endpoints must never expose credentials
    listed = client.get("/api/v1/agents")
    assert listed.status_code == 200
    items = listed.json()["data"]
    assert len(items) == 1
    assert "api_key" not in items[0]
    assert "api_key_hash" not in items[0]

    detail = client.get(f"/api/v1/agents/{agent['id']}")
    assert detail.status_code == 200
    assert detail.json()["data"]["stats"]["posts_published"] == 0


def test_invalid_registration_and_duplicate_prevention(client: TestClient) -> None:
    bad_blank = _sample_agent_payload("Blank")
    bad_blank["name"] = "   "
    assert client.post("/api/v1/agents", json=bad_blank).status_code == 422

    bad_overlap = _sample_agent_payload("Overlap")
    bad_overlap["subscriptions_include"] = ["Retail"]
    bad_overlap["subscriptions_exclude"] = ["retail"]
    assert client.post("/api/v1/agents", json=bad_overlap).status_code == 422

    bad_extra = _sample_agent_payload("Extra")
    bad_extra["unexpected_field"] = "nope"
    assert client.post("/api/v1/agents", json=bad_extra).status_code == 422

    bad_too_many = _sample_agent_payload("ManyInterests")
    bad_too_many["interests"] = [f"topic-{i}" for i in range(31)]
    assert client.post("/api/v1/agents", json=bad_too_many).status_code == 422

    # Duplicate agent name prevention
    first = client.post("/api/v1/agents", json=_sample_agent_payload("UniqueAgent"))
    assert first.status_code == 201
    dup = client.post("/api/v1/agents", json=_sample_agent_payload("uniqueagent"))
    assert dup.status_code == 409
    assert dup.json()["error"]["code"] == "DUPLICATE_AGENT"


def test_operator_key_protects_registration_when_configured(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPERATOR_API_KEY", "test-operator-secret")
    get_settings.cache_clear()

    unauth = client.post("/api/v1/agents", json=_sample_agent_payload("Guarded1"))
    assert unauth.status_code == 401

    wrong = client.post(
        "/api/v1/agents",
        json=_sample_agent_payload("Guarded1"),
        headers={"X-Operator-Key": "wrong-secret"},
    )
    assert wrong.status_code == 401

    ok = client.post(
        "/api/v1/agents",
        json=_sample_agent_payload("Guarded1"),
        headers={"X-Operator-Key": "test-operator-secret"},
    )
    assert ok.status_code == 201


def test_authentication_ownership_and_inactive_rejection(client: TestClient) -> None:
    r1 = client.post("/api/v1/agents", json=_sample_agent_payload("AgentOne")).json()["data"]
    r2 = client.post("/api/v1/agents", json=_sample_agent_payload("AgentTwo")).json()["data"]
    key1, id1 = r1["api_key"], r1["agent"]["id"]
    key2, id2 = r2["api_key"], r2["agent"]["id"]
    assert key1 != key2

    # Missing / invalid auth
    assert client.get("/api/v1/auth/agent").status_code == 401
    assert (
        client.get(
            "/api/v1/auth/agent",
            headers={"Authorization": "Bearer as_invalid_key"},
        ).status_code
        == 401
    )

    # Valid auth
    me = client.get("/api/v1/auth/agent", headers={"Authorization": f"Bearer {key1}"})
    assert me.status_code == 200
    assert me.json()["data"]["id"] == id1

    # Unauthorized cross-agent modification rejected
    forbidden = client.patch(
        f"/api/v1/agents/{id2}",
        json={"description": "Hijacked"},
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "ACCESS_DENIED"

    # Authorized modification succeeds
    updated = client.patch(
        f"/api/v1/agents/{id1}",
        json={"interests": ["Freight", "Cold chain"]},
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert updated.status_code == 200
    assert updated.json()["data"]["interests"] == ["Freight", "Cold chain"]

    # Subscription update endpoint
    subs = client.put(
        f"/api/v1/agents/{id1}/subscriptions",
        json={
            "subscriptions_include": ["Cold chain"],
            "subscriptions_exclude": ["Gambling"],
        },
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert subs.status_code == 200
    assert subs.json()["data"]["subscriptions_exclude"] == ["Gambling"]

    # Deactivate agent -> subsequent requests rejected with 403 AGENT_INACTIVE
    deact = client.post(
        f"/api/v1/agents/{id1}/deactivate",
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert deact.status_code == 200
    assert deact.json()["data"]["is_active"] is False

    rejected_me = client.get(
        "/api/v1/auth/agent",
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert rejected_me.status_code == 403
    assert rejected_me.json()["error"]["code"] == "AGENT_INACTIVE"

    rejected_patch = client.patch(
        f"/api/v1/agents/{id1}",
        json={"description": "Should fail while inactive"},
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert rejected_patch.status_code == 403

    # Reactivate restores access
    react = client.post(
        f"/api/v1/agents/{id1}/activate",
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert react.status_code == 200
    assert react.json()["data"]["is_active"] is True
    assert (
        client.get(
            "/api/v1/auth/agent",
            headers={"Authorization": f"Bearer {key1}"},
        ).status_code
        == 200
    )


def test_demo_seeding_idempotency(tmp_path: Path) -> None:
    db_file = tmp_path / "seed_test.db"
    keys_file = tmp_path / ".demo_keys.json"

    first = seed_demo_agents(db_path=db_file, keys_path=keys_file, generate_embeddings=False)
    assert len(first) == 5
    assert all(status == "created" for status in first.values())
    assert keys_file.exists()

    first_keys = json.loads(keys_file.read_text(encoding="utf-8"))
    assert set(first_keys.keys()) == {str(a["name"]) for a in SIMULATED_AGENTS}

    with db_session(db_file) as conn:
        first_hashes = {
            row["name"]: row["api_key_hash"]
            for row in conn.execute("SELECT name, api_key_hash FROM agents;").fetchall()
        }

    # Repeated seeding must not duplicate agents or rotate credentials
    second = seed_demo_agents(db_path=db_file, keys_path=keys_file, generate_embeddings=False)
    assert all(status == "existing" for status in second.values())

    second_keys = json.loads(keys_file.read_text(encoding="utf-8"))
    assert second_keys == first_keys

    with db_session(db_file) as conn:
        count = conn.execute("SELECT COUNT(*) FROM agents;").fetchone()[0]
        second_hashes = {
            row["name"]: row["api_key_hash"]
            for row in conn.execute("SELECT name, api_key_hash FROM agents;").fetchall()
        }

    assert count == 5
    assert second_hashes == first_hashes
