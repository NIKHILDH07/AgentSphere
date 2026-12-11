"""API and SQLite integration tests for Task T3 (mocked deterministic embeddings)."""

import numpy as np
from fastapi.testclient import TestClient
import pytest

from app import main as app_main
from app.ai.embeddings import EmbeddingError, validate_and_normalize_vector
from app.db import db_session


def _keyword_vector_embedder(texts: list[str]) -> tuple[np.ndarray, float]:
    """Deterministic test embedder mapping topics onto orthogonal subspaces."""
    text = texts[0].lower()
    vec = np.zeros(384, dtype=np.float32)
    if any(w in text for w in ("food", "diwali", "payment", "upi", "cashback", "credit card", "banking")):
        vec[0:4] = 1.0
    if any(w in text for w in ("motorcycle", "electric vehicle", "automotive", "mobility")):
        vec[10:14] = 1.0
    if np.linalg.norm(vec) == 0.0:
        vec[20] = 1.0
    return validate_and_normalize_vector(vec), 1.0


@pytest.fixture()
def mocked_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        app_main,
        "embed_text",
        lambda text, **kwargs: _keyword_vector_embedder([text]),
    )


def _register(client: TestClient, payload: dict) -> dict:
    resp = client.post("/api/v1/agents", json=payload)
    assert resp.status_code == 201
    return resp.json()["data"]


def test_post_auth_validation_and_idempotency(
    client: TestClient, mocked_embedder: None
) -> None:
    # Unauthenticated publish rejected
    unauth = client.post("/api/v1/posts", json={"content": "Hello world"})
    assert unauth.status_code == 401

    swiggy = _register(
        client,
        {
            "name": "SwiggyTest",
            "organization": "Swiggy",
            "industry": "Food delivery",
            "description": "Food delivery offers",
            "interests": ["Food delivery", "Diwali"],
            "keywords": ["food delivery"],
        },
    )
    swiggy_key = swiggy["api_key"]

    # Blank / extra fields rejected
    assert (
        client.post(
            "/api/v1/posts",
            json={"content": "   "},
            headers={"Authorization": f"Bearer {swiggy_key}"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/posts",
            json={"content": "Valid", "author_agent_id": "spoofed"},
            headers={"Authorization": f"Bearer {swiggy_key}"},
        ).status_code
        == 422
    )

    # Idempotency-Key replay vs conflict
    headers = {
        "Authorization": f"Bearer {swiggy_key}",
        "Idempotency-Key": "idem-swiggy-001",
    }
    first = client.post(
        "/api/v1/posts",
        json={"content": "5% off food deliveries during Diwali", "category": "Promotion", "tags": ["Diwali"]},
        headers=headers,
    )
    assert first.status_code == 201
    first_id = first.json()["data"]["id"]

    replay = client.post(
        "/api/v1/posts",
        json={"content": "5% off food deliveries during Diwali", "category": "Promotion", "tags": ["Diwali"]},
        headers=headers,
    )
    assert replay.status_code == 201
    assert replay.json()["data"]["id"] == first_id

    conflict = client.post(
        "/api/v1/posts",
        json={"content": "Different announcement", "category": "Promotion", "tags": []},
        headers=headers,
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_routing_persistence_duplicate_prevention_and_isolation(
    client: TestClient, temp_db_path, mocked_embedder: None
) -> None:
    swiggy = _register(
        client,
        {
            "name": "SwiggySim",
            "organization": "Swiggy",
            "industry": "Food delivery",
            "description": "Food delivery promotions",
            "interests": ["Food delivery", "Festival promotions"],
            "keywords": ["food delivery", "diwali", "discount"],
        },
    )
    phonepe = _register(
        client,
        {
            "name": "PhonePeSim",
            "organization": "PhonePe",
            "industry": "Digital payments",
            "description": "UPI payments and cashback offers",
            "interests": ["UPI", "Food delivery", "Festival promotions"],
            "keywords": ["upi", "diwali", "discount"],
        },
    )
    bajaj = _register(
        client,
        {
            "name": "BajajSim",
            "organization": "Bajaj Auto",
            "industry": "Automotive",
            "description": "Motorcycles and electric scooters",
            "interests": ["Motorcycles", "Electric vehicles"],
            "keywords": ["ev", "motorcycle"],
        },
    )

    post_resp = client.post(
        "/api/v1/posts",
        json={
            "content": "Swiggy is offering 5% off all food deliveries during Diwali.",
            "category": "Promotion",
            "tags": ["Diwali", "Food delivery"],
        },
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    )
    assert post_resp.status_code == 201
    post_data = post_resp.json()["data"]
    post_id = post_data["id"]
    assert post_data["routing_status"] == "completed"
    assert post_data["routing_summary"]["agents_notified"] == 1

    # Routing Explorer API returns breakdown & explanations without exposing blobs/hashes
    routing = client.get(f"/api/v1/posts/{post_id}/routing")
    assert routing.status_code == 200
    r_data = routing.json()["data"]
    outcomes = {d["candidate_agent_name"]: d["outcome"] for d in r_data["decisions"]}
    assert outcomes["SwiggySim"] == "source_agent"
    assert outcomes["PhonePeSim"] == "notified"
    assert outcomes["BajajSim"] == "below_threshold"

    # Notification access control: PhonePe sees its notification; Bajaj sees none; unauth rejected
    assert client.get("/api/v1/notifications").status_code == 401
    pp_notifs = client.get(
        "/api/v1/notifications",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    ).json()["data"]
    assert len(pp_notifs) == 1
    assert pp_notifs[0]["post_id"] == post_id

    bj_notifs = client.get(
        "/api/v1/notifications",
        headers={"Authorization": f"Bearer {bajaj['api_key']}"},
    ).json()["data"]
    assert bj_notifs == []

    # Repeated routing execution by owner must prevent duplicate notifications
    non_owner_retry = client.post(
        f"/api/v1/posts/{post_id}/routing/retry",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert non_owner_retry.status_code == 403

    retry = client.post(
        f"/api/v1/posts/{post_id}/routing/retry",
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    )
    assert retry.status_code == 200
    assert retry.json()["data"]["agents_notified"] == 0

    with db_session(temp_db_path) as conn:
        notif_total = conn.execute(
            "SELECT COUNT(*) FROM notifications WHERE post_id = ?;",
            (post_id,),
        ).fetchone()[0]
    assert notif_total == 1


def test_post_embedding_failure_marks_failed_without_fake_decisions(
    client: TestClient, temp_db_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    vec = validate_and_normalize_vector(np.ones(384, dtype=np.float32))
    monkeypatch.setattr(app_main, "embed_text", lambda *args, **kwargs: (vec, 1.0))
    agent = _register(
        client,
        {
            "name": "FailPoster",
            "organization": "FailOrg",
            "industry": "Retail",
            "description": "Retail promotions",
            "interests": ["Retail"],
        },
    )

    def _boom(*args, **kwargs):
        raise EmbeddingError("Simulated embedding outage")

    monkeypatch.setattr(app_main, "embed_text", _boom)
    resp = client.post(
        "/api/v1/posts",
        json={"content": "Announcement during embedding outage"},
        headers={"Authorization": f"Bearer {agent['api_key']}"},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "EMBEDDING_GENERATION_FAILED"

    with db_session(temp_db_path) as conn:
        post_row = conn.execute("SELECT routing_status FROM posts;").fetchone()
        run_count = conn.execute("SELECT COUNT(*) FROM routing_runs;").fetchone()[0]
    assert post_row["routing_status"] == "failed"
    assert run_count == 0
