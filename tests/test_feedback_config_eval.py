"""Tests for Task T5: Feedback API, feedback-aware routing, routing config, and evaluation empty state."""

from uuid import uuid4
import numpy as np
from fastapi.testclient import TestClient
import pytest

from app import main as app_main
from app.ai import engagement as engagement_mod
from app.ai.embeddings import validate_and_normalize_vector
from app.config import get_settings


def _fixed_embedder(text: str, **_kwargs):
    vec = np.zeros(384, dtype=np.float32)
    vec[0:4] = 1.0
    return validate_and_normalize_vector(vec), 1.0


@pytest.fixture()
def mocked_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app_main, "embed_text", _fixed_embedder)
    monkeypatch.setattr(
        engagement_mod,
        "call_ollama_chat",
        lambda _m: (
            {
                "decision": "ignore",
                "reason": "Evaluated in mocked test.",
                "comment": None,
            },
            5.0,
        ),
    )


def _register(client: TestClient, name: str, industry: str) -> dict:
    resp = client.post(
        "/api/v1/agents",
        json={
            "name": name,
            "organization": name,
            "industry": industry,
            "description": f"{name} simulated profile",
            "interests": ["Diwali", "Food delivery", "Digital payments"],
            "keywords": ["diwali", "food delivery"],
            "subscriptions_include": ["Diwali"],
        },
    )
    assert resp.status_code == 201
    return resp.json()["data"]


def test_feedback_auth_duplicate_update_and_future_routing_impact(
    client: TestClient, mocked_ai: None
) -> None:
    swiggy = _register(client, "SwiggyFB", "Food delivery")
    phonepe = _register(client, "PhonePeFB", "Digital payments")
    other = _register(client, "OtherFB", "Banking")

    # Neutral feedback summary before any feedback
    summary0 = client.get(f"/api/v1/agents/{phonepe['agent']['id']}/feedback/summary").json()["data"]
    assert summary0["feedback_score"] == 0.5
    assert summary0["total_feedback"] == 0

    # Post 1: PhonePe gets notified with neutral feedback=0.50
    p1 = client.post(
        "/api/v1/posts",
        json={"content": "Swiggy Diwali food delivery offer 1", "category": "Promotion", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    ).json()["data"]
    r1_before = client.get(f"/api/v1/posts/{p1['id']}/routing").json()["data"]
    pp_d1 = next(d for d in r1_before["decisions"] if d["candidate_agent_name"] == "PhonePeFB")
    assert pp_d1["scores"]["feedback"] == 0.5
    score_before = pp_d1["scores"]["final"]

    pp_notifs = client.get(
        "/api/v1/notifications",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    ).json()["data"]
    nid1 = pp_notifs[0]["id"]

    # Unauthorized feedback rejected (missing auth / another agent)
    assert (
        client.post(
            f"/api/v1/notifications/{nid1}/feedback",
            json={"relevance_label": "relevant"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            f"/api/v1/notifications/{nid1}/feedback",
            json={"relevance_label": "relevant"},
            headers={"Authorization": f"Bearer {other['api_key']}"},
        ).status_code
        == 403
    )

    # Authorized 'relevant' feedback succeeds (201)
    fb1 = client.post(
        f"/api/v1/notifications/{nid1}/feedback",
        json={"relevance_label": "relevant", "reason": "Strong payment synergy"},
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert fb1.status_code == 201
    assert fb1.json()["data"]["relevance_label"] == "relevant"

    # Duplicate POST blocked (409)
    dup_fb = client.post(
        f"/api/v1/notifications/{nid1}/feedback",
        json={"relevance_label": "relevant"},
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert dup_fb.status_code == 409
    assert dup_fb.json()["error"]["code"] == "FEEDBACK_ALREADY_EXISTS"

    # Retrieve feedback & summary
    got_fb = client.get(
        f"/api/v1/notifications/{nid1}/feedback",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert got_fb.status_code == 200
    assert got_fb.json()["data"]["reason"] == "Strong payment synergy"

    summary1 = client.get(f"/api/v1/agents/{phonepe['agent']['id']}/feedback/summary").json()["data"]
    assert summary1["positive_feedback"] == 1
    assert summary1["feedback_score"] == 0.6

    # Post 2: Future routing reflects increased feedback_score (0.60) and higher final_score
    p2 = client.post(
        "/api/v1/posts",
        json={"content": "Swiggy Diwali food delivery offer 2", "category": "Promotion", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    ).json()["data"]
    r2 = client.get(f"/api/v1/posts/{p2['id']}/routing").json()["data"]
    pp_d2 = next(d for d in r2["decisions"] if d["candidate_agent_name"] == "PhonePeFB")
    assert pp_d2["scores"]["feedback"] == 0.6
    assert pp_d2["scores"]["final"] > score_before

    # Historical Post 1 routing decision remains unchanged at 0.50!
    r1_after = client.get(f"/api/v1/posts/{p1['id']}/routing").json()["data"]
    pp_d1_after = next(d for d in r1_after["decisions"] if d["candidate_agent_name"] == "PhonePeFB")
    assert pp_d1_after["scores"]["feedback"] == 0.5
    assert pp_d1_after["scores"]["final"] == score_before

    # PATCH feedback to 'irrelevant' lowers future score to 0.40 without changing Post 1 or Post 2
    upd_fb = client.patch(
        f"/api/v1/notifications/{nid1}/feedback",
        json={"relevance_label": "irrelevant", "reason": "Too generic"},
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert upd_fb.status_code == 200
    assert upd_fb.json()["data"]["relevance_label"] == "irrelevant"

    p3 = client.post(
        "/api/v1/posts",
        json={"content": "Swiggy Diwali food delivery offer 3", "category": "Promotion", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    ).json()["data"]
    r3 = client.get(f"/api/v1/posts/{p3['id']}/routing").json()["data"]
    pp_d3 = next(d for d in r3["decisions"] if d["candidate_agent_name"] == "PhonePeFB")
    assert pp_d3["scores"]["feedback"] == 0.4
    assert pp_d3["scores"]["final"] < score_before

    # Explicit exclusion still overrides positive feedback
    client.patch(
        f"/api/v1/notifications/{nid1}/feedback",
        json={"relevance_label": "relevant"},
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    client.put(
        f"/api/v1/agents/{phonepe['agent']['id']}/subscriptions",
        json={"subscriptions_include": [], "subscriptions_exclude": ["Diwali"]},
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    p4 = client.post(
        "/api/v1/posts",
        json={"content": "Swiggy Diwali food delivery offer 4", "category": "Promotion", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    ).json()["data"]
    r4 = client.get(f"/api/v1/posts/{p4['id']}/routing").json()["data"]
    pp_d4 = next(d for d in r4["decisions"] if d["candidate_agent_name"] == "PhonePeFB")
    assert pp_d4["outcome"] == "explicit_exclusion"


def test_routing_config_validation_auth_and_persistence(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, mocked_ai: None
) -> None:
    # Default config starts at 0.60
    cfg0 = client.get("/api/v1/config/routing")
    assert cfg0.status_code == 200
    assert cfg0.json()["data"]["relevance_threshold"] == 0.60
    assert cfg0.json()["data"]["is_experimental"] is False

    # Rejected when OPERATOR_API_KEY is not configured (403)
    no_op = client.patch(
        "/api/v1/config/routing",
        json={"relevance_threshold": 0.30},
    )
    assert no_op.status_code == 403

    # Configure operator key and verify missing/wrong key rejected (401)
    monkeypatch.setenv("OPERATOR_API_KEY", "op-secret-123")
    get_settings.cache_clear()

    assert (
        client.patch(
            "/api/v1/config/routing",
            json={"relevance_threshold": 0.30},
        ).status_code
        == 401
    )
    assert (
        client.patch(
            "/api/v1/config/routing",
            json={"relevance_threshold": 0.30},
            headers={"X-Operator-Key": "wrong"},
        ).status_code
        == 401
    )

    # Invalid weights sum != 1.0 rejected (422)
    bad_weights = client.patch(
        "/api/v1/config/routing",
        json={
            "weights": {"semantic": 0.70, "keyword": 0.20, "industry": 0.15, "feedback": 0.05},
            "relevance_threshold": 0.30,
        },
        headers={"X-Operator-Key": "op-secret-123"},
    )
    assert bad_weights.status_code == 422

    # Valid experimental update succeeds and persists
    ok_upd = client.patch(
        "/api/v1/config/routing",
        json={
            "weights": {"semantic": 0.50, "keyword": 0.25, "industry": 0.15, "feedback": 0.10},
            "relevance_threshold": 0.35,
            "max_recipients": 10,
            "is_experimental": True,
        },
        headers={"X-Operator-Key": "op-secret-123"},
    )
    assert ok_upd.status_code == 200
    body = ok_upd.json()["data"]
    assert body["relevance_threshold"] == 0.35
    assert body["weights"]["feedback"] == 0.10
    assert body["is_experimental"] is True

    # Reset restores 0.60 default
    rst = client.post(
        "/api/v1/config/routing/reset",
        headers={"X-Operator-Key": "op-secret-123"},
    )
    assert rst.status_code == 200
    assert rst.json()["data"]["relevance_threshold"] == 0.60
    assert rst.json()["data"]["is_experimental"] is False


def test_evaluation_empty_state_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/evaluation/runs")
    assert resp.status_code == 200
    assert resp.json()["data"] == []

    missing = client.get(f"/api/v1/evaluation/runs/{uuid4()}")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "EVALUATION_NOT_FOUND"
