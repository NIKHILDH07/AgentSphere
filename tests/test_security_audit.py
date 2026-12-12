"""Regression tests for final Task T7/T8 security and concurrency audit findings."""

from pathlib import Path
import numpy as np
from fastapi.testclient import TestClient
import pytest

from app import main as app_main
from app.ai import engagement as engagement_mod
from app.ai.embeddings import validate_and_normalize_vector
from app.db import db_session, utc_now_iso

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _fixed_embedder(text: str, **_kwargs):
    vec = np.zeros(384, dtype=np.float32)
    vec[0:4] = 1.0
    return validate_and_normalize_vector(vec), 1.0


def test_streamlit_binds_only_to_localhost() -> None:
    cfg = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'address = "127.0.0.1"' in cfg


def test_registration_defaults_to_non_simulated_external_agent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_main, "embed_text", _fixed_embedder)
    resp = client.post(
        "/api/v1/agents",
        json={
            "name": "ExternalDefaultAgent",
            "organization": "External Corp",
            "industry": "Logistics",
            "description": "External logistics partner omitting is_simulated.",
            "interests": ["Logistics"],
        },
    )
    assert resp.status_code == 201
    assert resp.json()["data"]["agent"]["is_simulated"] is False


def test_retry_blocks_concurrent_inflight_evaluation_but_allows_restart_recovery(
    client: TestClient, temp_db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app_main, "embed_text", _fixed_embedder)

    def register_sim(name: str, industry: str) -> dict:
        r = client.post(
            "/api/v1/agents",
            json={
                "name": name,
                "organization": name,
                "industry": industry,
                "description": f"{name} simulated profile",
                "interests": ["Food delivery", "Diwali", "Digital payments"],
                "keywords": ["diwali", "food delivery"],
                "is_simulated": True,
            },
        )
        assert r.status_code == 201
        return r.json()["data"]

    swiggy = register_sim("SecSwiggy", "Food delivery")
    phonepe = register_sim("SecPhonePe", "Digital payments")

    monkeypatch.setattr(
        engagement_mod,
        "call_ollama_chat",
        lambda _m: (
            {
                "decision": "ignore",
                "reason": "Evaluated cleanly.",
                "comment": None,
            },
            5.0,
        ),
    )

    p = client.post(
        "/api/v1/posts",
        json={"content": "Swiggy Diwali food delivery discount", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {swiggy['api_key']}"},
    )
    assert p.status_code == 201
    nid = client.get(
        "/api/v1/notifications",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    ).json()["data"][0]["id"]

    # Simulate an interrupted evaluating state in SQLite AND an active in-process lock
    with db_session(temp_db_path) as conn:
        conn.execute(
            "UPDATE notifications SET engagement_status = 'evaluating', updated_at = ? WHERE id = ?;",
            (utc_now_iso(), nid),
        )

    with engagement_mod._ACTIVE_NOTIFICATIONS_LOCK:
        engagement_mod._ACTIVE_NOTIFICATIONS.add(nid)
    try:
        conflict = client.post(
            f"/api/v1/notifications/{nid}/engagement/retry",
            headers={"Authorization": f"Bearer {phonepe['api_key']}"},
        )
        assert conflict.status_code == 409
        assert conflict.json()["error"]["code"] == "ENGAGEMENT_IN_PROGRESS"

        direct = engagement_mod.process_notification_engagement(
            nid,
            db_path=str(temp_db_path),
            allow_evaluating_recovery=True,
        )
        assert direct["status"] == "already_evaluating"
    finally:
        with engagement_mod._ACTIVE_NOTIFICATIONS_LOCK:
            engagement_mod._ACTIVE_NOTIFICATIONS.discard(nid)

    # Once not actively running in-process (e.g. post-restart recovery), retry succeeds cleanly
    recovered = client.post(
        f"/api/v1/notifications/{nid}/engagement/retry",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    )
    assert recovered.status_code == 202
    final_status = client.get(
        f"/api/v1/notifications/{nid}/engagement",
        headers={"Authorization": f"Bearer {phonepe['api_key']}"},
    ).json()["data"]
    assert final_status["engagement_status"] == "ignored"
