"""Genuine local MiniLM + Ollama (qwen2.5:3b) end-to-end smoke test."""

import json
from pathlib import Path
from fastapi.testclient import TestClient
import pytest

from app.config import get_settings
from scripts.seed_demo import seed_demo_agents


@pytest.mark.live_llm
def test_live_minilm_and_ollama_swiggy_diwali_e2e(
    client: TestClient, temp_db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Temporary test threshold (0.25) used strictly for Task T4 E2E verification
    before formal calibration in Task T6.
    """
    monkeypatch.setenv("ROUTING_THRESHOLD", "0.25")
    get_settings.cache_clear()

    keys_file = tmp_path / ".demo_keys.json"
    seed_demo_agents(db_path=temp_db_path, keys_path=keys_file, generate_embeddings=True)
    keys = json.loads(keys_file.read_text(encoding="utf-8"))

    health = client.get("/api/v1/health").json()
    assert health["status"] == "healthy"
    assert health["services"]["ollama"]["status"] == "healthy"

    # Publish Swiggy Diwali announcement
    post_resp = client.post(
        "/api/v1/posts",
        json={
            "content": "Swiggy is offering 5% off all food deliveries during Diwali.",
            "category": "Promotion",
            "tags": ["Diwali", "Food delivery", "Discount"],
        },
        headers={"Authorization": f"Bearer {keys['Swiggy']['api_key']}"},
    )
    assert post_resp.status_code == 201
    post_data = post_resp.json()["data"]
    assert post_data["routing_status"] == "completed"
    assert post_data["routing_summary"]["agents_notified"] >= 2

    # Check notifications & genuine LLM engagement outcomes for notified agents
    routing = client.get(f"/api/v1/posts/{post_data['id']}/routing").json()["data"]
    notified_names = [
        d["candidate_agent_name"] for d in routing["decisions"] if d["outcome"] == "notified"
    ]
    assert "Bajaj Auto" not in notified_names

    for name in notified_names:
        notifs = client.get(
            "/api/v1/notifications",
            headers={"Authorization": f"Bearer {keys[name]['api_key']}"},
        ).json()["data"]
        assert len(notifs) == 1
        assert notifs[0]["engagement_status"] in ("engaged", "ignored")
        assert notifs[0]["engagement_reason"]

    # Feed post returns generated comments (if any engaged)
    feed_post = client.get(f"/api/v1/posts/{post_data['id']}").json()["data"]
    for c in feed_post["comments"]:
        assert c["is_ai_generated"] is True
        assert c["model_name"] == "qwen2.5:3b"
        assert len(c["content"]) > 0
