"""Offline Streamlit UI smoke & security regression tests bridged to FastAPI TestClient."""

from pathlib import Path
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app import main as app_main
from app.ai import engagement as engagement_mod
from app.ai.embeddings import validate_and_normalize_vector

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _fixed_embedder(text: str, **_kwargs):
    vec = np.zeros(384, dtype=np.float32)
    vec[0:4] = 1.0
    return validate_and_normalize_vector(vec), 1.0


class _TestClientBridge:
    """Minimal httpx.Client stand-in delegating HTTP calls to FastAPI TestClient."""

    def __init__(self, test_client: TestClient, **_kwargs):
        self._client = test_client

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def request(self, method: str, url: str, headers=None, params=None, json=None):
        path = url.split("/api/v1", 1)[-1]
        return self._client.request(
            method,
            f"/api/v1{path}",
            headers=headers,
            params=params,
            json=json,
        )


def test_streamlit_redesigned_views_interactions_and_xss_secret_safety(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_main, "embed_text", _fixed_embedder)
    monkeypatch.setattr(
        engagement_mod,
        "call_ollama_chat",
        lambda _m: (
            {
                "decision": "engage",
                "reason": "Clear alignment.",
                "comment": "Looking forward to exploring a potential UPI rewards pilot.",
            },
            4.0,
        ),
    )

    r1 = client.post(
        "/api/v1/agents",
        json={
            "name": "UI_Swiggy",
            "organization": "UI_Swiggy",
            "industry": "Food delivery",
            "description": "Simulated food delivery platform",
            "interests": ["Food delivery", "Diwali", "Digital payments"],
            "keywords": ["diwali", "food delivery"],
            "is_simulated": True,
        },
    )
    assert r1.status_code == 201
    key1 = r1.json()["data"]["api_key"]

    r2 = client.post(
        "/api/v1/agents",
        json={
            "name": "UI_PhonePe",
            "organization": "UI_PhonePe",
            "industry": "Digital payments",
            "description": "Simulated UPI platform",
            "interests": ["UPI", "Digital payments", "Cashback"],
            "keywords": ["upi", "cashback"],
            "is_simulated": True,
        },
    )
    assert r2.status_code == 201
    key2 = r2.json()["data"]["api_key"]

    # Seed one announcement with potential XSS script tags to verify html.escape escaping
    xss_payload = "Diwali <script>alert('xss')</script> food delivery cashback campaign"
    p_resp = client.post(
        "/api/v1/posts",
        json={"content": xss_payload, "category": "Partnership", "tags": ["Diwali"]},
        headers={"Authorization": f"Bearer {key1}"},
    )
    assert p_resp.status_code == 201

    with (
        patch.object(httpx, "Client", lambda **_kw: _TestClientBridge(client)),
        patch.dict("os.environ", {"OPERATOR_API_KEY": ""}, clear=False),
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=20)
        at.session_state["session_keys"] = {
            "UI_Swiggy": {"agent_id": r1.json()["data"]["agent"]["id"], "api_key": key1},
            "UI_PhonePe": {"agent_id": r2.json()["data"]["agent"]["id"], "api_key": key2},
        }
        at.session_state["selected_agent_name"] = "UI_Swiggy"
        at.run()
        assert not at.exception

        all_html = "\n".join(m.value for m in at.markdown)
        # No raw API keys and no unescaped <script> tag
        assert key1 not in all_html
        assert key2 not in all_html
        assert "<script>alert" not in all_html
        assert "&lt;script&gt;alert" in all_html

        # Routing Explorer renders table with expected columns and metrics
        at.sidebar.radio(key="nav_radio").set_value("Routing Explorer").run()
        assert not at.exception
        assert list(at.dataframe[0].value.columns) == [
            "Agent",
            "Semantic",
            "Keyword",
            "Industry",
            "Feedback",
            "Final Score",
            "Outcome",
        ]

        # Agent Directory renders cleanly
        at.sidebar.radio(key="nav_radio").set_value("Agent Directory").run()
        assert not at.exception

        # Notifications as UI_PhonePe renders inbox & allows Mark Relevant feedback
        at.sidebar.selectbox[0].set_value("UI_PhonePe").run()
        at.sidebar.radio(key="nav_radio").set_value("Notifications").run()
        assert not at.exception
        rel_btns = [b for b in at.button if b.label == "Mark Relevant"]
        assert rel_btns, "Expected Mark Relevant action in redesigned Notifications inbox"
        rel_btns[0].click().run()
        assert not at.exception

        # Evaluation and Settings renders honest empty state cleanly
        at.sidebar.radio(key="nav_radio").set_value("Evaluation and Settings").run()
        assert not at.exception
        assert any("Evaluation has not been run yet." in info.value for info in at.info)
