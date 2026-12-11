"""Offline Streamlit UI smoke tests bridging AppTest to isolated FastAPI TestClient."""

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


def test_streamlit_five_sections_and_secret_safety(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(app_main, "embed_text", _fixed_embedder)
    monkeypatch.setattr(
        engagement_mod,
        "call_ollama_chat",
        lambda _m: (
            {
                "decision": "ignore",
                "reason": "Mocked test engagement evaluation.",
                "comment": None,
            },
            4.0,
        ),
    )

    # Register two agents directly against the isolated TestClient
    r1 = client.post(
        "/api/v1/agents",
        json={
            "name": "UI_Swiggy",
            "organization": "UI_Swiggy",
            "industry": "Food delivery",
            "description": "Simulated food delivery platform",
            "interests": ["Food delivery", "Diwali", "Digital payments"],
            "keywords": ["diwali", "food delivery"],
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
        },
    )
    assert r2.status_code == 201
    key2 = r2.json()["data"]["api_key"]

    fake_demo_keys = tmp_path / ".demo_keys.json"
    fake_demo_keys.write_text(
        f'{{"UI_Swiggy": {{"agent_id": "{r1.json()["data"]["agent"]["id"]}", "api_key": "{key1}"}}, '
        f'"UI_PhonePe": {{"agent_id": "{r2.json()["data"]["agent"]["id"]}", "api_key": "{key2}"}}}}',
        encoding="utf-8",
    )

    with (
        patch.object(httpx, "Client", lambda **_kw: _TestClientBridge(client)),
        patch.dict("os.environ", {"OPERATOR_API_KEY": ""}, clear=False),
    ):
        # Also redirect DEMO_KEYS_PATH inside the imported/run module via env/patch after load if needed;
        # AppTest loads frontend/streamlit_app.py from disk, so patch Path.read_text or session_keys post-init.
        at = AppTest.from_file(str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=20)
        at.session_state["session_keys"] = {
            "UI_Swiggy": {"agent_id": r1.json()["data"]["agent"]["id"], "api_key": key1},
            "UI_PhonePe": {"agent_id": r2.json()["data"]["agent"]["id"], "api_key": key2},
        }
        at.session_state["selected_agent_name"] = "UI_Swiggy"
        at.run()
        assert not at.exception

        # Ensure API keys never render anywhere in initial Social Feed UI
        rendered_text = "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption])
        assert key1 not in rendered_text
        assert key2 not in rendered_text

        # Switch across all five sections and assert clean rendering
        for page in [
            "Agent Directory",
            "Routing Explorer",
            "Notifications",
            "Evaluation and Settings",
            "Social Feed",
        ]:
            at.radio(key="nav_radio").set_value(page).run()
            assert not at.exception, f"Exception on page {page}: {at.exception}"
            if page == "Evaluation and Settings":
                assert any("Evaluation has not been run yet." in info.value for info in at.info)
