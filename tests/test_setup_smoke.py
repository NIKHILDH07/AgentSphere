"""Minimal setup verification smoke tests for Task T1."""

import sys
from pathlib import Path
from fastapi.testclient import TestClient

from app.config import get_settings
from app.db import check_sqlite_health
from app.main import app


def test_python_version_is_3_12() -> None:
    assert (sys.version_info.major, sys.version_info.minor) == (3, 12)


def test_sqlite_connectivity(tmp_path: Path) -> None:
    db_file = tmp_path / "smoke_test.db"
    result = check_sqlite_health(db_file)
    assert result["status"] == "healthy"
    assert result["foreign_keys"] == "enabled"
    assert db_file.exists()


def test_health_endpoints(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "api_smoke.db"))
    get_settings.cache_clear()
    client = TestClient(app)

    live = client.get("/api/v1/health/live")
    assert live.status_code == 200
    assert live.json() == {"status": "alive"}

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] in ("healthy", "degraded")
    assert body["services"]["api"] == "healthy"
    assert body["services"]["sqlite"]["status"] == "healthy"
    assert "ollama" in body["services"]
    get_settings.cache_clear()
