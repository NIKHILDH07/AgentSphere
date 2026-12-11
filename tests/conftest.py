"""Shared Pytest fixtures providing isolated temporary SQLite databases."""

from pathlib import Path
from typing import Iterator

from fastapi.testclient import TestClient
import pytest

from app.config import get_settings
from app.db import init_db
from app.main import app


@pytest.fixture()
def temp_db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Provide an isolated temporary SQLite database path per test."""
    db_file = tmp_path / "test_agentsphere.db"
    monkeypatch.setenv("DATABASE_PATH", str(db_file))
    monkeypatch.setenv("OPERATOR_API_KEY", "")
    get_settings.cache_clear()
    init_db(db_file)
    yield db_file
    get_settings.cache_clear()


@pytest.fixture()
def client(temp_db_path: Path) -> Iterator[TestClient]:
    """FastAPI TestClient bound to the isolated temporary SQLite database."""
    with TestClient(app) as test_client:
        yield test_client
