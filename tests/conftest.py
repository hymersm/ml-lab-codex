"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


@pytest.fixture()
def app_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        app_name="auth-shape-lab-test",
        mongo_uri="mongomock://localhost",
        mongo_db="lab_test",
        data_dir=tmp_path / "data",
        log_level="INFO",
        default_seed=42,
    )
    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield client
