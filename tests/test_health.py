## File Path: tests/test_health.py
from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app


def test_health_ok():
    # lifespan 파라미터 제거 (또는 with TestClient(app) as client: 패턴 사용)
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200

        data = res.json()
        assert data["status"] == "ok"
        assert "ready" in data
        assert "faiss_ready" in data
        assert "bm25_ready" in data