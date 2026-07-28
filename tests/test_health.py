"""Tests for GET /health (public) and GET /v1/info (authenticated)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_health_returns_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["engine_ready"] is True
    assert body["model"] == "fake"
    assert body["embedding_dim"] > 0


def test_info_requires_api_key(client: TestClient) -> None:
    resp = client.get("/v1/info")
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "unauthorized"


def test_info_returns_service_config(client: TestClient) -> None:
    resp = client.get("/v1/info", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_name"] == "fake"
    assert body["embedding_dim"] > 0
    assert "match_threshold" in body
    assert "providers" in body
