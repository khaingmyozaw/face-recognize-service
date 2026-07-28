"""Tests for API-key authentication on protected endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_missing_api_key_returns_401(client: TestClient) -> None:
    resp = client.get("/v1/info")
    assert resp.status_code == 401


def test_wrong_api_key_returns_401(client: TestClient) -> None:
    resp = client.get("/v1/info", headers={"X-API-Key": "wrong-key"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "unauthorized"


def test_valid_api_key_allows_access(client: TestClient) -> None:
    resp = client.get("/v1/info", headers=AUTH_HEADERS)
    assert resp.status_code == 200
