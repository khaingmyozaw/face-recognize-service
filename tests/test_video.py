"""Tests confirming video endpoints are stubbed with 501."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import AUTH_HEADERS


def test_video_enroll_returns_501(client: TestClient) -> None:
    resp = client.post("/v1/video/enroll", headers=AUTH_HEADERS)
    assert resp.status_code == 501
    assert resp.json()["error"]["code"] == "not_implemented"


def test_video_identify_returns_501(client: TestClient) -> None:
    resp = client.post("/v1/video/identify", headers=AUTH_HEADERS)
    assert resp.status_code == 501
