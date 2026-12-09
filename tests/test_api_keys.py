"""Scoped API keys: hashing, constant-time compare, and endpoint scopes."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.config import get_settings
from app.core.api_keys import authenticate, load_registered_keys
from tests.conftest import API_KEY, AUTH_HEADERS


def _extra(*items: dict) -> str:
    return json.dumps(list(items))


def test_legacy_key_still_authenticates_and_hash_is_not_the_secret() -> None:
    secret = "legacy-key-12345678"
    digest = hashlib.sha256(b"verify-key-12345678").hexdigest()
    keys = load_registered_keys(
        secret,
        _extra(
            {
                "name": "verifier",
                "key_sha256": digest,
                "scopes": ["verify"],
            }
        ),
    )
    assert authenticate(secret, keys).name == "default"  # type: ignore[union-attr]
    assert authenticate("verify-key-12345678", keys).name == "verifier"  # type: ignore[union-attr]
    # The stored hash must not be accepted as if it were the secret.
    assert authenticate(digest, keys) is None
    assert secret.encode() not in keys[0].key_hash
    assert not hasattr(keys[1], "key")


def test_comparison_visits_every_key(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}
    real = hmac.compare_digest

    def _wrapped(left: bytes, right: bytes) -> bool:
        calls["n"] += 1
        return real(left, right)

    monkeypatch.setattr("app.core.security.hmac.compare_digest", _wrapped)
    keys = load_registered_keys(
        "default-key-12345678",
        _extra(
            {"name": "one", "key": "first-key-12345678", "scopes": ["embed"]},
            {"name": "two", "key": "second-key-1234567", "scopes": ["verify"]},
        ),
    )
    # Matches the first key; a short-circuit would compare only once.
    found = authenticate("default-key-12345678", keys)
    assert found is not None and found.name == "default"
    assert calls["n"] == len(keys)


def test_unknown_scope_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "API_KEYS",
        _extra({"name": "bad", "key": "bad-key-123456789", "scopes": ["drop-database"]}),
    )
    get_settings.cache_clear()
    with pytest.raises(ValidationError):
        get_settings()


def test_scoped_keys_are_enforced(
    client: TestClient,
    jpeg_bytes: bytes,
    jpeg_base64: str,
    sample_embedding: list[float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_secret = "embed-key-12345678"
    verify_secret = "verify-key-12345678"
    monkeypatch.setenv(
        "API_KEYS",
        _extra(
            {"name": "embedder", "key": embed_secret, "scopes": ["embed", "detect"]},
            {
                "name": "verifier",
                "key_sha256": hashlib.sha256(verify_secret.encode()).hexdigest(),
                "scopes": ["verify"],
            },
        ),
    )
    get_settings.cache_clear()

    embed_headers = {"X-API-Key": embed_secret}
    verify_headers = {"X-API-Key": verify_secret}
    files = {"file": ("face.jpg", jpeg_bytes, "image/jpeg")}
    verify_body = {"image_base64": jpeg_base64, "embedding": sample_embedding}

    assert client.post("/v1/embed", headers=embed_headers, files=files).status_code == 200
    forbidden = client.post("/v1/verify", headers=embed_headers, json=verify_body)
    assert forbidden.status_code == 403
    assert forbidden.json()["error"]["code"] == "forbidden"
    assert embed_secret not in forbidden.text

    assert client.post("/v1/verify", headers=verify_headers, json=verify_body).status_code == 200
    assert client.post("/v1/embed", headers=verify_headers, files=files).status_code == 403

    # The original full-access key still works.
    assert client.post("/v1/verify", headers=AUTH_HEADERS, json=verify_body).status_code == 200
    assert client.get("/v1/info", headers={"X-API-Key": API_KEY}).status_code == 200
    missing = client.post(
        "/v1/verify",
        headers={"X-API-Key": "not-a-real-key"},
        json=verify_body,
    )
    assert missing.status_code == 401
