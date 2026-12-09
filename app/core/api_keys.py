"""Scoped API keys loaded from configuration.

The legacy ``API_KEY`` remains a full-access key named ``default``. Additional
keys come from the ``API_KEYS`` JSON list. Only hashes are retained on the
registered-key objects used at request time.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.core.security import hash_api_key, match_hashed_key

ALLOWED_SCOPES = frozenset(
    {"info", "detect", "embed", "compare", "verify", "identify", "video", "*"}
)
_NAME_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,64}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
RESERVED_NAME = "default"


@dataclass(frozen=True)
class RegisteredKey:
    """An authenticated caller. The raw secret is never stored here."""

    name: str
    scopes: frozenset[str]
    key_hash: bytes

    def allows(self, scope: str) -> bool:
        return "*" in self.scopes or scope in self.scopes


def authenticate(
    provided: str | None, keys: tuple[RegisteredKey, ...] | list[RegisteredKey]
) -> RegisteredKey | None:
    """Hash ``provided`` and compare it to every registered key."""
    pairs = [(key.key_hash, key) for key in keys]
    return match_hashed_key(provided, pairs)


def load_registered_keys(api_key: str, api_keys_json: str) -> tuple[RegisteredKey, ...]:
    """Build the key table from the legacy secret plus optional JSON keys."""
    keys = [
        RegisteredKey(
            name=RESERVED_NAME,
            scopes=frozenset({"*"}),
            key_hash=hash_api_key(api_key),
        )
    ]
    keys.extend(parse_extra_keys(api_keys_json))
    return tuple(keys)


def parse_extra_keys(api_keys_json: str) -> tuple[RegisteredKey, ...]:
    """Parse ``API_KEYS``. An empty value yields no extra keys.

    Each item is ``{"name", "scopes", "key"}`` or ``{"name", "scopes", "key_sha256"}``.
    Plaintext ``key`` values are hashed immediately and dropped.
    """
    raw = (api_keys_json or "").strip()
    if not raw:
        return ()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("API_KEYS must be a JSON list.") from exc
    if not isinstance(payload, list):
        raise ValueError("API_KEYS must be a JSON list.")

    seen = {RESERVED_NAME}
    parsed: list[RegisteredKey] = []
    for index, item in enumerate(payload):
        parsed.append(_parse_item(item, index=index, seen=seen))
    return tuple(parsed)


def _parse_item(item: object, *, index: int, seen: set[str]) -> RegisteredKey:
    label = f"API_KEYS[{index}]"
    if not isinstance(item, dict):
        raise ValueError(f"{label} must be an object.")
    name = item.get("name")
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(f"{label}.name must be 1-64 characters of [A-Za-z0-9_.:-].")
    if name in seen:
        raise ValueError(f"{label}.name '{name}' is duplicated or reserved.")
    seen.add(name)

    scopes_raw = item.get("scopes")
    if not isinstance(scopes_raw, list) or not scopes_raw:
        raise ValueError(f"{label}.scopes must be a non-empty list.")
    scopes: set[str] = set()
    for scope in scopes_raw:
        if not isinstance(scope, str) or scope not in ALLOWED_SCOPES:
            raise ValueError(
                f"{label}.scopes contains an unknown scope. Allowed: {sorted(ALLOWED_SCOPES)}."
            )
        scopes.add(scope)

    has_key = "key" in item and item.get("key") not in (None, "")
    has_hash = "key_sha256" in item and item.get("key_sha256") not in (None, "")
    if has_key == has_hash:
        raise ValueError(f"{label} must set exactly one of 'key' or 'key_sha256'.")
    if has_key:
        secret = item.get("key")
        if not isinstance(secret, str) or len(secret) < 8:
            raise ValueError(f"{label}.key must be a string of at least 8 characters.")
        key_hash = hash_api_key(secret)
    else:
        encoded = item.get("key_sha256")
        if not isinstance(encoded, str) or not _SHA256_RE.fullmatch(encoded):
            raise ValueError(f"{label}.key_sha256 must be a 64-character hex digest.")
        key_hash = bytes.fromhex(encoded)
    return RegisteredKey(name=name, scopes=frozenset(scopes), key_hash=key_hash)
