"""API-key validation helper (constant-time comparison)."""

from __future__ import annotations

import hmac


def api_key_matches(provided: str | None, expected: str) -> bool:
    """Return True iff `provided` matches `expected` in constant time."""
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
