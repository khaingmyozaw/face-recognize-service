"""API-key hashing and constant-time comparison.

Keys are compared as SHA-256 digests. The provided header value is hashed
once, then every stored digest is checked with ``hmac.compare_digest`` so the
comparison does not stop at the first match.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Sequence


def hash_api_key(key: str) -> bytes:
    """Return the SHA-256 digest of a raw API key."""
    return hashlib.sha256(key.encode("utf-8")).digest()


def digests_match(left: bytes, right: bytes) -> bool:
    """Constant-time equality for two hashes of equal length."""
    if len(left) != len(right):
        return False
    return hmac.compare_digest(left, right)


def match_hashed_key[T](provided: str | None, candidates: Sequence[tuple[bytes, T]]) -> T | None:
    """Return the candidate whose digest matches ``provided``.

    Every candidate is compared, including those after a match, so timing does
    not reveal which key succeeded. ``candidates`` items are ``(digest, value)``.
    """
    if not provided or not candidates:
        return None
    digest = hash_api_key(provided)
    matched: T | None = None
    for candidate_digest, value in candidates:
        if digests_match(digest, candidate_digest):
            matched = value
    return matched
