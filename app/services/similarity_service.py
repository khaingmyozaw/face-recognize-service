"""Cosine-similarity utilities for embedding comparison."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.exceptions import InvalidEmbeddingError


def _to_array(values: Sequence[float], *, name: str) -> np.ndarray:
    if not values:
        raise InvalidEmbeddingError(f"{name} is empty.")
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim != 1:
        raise InvalidEmbeddingError(f"{name} must be a 1-D vector.")
    if not np.isfinite(arr).all():
        raise InvalidEmbeddingError(f"{name} contains non-finite values.")
    return arr


def _normalize(vec: np.ndarray, *, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise InvalidEmbeddingError(f"{name} has zero norm.")
    return vec / norm


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two 1-D vectors (returns value in [-1, 1])."""
    va = _normalize(_to_array(a, name="embedding_a"), name="embedding_a")
    vb = _normalize(_to_array(b, name="embedding_b"), name="embedding_b")
    if va.shape != vb.shape:
        raise InvalidEmbeddingError(
            f"Embedding dimension mismatch: {va.shape[0]} vs {vb.shape[0]}."
        )
    return float(np.clip(np.dot(va, vb), -1.0, 1.0))


def rank_candidates(
    query: Sequence[float],
    candidates: Sequence[tuple[str, Sequence[float]]],
    *,
    top_k: int,
    threshold: float,
) -> list[tuple[str, float, bool]]:
    """Return the top-K (user_id, similarity, is_match) tuples sorted desc."""
    if top_k <= 0:
        return []
    q = _normalize(_to_array(query, name="query embedding"), name="query embedding")

    scored: list[tuple[str, float, bool]] = []
    expected_dim = q.shape[0]
    for user_id, emb in candidates:
        vec = _to_array(emb, name=f"candidate '{user_id}' embedding")
        if vec.shape[0] != expected_dim:
            raise InvalidEmbeddingError(
                f"Candidate '{user_id}' has dim {vec.shape[0]}, expected {expected_dim}.",
            )
        norm = _normalize(vec, name=f"candidate '{user_id}' embedding")
        sim = float(np.clip(np.dot(q, norm), -1.0, 1.0))
        scored.append((user_id, sim, sim >= threshold))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]
