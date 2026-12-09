"""Helpers that keep embeddings from different models apart."""

from __future__ import annotations

from collections.abc import Iterable

from app.exceptions import ModelMismatchError


def identity_of(engine: object) -> tuple[str | None, str | None]:
    """Return ``(model_id, model_version)`` from an engine, if it is loaded."""
    info = getattr(engine, "info", None)
    if info is None:
        return None, None
    model_id = getattr(info, "model_id", None) or None
    model_version = getattr(info, "model_version", None) or None
    return model_id, model_version


def ensure_active_model(active_model_id: str | None, supplied: Iterable[str | None]) -> None:
    """Reject stored embeddings that name a different model than the one loaded.

    Missing ids are allowed so v1 callers that never stored a model id keep working.
    """
    if not active_model_id:
        return
    rejected = sorted({value for value in supplied if value and value != active_model_id})
    if not rejected:
        return
    raise ModelMismatchError(
        "Refusing to compare an embedding produced by a different model.",
        details={"active_model_id": active_model_id, "rejected_model_ids": rejected},
    )


def ensure_same_model(model_id_a: str | None, model_id_b: str | None) -> str | None:
    """Reject a pair of vectors that declare different model ids.

    Returns the shared id when one or both sides declare the same id.
    """
    if model_id_a and model_id_b and model_id_a != model_id_b:
        raise ModelMismatchError(
            "Refusing to compare embeddings from different models.",
            details={"model_id_a": model_id_a, "model_id_b": model_id_b},
        )
    return model_id_a or model_id_b
