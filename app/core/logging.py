"""Centralized logging setup."""

from __future__ import annotations

import logging
import sys
from logging import Logger

from app.core.audit import configure_audit_logging

_FORMAT = "%(asctime)s %(levelname)-8s [%(name)s] %(message)s"
_DATEFMT = "%Y-%m-%dT%H:%M:%S%z"


def configure_logging(level: str = "INFO") -> None:
    """Configure the root logger with a consistent stdout handler.

    Safe to call multiple times; existing handlers are replaced.
    """
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)

    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=_FORMAT, datefmt=_DATEFMT))
    root.addHandler(handler)
    root.setLevel(level.upper())
    configure_audit_logging()

    # Silence overly chatty third-party loggers unless explicitly at DEBUG.
    if level.upper() != "DEBUG":
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("multipart.multipart").setLevel(logging.WARNING)


def get_logger(name: str) -> Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
