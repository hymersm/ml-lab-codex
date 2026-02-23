"""Logging setup for the auth shape lab application."""

from __future__ import annotations

import logging


def configure_logging(level: str) -> None:
    """Configure process-wide logging once at app startup."""

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
