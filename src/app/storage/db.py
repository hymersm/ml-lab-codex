"""Mongo client factory helpers used by metadata repositories."""

from __future__ import annotations

from typing import Any

from pymongo import MongoClient


def build_mongo_client(uri: str) -> Any:
    """Return a Mongo-compatible client.

    A `mongomock://` URI creates an in-memory MongoDB emulator, which keeps tests
    fully in-process and offline while preserving Mongo collection semantics.
    """

    if uri.startswith("mongomock://"):
        import mongomock

        return mongomock.MongoClient()

    return MongoClient(uri, serverSelectionTimeoutMS=2_000)
