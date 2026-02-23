"""FastAPI dependency helpers for accessing shared application services."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from fastapi import Request

from app.core.config import Settings
from app.storage.parquet import ParquetStore
from app.storage.repositories import MongoMetadataRepository


@dataclass(frozen=True)
class AppServices:
    """Container of process-level services used by route handlers."""

    settings: Settings
    metadata: MongoMetadataRepository
    parquet: ParquetStore


def get_services(request: Request) -> AppServices:
    services = getattr(request.app.state, "services", None)
    if services is None:
        raise RuntimeError("Application services are not initialized")
    return cast(AppServices, services)
