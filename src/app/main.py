"""FastAPI application entrypoint for the auth shape lab."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.requests import Request
from fastapi.responses import JSONResponse
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError

from app.api.deps import AppServices
from app.api.routes_features import router as features_router
from app.api.routes_feedback import router as feedback_router
from app.api.routes_health import router as health_router
from app.api.routes_models import router as models_router
from app.api.routes_query import router as query_router
from app.api.routes_synthetic import router as synthetic_router
from app.core.config import Settings
from app.core.logging import configure_logging
from app.storage.db import build_mongo_client
from app.storage.parquet import ParquetStore
from app.storage.repositories import MongoMetadataRepository

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create a fully wired FastAPI app with storage and compute dependencies."""

    runtime_settings = settings or Settings.from_env()
    runtime_settings.ensure_dirs()
    configure_logging(runtime_settings.log_level)

    client = build_mongo_client(runtime_settings.mongo_uri)
    metadata = MongoMetadataRepository(client=client, db_name=runtime_settings.mongo_db)
    parquet = ParquetStore(runtime_settings.data_dir)

    app = FastAPI(title="Auth Shape Lab", version="0.1.0")
    app.state.services = AppServices(settings=runtime_settings, metadata=metadata, parquet=parquet)

    @app.exception_handler(ServerSelectionTimeoutError)
    async def mongo_unavailable_handler(
        _request: Request,
        exc: ServerSelectionTimeoutError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": f"MongoDB unavailable: {exc}"},
        )

    @app.exception_handler(PyMongoError)
    async def mongo_error_handler(_request: Request, exc: PyMongoError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"detail": f"MongoDB error: {exc}"},
        )

    @app.on_event("startup")
    async def verify_mongo_on_startup() -> None:
        try:
            metadata.health_ping()
            logger.info("MongoDB connectivity check passed")
        except Exception:
            logger.exception("MongoDB connectivity check failed at startup")

    app.include_router(health_router)
    app.include_router(synthetic_router)
    app.include_router(features_router)
    app.include_router(models_router)
    app.include_router(feedback_router)
    app.include_router(query_router)

    return app


app = create_app()
