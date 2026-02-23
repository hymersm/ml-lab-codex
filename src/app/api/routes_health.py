"""Health-check endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppServices, get_services
from app.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(services: AppServices = Depends(get_services)) -> HealthResponse:
    mongo_ok = False
    try:
        mongo_ok = services.metadata.health_ping()
    except Exception:  # pragma: no cover - defensive for unhealthy infrastructure
        mongo_ok = False

    status = "ok" if mongo_ok else "degraded"
    return HealthResponse(status=status, mongo_ok=mongo_ok)
