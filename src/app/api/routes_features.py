"""Feature extraction endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import AppServices, get_services
from app.api.schemas import BuildFeaturesRequest, BuildFeaturesResponse
from app.features.windows import build_window_features

router = APIRouter(prefix="/features", tags=["features"])


def _now() -> datetime:
    return datetime.now(UTC)


@router.post("/build", response_model=BuildFeaturesResponse)
def build_features(
    request: BuildFeaturesRequest,
    services: AppServices = Depends(get_services),
) -> BuildFeaturesResponse:
    dataset = services.metadata.get_dataset(request.dataset_id)
    if dataset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found")

    events = services.parquet.read_events(request.dataset_id)
    features = build_window_features(events, window_size_minutes=request.window_size_minutes)

    feature_set_id = str(uuid4())
    features_path = services.parquet.write_features(feature_set_id, features)
    services.metadata.create_feature_set(
        feature_set_id,
        {
            "feature_set_id": feature_set_id,
            "dataset_id": request.dataset_id,
            "window_size_minutes": request.window_size_minutes,
            "row_count": int(len(features)),
            "features_path": str(features_path),
            "seed": int(dataset.get("seed", 42)),
            "created_at": _now(),
        },
    )

    return BuildFeaturesResponse(
        feature_set_id=feature_set_id,
        row_count=int(len(features)),
        features_path=str(features_path),
    )
