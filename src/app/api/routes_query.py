"""Exploration endpoints for actor behavior shape inspection."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import AppServices, get_services
from app.api.schemas import ActorShapeResponse
from app.features.feature_defs import WINDOW_FEATURE_COLUMNS

router = APIRouter(tags=["query"])


@router.get("/actors/{actor_id}/shape", response_model=ActorShapeResponse)
def actor_shape(
    actor_id: str,
    services: AppServices = Depends(get_services),
) -> ActorShapeResponse:
    feature_set = services.metadata.latest_feature_set()
    if feature_set is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No feature sets found")

    frame = services.parquet.read_features(str(feature_set["feature_set_id"]))
    actor_frame = frame[frame["actor_id"] == actor_id].copy()
    if actor_frame.empty:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Actor not found")

    actor_frame.sort_values("window_start", inplace=True)
    baseline = actor_frame[WINDOW_FEATURE_COLUMNS].median().to_dict()
    latest = actor_frame.iloc[-1]
    latest_delta = {
        feature: float(latest[feature]) - float(baseline[feature])
        for feature in WINDOW_FEATURE_COLUMNS
    }

    recent = actor_frame.tail(10)[["window_id", "window_start", *WINDOW_FEATURE_COLUMNS]]
    recent_windows = recent.to_dict(orient="records")

    return ActorShapeResponse(
        actor_id=actor_id,
        feature_set_id=str(feature_set["feature_set_id"]),
        baseline_median={k: float(v) for k, v in baseline.items()},
        latest_delta=latest_delta,
        recent_windows=recent_windows,
    )
