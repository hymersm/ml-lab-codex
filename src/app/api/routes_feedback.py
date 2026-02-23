"""Feedback endpoints for labeling and baseline promotion retraining."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.deps import AppServices, get_services
from app.api.schemas import LabelRequest, LabelResponse, PromoteRequest, PromoteResponse
from app.models.registry import current_git_commit, save_artifact
from app.models.train import TrainConfig, train_isolation_forest
from app.normalize.schema import RunLabel

router = APIRouter(prefix="/feedback", tags=["feedback"])


def _now() -> datetime:
    return datetime.now(UTC)


@router.post("/label", response_model=LabelResponse)
def label_windows(
    request: LabelRequest,
    services: AppServices = Depends(get_services),
) -> LabelResponse:
    run = services.metadata.get_run(request.run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

    services.metadata.upsert_labels(
        run_id=request.run_id,
        window_ids=request.window_ids,
        label=request.label.value,
        comment=request.comment,
    )
    counts = services.metadata.get_label_counts(request.run_id)

    return LabelResponse(
        run_id=request.run_id,
        updated=len(request.window_ids),
        counts=counts,
    )


@router.post("/promote", response_model=PromoteResponse)
def promote_to_baseline(
    request: PromoteRequest,
    services: AppServices = Depends(get_services),
) -> PromoteResponse:
    model = services.metadata.get_model(request.model_id)
    if model is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found")

    run = services.metadata.get_run(request.run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

    labels = services.metadata.get_labels_for_run(request.run_id)
    not_accepted = [
        wid
        for wid in request.window_ids
        if labels.get(wid, {}).get("label") != RunLabel.ACCEPTED_BASELINE.value
    ]
    if not_accepted:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Windows must be labeled ACCEPTED_BASELINE first: {not_accepted}",
        )

    feature_set_id = str(model["feature_set_id"])
    features = services.parquet.read_features(feature_set_id)

    previous_accepted = set(model.get("accepted_window_ids", []))
    accepted = sorted(previous_accepted.union(set(request.window_ids)))
    params = model.get("params", {})

    train_config = TrainConfig(
        model_type=str(model["model_type"]),
        seed=int(model.get("seed", 42)),
        contamination=float(params.get("contamination", 0.01)),
        n_estimators=int(params.get("n_estimators", 200)),
        segment_by_actor_type="actor_type" in model.get("segment_by", ["actor_type"]),
        accepted_window_ids=tuple(accepted),
    )

    artifact, summary = train_isolation_forest(features=features, config=train_config)
    new_model_id = str(uuid4())
    model_path = services.parquet.model_path(new_model_id)
    save_artifact(model_path, artifact)

    services.metadata.create_model(
        new_model_id,
        {
            "model_id": new_model_id,
            "feature_set_id": feature_set_id,
            "model_type": model["model_type"],
            "segment_by": model.get("segment_by", ["actor_type"]),
            "params": params,
            "seed": int(model.get("seed", 42)),
            "accepted_window_ids": accepted,
            "feature_columns": list(artifact["feature_columns"]),
            "summary": summary,
            "metrics": summary.get("metrics", {}),
            "model_path": str(model_path),
            "git_commit": current_git_commit(),
            "parent_model_id": request.model_id,
            "created_at": _now(),
            "training_range": model.get("training_range", {}),
        },
    )

    promotion_id = str(uuid4())
    services.metadata.create_promotion(
        promotion_id,
        {
            "promotion_id": promotion_id,
            "run_id": request.run_id,
            "old_model_id": request.model_id,
            "new_model_id": new_model_id,
            "new_model_parent_id": request.model_id,
            "window_ids": request.window_ids,
            "accepted_window_count": len(accepted),
            "created_at": _now(),
        },
    )

    return PromoteResponse(
        new_model_id=new_model_id,
        accepted_window_count=len(accepted),
        summary={
            "promotion_id": promotion_id,
            "retrained_with_windows": request.window_ids,
            "training_metrics": summary.get("metrics", {}),
        },
    )
