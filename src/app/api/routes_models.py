"""Model train/score/anomaly retrieval endpoints."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.deps import AppServices, get_services
from app.api.schemas import (
    AnomaliesResponse,
    ScoredWindow,
    ScoreRequest,
    ScoreResponse,
    TrainRequest,
    TrainResponse,
)
from app.explain.reasons import parse_reason_codes
from app.models.drift import compute_drift
from app.models.registry import current_git_commit, load_artifact, save_artifact
from app.models.score import ThresholdConfig as ScoreThresholdConfig
from app.models.score import score_features
from app.models.train import TrainConfig, train_isolation_forest
from app.normalize.schema import RunLabel

router = APIRouter(tags=["models"])


def _now() -> datetime:
    return datetime.now(UTC)


def _scored_windows(
    frame: pd.DataFrame,
    labels_by_window: dict[str, str] | None = None,
    limit: int = 50,
) -> list[ScoredWindow]:
    labels_by_window = labels_by_window or {}
    windows: list[ScoredWindow] = []

    for row in frame.head(limit).itertuples(index=False):
        label_value = labels_by_window.get(str(row.window_id), str(getattr(row, "label", "UNREVIEWED")))
        windows.append(
            ScoredWindow(
                window_id=str(row.window_id),
                actor_id=str(row.actor_id),
                actor_type=str(row.actor_type),
                window_start=pd.Timestamp(row.window_start).to_pydatetime(),
                anomaly_score=float(row.anomaly_score),
                is_anomaly=int(row.is_anomaly),
                reason_codes=parse_reason_codes(str(row.reason_codes)),
                label=RunLabel(label_value),
            )
        )

    return windows


@router.post("/model/train", response_model=TrainResponse)
def train_model(
    request: TrainRequest,
    services: AppServices = Depends(get_services),
) -> TrainResponse:
    feature_set = services.metadata.get_feature_set(request.feature_set_id)
    if feature_set is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feature set not found")

    features = services.parquet.read_features(request.feature_set_id)
    if request.model_type != "isolation_forest":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported model_type")

    train_config = TrainConfig(
        model_type=request.model_type,
        seed=request.seed,
        contamination=request.params.contamination,
        n_estimators=request.params.n_estimators,
        segment_by_actor_type="actor_type" in request.segment_by,
        accepted_window_ids=tuple(sorted(set(request.accepted_window_ids))),
    )

    artifact, summary = train_isolation_forest(features=features, config=train_config)

    model_id = str(uuid4())
    model_path = services.parquet.model_path(model_id)
    save_artifact(model_path, artifact)

    services.metadata.create_model(
        model_id,
        {
            "model_id": model_id,
            "feature_set_id": request.feature_set_id,
            "model_type": request.model_type,
            "segment_by": request.segment_by,
            "params": request.params.model_dump(),
            "seed": request.seed,
            "accepted_window_ids": sorted(set(request.accepted_window_ids)),
            "feature_columns": list(artifact["feature_columns"]),
            "summary": summary,
            "metrics": summary.get("metrics", {}),
            "model_path": str(model_path),
            "git_commit": current_git_commit(),
            "parent_model_id": request.parent_model_id,
            "created_at": _now(),
            "training_range": {
                "feature_set_id": request.feature_set_id,
                "rows": int(len(features)),
                "window_size_minutes": int(feature_set["window_size_minutes"]),
            },
        },
    )

    return TrainResponse(
        model_id=model_id,
        metrics=summary.get("metrics", {}),
        summary=summary,
    )


@router.post("/model/score", response_model=ScoreResponse)
def score_model(
    request: ScoreRequest,
    services: AppServices = Depends(get_services),
) -> ScoreResponse:
    model = services.metadata.get_model(request.model_id)
    if model is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found")

    feature_set = services.metadata.get_feature_set(request.feature_set_id)
    if feature_set is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feature set not found")

    artifact = load_artifact(path=services.parquet.model_path(request.model_id))
    scoring_features = services.parquet.read_features(request.feature_set_id)
    threshold = ScoreThresholdConfig(method=request.threshold.method.value, value=request.threshold.value)
    scored, summary = score_features(
        features=scoring_features,
        artifact=artifact,
        threshold=threshold,
    )

    baseline_feature_set_id = str(model["feature_set_id"])
    baseline_features = services.parquet.read_features(baseline_feature_set_id)
    drift = compute_drift(
        baseline=baseline_features,
        scoring=scoring_features,
        feature_columns=list(artifact["feature_columns"]),
        segment_field=artifact.get("segment_field"),
    )

    run_id = str(uuid4())
    scored_path = services.parquet.write_scored(run_id, scored)
    services.metadata.create_run(
        run_id,
        {
            "run_id": run_id,
            "model_id": request.model_id,
            "feature_set_id": request.feature_set_id,
            "scored_path": str(scored_path),
            "summary": summary,
            "drift": drift,
            "threshold": request.threshold.model_dump(),
            "created_at": _now(),
        },
    )

    anomalies = scored[scored["is_anomaly"] == 1]
    return ScoreResponse(
        run_id=run_id,
        anomalies=_scored_windows(anomalies, limit=request.top_n),
        summary=summary,
        drift=drift,
    )


@router.get("/runs/{run_id}/anomalies", response_model=AnomaliesResponse)
def list_run_anomalies(
    run_id: str,
    actor_type: str | None = Query(default=None),
    actor_id: str | None = Query(default=None),
    min_score: float = Query(default=0.0),
    label: RunLabel | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    services: AppServices = Depends(get_services),
) -> AnomaliesResponse:
    run = services.metadata.get_run(run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found")

    scored = services.parquet.read_scored(run_id)
    scored = scored[scored["is_anomaly"] == 1].copy()

    labels = services.metadata.get_labels_for_run(run_id)
    scored["label"] = scored["window_id"].map(
        lambda wid: labels.get(str(wid), {}).get("label", RunLabel.UNREVIEWED.value),
    )

    if actor_type is not None:
        scored = scored[scored["actor_type"] == actor_type]
    if actor_id is not None:
        scored = scored[scored["actor_id"] == actor_id]
    scored = scored[scored["anomaly_score"] >= min_score]
    if label is not None:
        scored = scored[scored["label"] == label.value]

    scored.sort_values("anomaly_score", ascending=False, inplace=True)
    labels_by_window = {wid: payload["label"] for wid, payload in labels.items()}

    return AnomaliesResponse(
        run_id=run_id,
        anomalies=_scored_windows(scored, labels_by_window=labels_by_window, limit=limit),
    )
