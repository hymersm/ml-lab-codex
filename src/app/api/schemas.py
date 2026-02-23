"""Pydantic request/response schemas for public API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.normalize.schema import RunLabel, ThresholdMethod


class HealthResponse(BaseModel):
    status: str
    mongo_ok: bool


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenants: int = Field(gt=0)
    users_per_tenant: int = Field(gt=0)
    services_per_tenant: int = Field(gt=0)
    days: int = Field(gt=0)
    scenario: str = "baseline_v1"
    seed: int = 42


class GenerateResponse(BaseModel):
    dataset_id: str
    event_count: int
    events_path: str
    seed: int


class InjectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    injector_type: str
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int | None = None


class InjectResponse(BaseModel):
    dataset_id: str
    injection_id: str
    added_events: int
    total_events: int


class BuildFeaturesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    window_size_minutes: int = Field(gt=0)


class BuildFeaturesResponse(BaseModel):
    feature_set_id: str
    row_count: int
    features_path: str


class TrainParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n_estimators: int = Field(default=200, ge=10, le=1000)
    contamination: float = Field(default=0.01, gt=0.0, lt=0.5)


class TrainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_set_id: str
    model_type: Literal["isolation_forest"] = "isolation_forest"
    segment_by: list[str] = Field(default_factory=lambda: ["actor_type"])
    params: TrainParams = Field(default_factory=TrainParams)
    seed: int = 42
    accepted_window_ids: list[str] = Field(default_factory=list)
    parent_model_id: str | None = None


class TrainResponse(BaseModel):
    model_id: str
    metrics: dict[str, Any]
    summary: dict[str, Any]


class ThresholdConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: ThresholdMethod = ThresholdMethod.QUANTILE
    value: float = 0.99

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: float, info: Any) -> float:
        method = info.data.get("method")
        if method == ThresholdMethod.QUANTILE and not (0.0 < value < 1.0):
            raise ValueError("Quantile threshold must be between 0 and 1")
        if method == ThresholdMethod.ABSOLUTE and value < 0.0:
            raise ValueError("Absolute threshold must be non-negative")
        return value


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    feature_set_id: str
    threshold: ThresholdConfig = Field(default_factory=ThresholdConfig)
    top_n: int = Field(default=50, gt=0, le=500)


class ScoredWindow(BaseModel):
    window_id: str
    actor_id: str
    actor_type: str
    window_start: datetime
    anomaly_score: float
    is_anomaly: int
    reason_codes: list[str]
    label: RunLabel


class ScoreResponse(BaseModel):
    run_id: str
    anomalies: list[ScoredWindow]
    summary: dict[str, Any]
    drift: dict[str, Any]


class AnomaliesResponse(BaseModel):
    run_id: str
    anomalies: list[ScoredWindow]


class LabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    window_ids: list[str] = Field(min_length=1)
    label: RunLabel
    comment: str | None = None

    @field_validator("label")
    @classmethod
    def only_feedback_labels(cls, value: RunLabel) -> RunLabel:
        if value == RunLabel.UNREVIEWED:
            raise ValueError("UNREVIEWED is not a valid feedback label")
        return value


class LabelResponse(BaseModel):
    run_id: str
    updated: int
    counts: dict[str, int]


class PromoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    run_id: str
    window_ids: list[str] = Field(min_length=1)


class PromoteResponse(BaseModel):
    new_model_id: str
    accepted_window_count: int
    summary: dict[str, Any]


class ActorShapeResponse(BaseModel):
    actor_id: str
    feature_set_id: str
    baseline_median: dict[str, float]
    latest_delta: dict[str, float]
    recent_windows: list[dict[str, Any]]
