"""Model training and scoring unit tests."""

from __future__ import annotations

import pandas as pd

from app.features.windows import build_window_features
from app.models.score import ThresholdConfig, score_features
from app.models.train import TrainConfig, train_isolation_forest
from app.synthetic.generator import GenerateConfig, generate_events
from app.synthetic.injectors import inject


def test_train_and_score_pipeline_returns_artifacts_and_summary() -> None:
    events = generate_events(
        GenerateConfig(
            tenants=1,
            users_per_tenant=10,
            services_per_tenant=4,
            days=5,
            seed=123,
        ),
    )
    injected = inject(
        frame=events,
        injector_type="refresh_storm",
        params={"rate_multiplier": 10, "duration_hours": 4, "start_day": 2},
        seed=123,
    )
    events = pd.concat([events.copy(), injected], ignore_index=True)

    features = build_window_features(events, window_size_minutes=15)

    artifact, summary = train_isolation_forest(
        features,
        TrainConfig(
            model_type="isolation_forest",
            seed=123,
            contamination=0.02,
            n_estimators=150,
            segment_by_actor_type=True,
        ),
    )

    assert "models" in artifact
    assert "feature_columns" in artifact
    assert "segments" in summary

    scored, score_summary = score_features(
        features,
        artifact,
        threshold=ThresholdConfig(method="quantile", value=0.98),
    )

    assert len(scored) == len(features)
    assert "reason_codes" in scored.columns
    assert score_summary["rows"] == len(features)
