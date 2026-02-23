"""Feature extraction tests."""

from __future__ import annotations

from app.features.feature_defs import WINDOW_FEATURE_COLUMNS
from app.features.windows import build_window_features
from app.synthetic.generator import GenerateConfig, generate_events


def test_window_feature_builder_returns_expected_columns() -> None:
    events = generate_events(
        GenerateConfig(
            tenants=1,
            users_per_tenant=6,
            services_per_tenant=2,
            days=3,
            seed=11,
        ),
    )

    features = build_window_features(events, window_size_minutes=15)

    assert len(features) > 0
    assert {"window_id", "actor_id", "actor_type", "window_start", "window_end"}.issubset(
        features.columns,
    )
    for col in WINDOW_FEATURE_COLUMNS:
        assert col in features.columns

    assert int(features["event_count"].sum()) == int(len(events))
    assert int(features["has_anomaly"].sum()) == 0
