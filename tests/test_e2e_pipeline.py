"""In-process end-to-end pipeline test with no network dependency."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_e2e_generate_to_promote_flow(app_client: TestClient) -> None:
    generate = app_client.post(
        "/synthetic/generate",
        json={
            "tenants": 1,
            "users_per_tenant": 25,
            "services_per_tenant": 8,
            "days": 12,
            "scenario": "baseline_v1",
            "seed": 42,
        },
    )
    assert generate.status_code == 200
    dataset_id = generate.json()["dataset_id"]

    inject = app_client.post(
        "/synthetic/inject",
        json={
            "dataset_id": dataset_id,
            "injector_type": "refresh_storm",
            "params": {"rate_multiplier": 12, "start_day": 9, "duration_hours": 6},
            "seed": 42,
        },
    )
    assert inject.status_code == 200
    assert inject.json()["added_events"] > 0

    features = app_client.post(
        "/features/build",
        json={"dataset_id": dataset_id, "window_size_minutes": 15},
    )
    assert features.status_code == 200
    feature_set_id = features.json()["feature_set_id"]

    train = app_client.post(
        "/model/train",
        json={
            "feature_set_id": feature_set_id,
            "model_type": "isolation_forest",
            "segment_by": ["actor_type"],
            "params": {"n_estimators": 200, "contamination": 0.02},
            "seed": 42,
        },
    )
    assert train.status_code == 200
    model_id = train.json()["model_id"]

    score = app_client.post(
        "/model/score",
        json={
            "model_id": model_id,
            "feature_set_id": feature_set_id,
            "threshold": {"method": "quantile", "value": 0.98},
            "top_n": 50,
        },
    )
    assert score.status_code == 200
    score_payload = score.json()
    assert score_payload["summary"]["anomaly_count"] > 0
    assert len(score_payload["anomalies"]) > 0

    run_id = score_payload["run_id"]
    promoted_window_id = score_payload["anomalies"][0]["window_id"]

    label = app_client.post(
        "/feedback/label",
        json={
            "run_id": run_id,
            "window_ids": [promoted_window_id],
            "label": "ACCEPTED_BASELINE",
            "comment": "Expected new refresh cadence",
        },
    )
    assert label.status_code == 200

    promote = app_client.post(
        "/feedback/promote",
        json={
            "model_id": model_id,
            "run_id": run_id,
            "window_ids": [promoted_window_id],
        },
    )
    assert promote.status_code == 200
    promoted_model_id = promote.json()["new_model_id"]

    score_after = app_client.post(
        "/model/score",
        json={
            "model_id": promoted_model_id,
            "feature_set_id": feature_set_id,
            "threshold": {"method": "quantile", "value": 0.98},
            "top_n": 100,
        },
    )
    assert score_after.status_code == 200
    second_run_id = score_after.json()["run_id"]

    anomalies_after = app_client.get(f"/runs/{second_run_id}/anomalies?limit=500")
    assert anomalies_after.status_code == 200
    anomaly_ids_after = {item["window_id"] for item in anomalies_after.json()["anomalies"]}

    assert promoted_window_id not in anomaly_ids_after
