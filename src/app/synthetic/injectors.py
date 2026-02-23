"""Deterministic anomaly injectors for synthetic auth datasets."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.normalize.schema import ActorType, EventType, GrantType, Outcome


def _id(rng: np.random.Generator) -> str:
    return f"evt-{int(rng.integers(0, 2**62)):016x}"


def _trace(rng: np.random.Generator) -> str:
    return f"trace-{int(rng.integers(0, 2**62)):016x}"


def _dataset_start(frame: pd.DataFrame) -> pd.Timestamp:
    return pd.to_datetime(frame["timestamp"]).min()


def inject(
    frame: pd.DataFrame,
    injector_type: str,
    params: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    """Inject anomalies into an existing event dataframe and return only injected rows."""

    rng = np.random.default_rng(seed)
    injector = injector_type.lower()
    if injector == "refresh_storm":
        return _inject_refresh_storm(frame, params, rng)
    if injector == "credential_stuffing":
        return _inject_credential_stuffing(frame, params, rng)
    if injector == "impossible_travel":
        return _inject_impossible_travel(frame, params, rng)

    raise ValueError(f"Unsupported injector_type: {injector_type}")


def _inject_refresh_storm(
    frame: pd.DataFrame,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    services = frame[frame["actor_type"] == ActorType.SERVICE.value]["actor_id"].unique()
    if len(services) == 0:
        return pd.DataFrame(columns=frame.columns)

    service_count = int(params.get("service_count", min(3, len(services))))
    rate_multiplier = int(params.get("rate_multiplier", 8))
    start_day = int(params.get("start_day", 0))
    duration_hours = int(params.get("duration_hours", 4))

    chosen = np.sort(rng.choice(services, size=min(service_count, len(services)), replace=False))
    start = _dataset_start(frame) + timedelta(days=start_day)
    rows: list[dict[str, Any]] = []

    for actor_id in chosen:
        actor_base = frame[(frame["actor_id"] == actor_id)].iloc[0]
        per_hour = max(2, rate_multiplier * 4)
        for hour in range(duration_hours):
            hour_start = start + timedelta(hours=hour)
            for _ in range(per_hour):
                ts = hour_start + timedelta(minutes=int(rng.integers(0, 60)))
                rows.append(
                    {
                        "event_id": _id(rng),
                        "timestamp": ts,
                        "tenant_id": actor_base["tenant_id"],
                        "event_type": EventType.TOKEN_REFRESH.value,
                        "actor_type": ActorType.SERVICE.value,
                        "actor_id": actor_id,
                        "client_id": actor_base["client_id"],
                        "app_id": actor_base["app_id"],
                        "audience": actor_base["audience"],
                        "scopes": actor_base["scopes"],
                        "grant_type": GrantType.REFRESH_TOKEN.value,
                        "ip": actor_base["ip"],
                        "asn": actor_base.get("asn"),
                        "country": actor_base.get("country"),
                        "user_agent": actor_base.get("user_agent"),
                        "device_id": actor_base.get("device_id"),
                        "mfa_used": False,
                        "step_up": False,
                        "outcome": Outcome.SUCCESS.value,
                        "failure_reason": None,
                        "risk_score": float(min(1.0, max(0.0, 0.82 + rng.normal(0.0, 0.05)))),
                        "lat": actor_base.get("lat"),
                        "lon": actor_base.get("lon"),
                        "trace_id": _trace(rng),
                        "metadata": {"source": "injector", "injector_type": "refresh_storm"},
                        "is_injected_anomaly": True,
                        "anomaly_type": "refresh_storm",
                    }
                )

    injected = pd.DataFrame.from_records(rows)
    if injected.empty:
        return pd.DataFrame(columns=frame.columns)
    injected["timestamp"] = pd.to_datetime(injected["timestamp"], utc=True)
    return injected


def _inject_credential_stuffing(
    frame: pd.DataFrame,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    humans = frame[frame["actor_type"] == ActorType.HUMAN.value]["actor_id"].unique()
    if len(humans) == 0:
        return pd.DataFrame(columns=frame.columns)

    actor_id = str(rng.choice(humans))
    target_row = frame[frame["actor_id"] == actor_id].iloc[0]
    burst = int(params.get("burst", 75))
    start_day = int(params.get("start_day", 0))
    start = _dataset_start(frame) + timedelta(days=start_day)

    rows: list[dict[str, Any]] = []
    for _ in range(burst):
        ts = start + timedelta(minutes=int(rng.integers(0, 120)))
        rows.append(
            {
                "event_id": _id(rng),
                "timestamp": ts,
                "tenant_id": target_row["tenant_id"],
                "event_type": EventType.SIGN_IN.value,
                "actor_type": ActorType.HUMAN.value,
                "actor_id": actor_id,
                "client_id": target_row["client_id"],
                "app_id": target_row["app_id"],
                "audience": target_row["audience"],
                "scopes": target_row["scopes"],
                "grant_type": GrantType.AUTHORIZATION_CODE.value,
                "ip": f"172.16.{int(rng.integers(1, 250))}.{int(rng.integers(2, 250))}",
                "asn": int(rng.integers(1_000, 65_000)),
                "country": str(rng.choice(np.array(["US", "GB", "DE", "BR", "JP"]))),
                "user_agent": f"badbot/{int(rng.integers(1, 9))}.0",
                "device_id": None,
                "mfa_used": False,
                "step_up": False,
                "outcome": Outcome.FAILURE.value,
                "failure_reason": "invalid_password",
                "risk_score": float(min(1.0, max(0.0, 0.93 + rng.normal(0.0, 0.04)))),
                "lat": None,
                "lon": None,
                "trace_id": _trace(rng),
                "metadata": {"source": "injector", "injector_type": "credential_stuffing"},
                "is_injected_anomaly": True,
                "anomaly_type": "credential_stuffing",
            }
        )

    injected = pd.DataFrame.from_records(rows)
    if injected.empty:
        return pd.DataFrame(columns=frame.columns)
    injected["timestamp"] = pd.to_datetime(injected["timestamp"], utc=True)
    return injected


def _inject_impossible_travel(
    frame: pd.DataFrame,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> pd.DataFrame:
    humans = frame[frame["actor_type"] == ActorType.HUMAN.value]["actor_id"].unique()
    if len(humans) == 0:
        return pd.DataFrame(columns=frame.columns)

    actor_id = str(rng.choice(humans))
    actor_base = frame[frame["actor_id"] == actor_id].iloc[0]
    start_day = int(params.get("start_day", 0))
    start = _dataset_start(frame) + timedelta(days=start_day)

    countries = ["US", "DE", "IN", "AU"]
    c1, c2 = rng.choice(np.array(countries), size=2, replace=False)

    rows: list[dict[str, Any]] = []
    for idx, country in enumerate((str(c1), str(c2))):
        rows.append(
            {
                "event_id": _id(rng),
                "timestamp": start + timedelta(minutes=idx * 20),
                "tenant_id": actor_base["tenant_id"],
                "event_type": EventType.SIGN_IN.value,
                "actor_type": ActorType.HUMAN.value,
                "actor_id": actor_id,
                "client_id": actor_base["client_id"],
                "app_id": actor_base["app_id"],
                "audience": actor_base["audience"],
                "scopes": actor_base["scopes"],
                "grant_type": GrantType.AUTHORIZATION_CODE.value,
                "ip": f"198.51.100.{int(rng.integers(5, 230))}",
                "asn": int(rng.integers(1_000, 65_000)),
                "country": country,
                "user_agent": actor_base.get("user_agent"),
                "device_id": actor_base.get("device_id"),
                "mfa_used": False,
                "step_up": False,
                "outcome": Outcome.SUCCESS.value,
                "failure_reason": None,
                "risk_score": float(min(1.0, max(0.0, 0.87 + rng.normal(0.0, 0.05)))),
                "lat": None,
                "lon": None,
                "trace_id": _trace(rng),
                "metadata": {"source": "injector", "injector_type": "impossible_travel"},
                "is_injected_anomaly": True,
                "anomaly_type": "impossible_travel",
            }
        )

    injected = pd.DataFrame.from_records(rows)
    if injected.empty:
        return pd.DataFrame(columns=frame.columns)
    injected["timestamp"] = pd.to_datetime(injected["timestamp"], utc=True)
    return injected
