"""Window feature extraction for auth behavior anomaly detection."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pandas as pd

from app.features.feature_defs import WINDOW_FEATURE_COLUMNS


def _entropy(series: pd.Series) -> float:
    values = series.dropna().astype(str)
    if values.empty:
        return 0.0
    probs = values.value_counts(normalize=True)
    return float(-(probs * np.log2(probs)).sum())


def _window_id(
    tenant_id: str,
    actor_id: str,
    actor_type: str,
    window_start: pd.Timestamp,
    window_size_minutes: int,
) -> str:
    raw = f"{tenant_id}|{actor_id}|{actor_type}|{window_start.isoformat()}|{window_size_minutes}"
    digest = hashlib.sha1(raw.encode("utf-8"), usedforsecurity=False).hexdigest()  # noqa: S324
    return f"win-{digest}"


def build_window_features(events: pd.DataFrame, window_size_minutes: int) -> pd.DataFrame:
    """Aggregate event records into per-actor time-window features.

    This method intentionally computes both activity volumes and behavioral shape
    features (entropy/novelty/risk) so model scoring and reason-code generation
    remain interpretable.
    """

    if events.empty:
        return pd.DataFrame()

    frame = events.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame.sort_values(["tenant_id", "actor_id", "timestamp"], inplace=True)
    frame.reset_index(drop=True, inplace=True)

    frame["new_ip_flag"] = (~frame.duplicated(subset=["actor_id", "ip"])).astype(int)
    frame["new_country_flag"] = (~frame.duplicated(subset=["actor_id", "country"])).astype(int)

    prev_country = frame.groupby("actor_id")["country"].shift(1)
    prev_ts = frame.groupby("actor_id")["timestamp"].shift(1)
    delta_hours = (frame["timestamp"] - prev_ts).dt.total_seconds() / 3600.0
    frame["impossible_travel_flag"] = (
        (frame["country"].notna())
        & (prev_country.notna())
        & (frame["country"] != prev_country)
        & (delta_hours < 2.0)
    ).astype(int)

    frame["window_start"] = frame["timestamp"].dt.floor(f"{window_size_minutes}min")
    frame["event_is_login"] = (frame["event_type"] == "SIGN_IN").astype(int)
    frame["event_is_failure"] = (frame["outcome"] == "FAILURE").astype(int)
    frame["event_is_exchange"] = (frame["event_type"] == "TOKEN_EXCHANGE").astype(int)
    frame["event_is_refresh"] = (frame["event_type"] == "TOKEN_REFRESH").astype(int)
    frame["event_is_client_credentials"] = (frame["grant_type"] == "client_credentials").astype(int)

    keys = ["tenant_id", "actor_id", "actor_type", "window_start"]

    grouped = frame.groupby(keys, dropna=False)

    base = grouped.agg(
        event_count=("event_id", "count"),
        login_count=("event_is_login", "sum"),
        failure_count=("event_is_failure", "sum"),
        mfa_rate=("mfa_used", "mean"),
        unique_ip_count=("ip", "nunique"),
        unique_country_count=("country", "nunique"),
        unique_asn_count=("asn", "nunique"),
        new_ip_flag_rate=("new_ip_flag", "mean"),
        new_country_flag_rate=("new_country_flag", "mean"),
        token_exchange_count=("event_is_exchange", "sum"),
        refresh_count=("event_is_refresh", "sum"),
        client_credentials_count=("event_is_client_credentials", "sum"),
        avg_risk_score=("risk_score", "mean"),
        p95_risk_score=("risk_score", lambda s: float(s.quantile(0.95))),
        impossible_travel_count=("impossible_travel_flag", "sum"),
        has_anomaly=("is_injected_anomaly", "max"),
    ).reset_index()

    entropy = grouped.agg(
        entropy_user_agent=("user_agent", _entropy),
        entropy_client_id=("client_id", _entropy),
        entropy_audience=("audience", _entropy),
    ).reset_index()

    anomaly_types = grouped["anomaly_type"].apply(
        lambda s: ",".join(sorted({str(v) for v in s.dropna().unique()}))
    )
    anomaly_types = anomaly_types.rename("anomaly_types").reset_index()

    features = base.merge(entropy, on=keys, how="left").merge(anomaly_types, on=keys, how="left")

    features["window_end"] = features["window_start"] + pd.to_timedelta(window_size_minutes, unit="min")
    features["burstiness"] = features["event_count"] / float(window_size_minutes)

    window_hour = features["window_start"].dt.hour + features["window_start"].dt.minute / 60.0
    features["hour_sin"] = np.sin(2.0 * math.pi * window_hour / 24.0)
    features["hour_cos"] = np.cos(2.0 * math.pi * window_hour / 24.0)

    features["window_id"] = features.apply(
        lambda row: _window_id(
            tenant_id=str(row["tenant_id"]),
            actor_id=str(row["actor_id"]),
            actor_type=str(row["actor_type"]),
            window_start=pd.Timestamp(row["window_start"]),
            window_size_minutes=window_size_minutes,
        ),
        axis=1,
    )

    features["has_anomaly"] = features["has_anomaly"].fillna(0).astype(int)
    features["anomaly_types"] = features["anomaly_types"].fillna("")

    for col in WINDOW_FEATURE_COLUMNS:
        if col not in features.columns:
            features[col] = 0.0

    ordered = [
        "window_id",
        "tenant_id",
        "actor_id",
        "actor_type",
        "window_start",
        "window_end",
        *WINDOW_FEATURE_COLUMNS,
        "has_anomaly",
        "anomaly_types",
    ]

    return features[ordered].sort_values(["window_start", "actor_id"]).reset_index(drop=True)
