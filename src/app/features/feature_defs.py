"""Feature definitions shared across training, scoring, and explainability."""

from __future__ import annotations

WINDOW_FEATURE_COLUMNS: list[str] = [
    "event_count",
    "login_count",
    "failure_count",
    "mfa_rate",
    "unique_ip_count",
    "unique_country_count",
    "unique_asn_count",
    "new_ip_flag_rate",
    "new_country_flag_rate",
    "token_exchange_count",
    "refresh_count",
    "client_credentials_count",
    "entropy_user_agent",
    "entropy_client_id",
    "entropy_audience",
    "avg_risk_score",
    "p95_risk_score",
    "impossible_travel_count",
    "burstiness",
    "hour_sin",
    "hour_cos",
]

REASON_CODE_BY_FEATURE: dict[str, str] = {
    "failure_count": "LOGIN_FAILURE_BURST",
    "refresh_count": "REFRESH_STORM",
    "token_exchange_count": "TOKEN_EXCHANGE_SURGE",
    "unique_country_count": "NEW_COUNTRY_SPIKE",
    "unique_ip_count": "NEW_IP_SPIKE",
    "entropy_audience": "AUDIENCE_DIVERGENCE",
    "hour_sin": "UNUSUAL_HOUR",
    "hour_cos": "UNUSUAL_HOUR",
    "impossible_travel_count": "IMPOSSIBLE_TRAVEL",
}
