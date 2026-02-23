"""Canonical event and API-adjacent domain schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class EventType(StrEnum):
    SIGN_IN = "SIGN_IN"
    TOKEN_ISSUE = "TOKEN_ISSUE"
    TOKEN_EXCHANGE = "TOKEN_EXCHANGE"
    TOKEN_REFRESH = "TOKEN_REFRESH"
    TOKEN_INTROSPECT = "TOKEN_INTROSPECT"
    LOGOUT = "LOGOUT"


class ActorType(StrEnum):
    HUMAN = "HUMAN"
    SERVICE = "SERVICE"


class GrantType(StrEnum):
    AUTHORIZATION_CODE = "authorization_code"
    REFRESH_TOKEN = "refresh_token"
    CLIENT_CREDENTIALS = "client_credentials"
    TOKEN_EXCHANGE = "token_exchange"
    JWT_BEARER = "urn:ietf:params:oauth:grant-type:jwt-bearer"


class Outcome(StrEnum):
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


class RunLabel(StrEnum):
    UNREVIEWED = "UNREVIEWED"
    CONFIRMED_ANOMALY = "CONFIRMED_ANOMALY"
    ACCEPTED_BASELINE = "ACCEPTED_BASELINE"


class CanonicalEvent(BaseModel):
    """Unified auth event schema used for synthetic and feature pipelines."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(default_factory=lambda: str(uuid4()))
    timestamp: datetime
    tenant_id: str
    event_type: EventType
    actor_type: ActorType
    actor_id: str
    client_id: str
    app_id: str
    audience: str
    scopes: list[str]
    grant_type: GrantType
    ip: str
    asn: int | None = None
    country: str | None = None
    user_agent: str | None = None
    device_id: str | None = None
    mfa_used: bool = False
    step_up: bool = False
    outcome: Outcome
    failure_reason: str | None = None
    risk_score: float = Field(ge=0.0, le=1.0)
    lat: float | None = None
    lon: float | None = None
    trace_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Synthetic-only ground truth labels retained for lab evaluation.
    is_injected_anomaly: bool = False
    anomaly_type: str | None = None


class ThresholdMethod(StrEnum):
    QUANTILE = "quantile"
    ABSOLUTE = "absolute"
