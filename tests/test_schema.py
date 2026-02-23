"""Schema validation tests for canonical auth events."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from app.normalize.schema import ActorType, CanonicalEvent, EventType, GrantType, Outcome


def test_canonical_event_validates_required_fields() -> None:
    event = CanonicalEvent(
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
        tenant_id="tenant-001",
        event_type=EventType.SIGN_IN,
        actor_type=ActorType.HUMAN,
        actor_id="user-1",
        client_id="web-1",
        app_id="app-1",
        audience="api://app-1",
        scopes=["openid"],
        grant_type=GrantType.AUTHORIZATION_CODE,
        ip="10.0.0.1",
        outcome=Outcome.SUCCESS,
        risk_score=0.2,
    )

    assert event.actor_id == "user-1"
    assert event.risk_score == 0.2


def test_canonical_event_rejects_invalid_risk_score() -> None:
    with pytest.raises(ValidationError):
        CanonicalEvent(
            timestamp=datetime(2025, 1, 1, tzinfo=UTC),
            tenant_id="tenant-001",
            event_type=EventType.SIGN_IN,
            actor_type=ActorType.HUMAN,
            actor_id="user-1",
            client_id="web-1",
            app_id="app-1",
            audience="api://app-1",
            scopes=["openid"],
            grant_type=GrantType.AUTHORIZATION_CODE,
            ip="10.0.0.1",
            outcome=Outcome.SUCCESS,
            risk_score=1.5,
        )
