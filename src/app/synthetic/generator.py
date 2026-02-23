"""Deterministic synthetic event generator for auth and token-flow behavior."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.normalize.schema import ActorType, CanonicalEvent, EventType, GrantType, Outcome
from app.synthetic.scenarios import (
    COUNTRY_PROFILES,
    DEFAULT_SCENARIO,
    HUMAN_SCOPES,
    SENSITIVE_APPS,
    SERVICE_SCOPES,
    USER_AGENTS,
)


@dataclass(frozen=True)
class GenerateConfig:
    tenants: int
    users_per_tenant: int
    services_per_tenant: int
    days: int
    scenario: str = DEFAULT_SCENARIO
    seed: int = 42


def _risk(base: float, jitter: float) -> float:
    return float(min(1.0, max(0.0, base + jitter)))


def _event_id(rng: np.random.Generator) -> str:
    return f"evt-{int(rng.integers(0, 2**62)):016x}"


def _trace_id(rng: np.random.Generator) -> str:
    return f"trace-{int(rng.integers(0, 2**62)):016x}"


def _private_ip(tenant_idx: int, actor_idx: int, rng: np.random.Generator) -> str:
    octet2 = (tenant_idx + 10) % 250
    octet3 = actor_idx % 250
    octet4 = int(rng.integers(2, 250))
    return f"10.{octet2}.{octet3}.{octet4}"


def _event_to_record(event: CanonicalEvent) -> dict[str, Any]:
    payload = event.model_dump()
    payload["event_type"] = event.event_type.value
    payload["actor_type"] = event.actor_type.value
    payload["grant_type"] = event.grant_type.value
    payload["outcome"] = event.outcome.value
    return payload


def _human_login_probability(day: datetime) -> float:
    return 0.78 if day.weekday() < 5 else 0.22


def generate_events(config: GenerateConfig) -> pd.DataFrame:
    """Generate a deterministic baseline dataset for users and services.

    The generator intentionally encodes predictable cadence and stable identity
    attributes so anomaly injectors and models have clear baseline patterns.
    """

    rng = np.random.default_rng(config.seed)
    start = datetime(2025, 1, 6, tzinfo=UTC)
    records: list[dict[str, Any]] = []

    for tenant_idx in range(config.tenants):
        tenant_id = f"tenant-{tenant_idx + 1:03d}"
        users = [f"{tenant_id}-user-{i + 1:04d}" for i in range(config.users_per_tenant)]
        services = [f"{tenant_id}-svc-{i + 1:04d}" for i in range(config.services_per_tenant)]

        user_profiles: dict[str, dict[str, Any]] = {}
        for idx, actor_id in enumerate(users):
            country = COUNTRY_PROFILES[int(rng.integers(0, len(COUNTRY_PROFILES)))]
            user_profiles[actor_id] = {
                "actor_idx": idx + 1,
                "country": country,
                "ua": USER_AGENTS[int(rng.integers(0, len(USER_AGENTS)))],
                "device_id": f"device-{idx + 1:06d}",
                "login_hour": int(rng.integers(8, 11)),
                "client_id": f"web-{int(rng.integers(1, 6)):02d}",
                "app_id": f"app-{int(rng.integers(1, 10)):02d}",
                "scopes": list(HUMAN_SCOPES[int(rng.integers(0, len(HUMAN_SCOPES)))]),
            }

        service_profiles: dict[str, dict[str, Any]] = {}
        for idx, actor_id in enumerate(services):
            country = COUNTRY_PROFILES[int(rng.integers(0, len(COUNTRY_PROFILES)))]
            cadence = int(rng.choice(np.array([2, 4, 6])))
            service_profiles[actor_id] = {
                "actor_idx": idx + 1,
                "country": country,
                "ua": "svc-runtime/1.0",
                "device_id": None,
                "cadence_hours": cadence,
                "client_id": f"svc-client-{idx + 1:04d}",
                "app_id": f"svc-app-{int(rng.integers(1, 12)):02d}",
                "scopes": list(SERVICE_SCOPES[int(rng.integers(0, len(SERVICE_SCOPES)))]),
            }

        for day_offset in range(config.days):
            day = start + timedelta(days=day_offset)

            for actor_id in users:
                profile = user_profiles[actor_id]
                if rng.random() > _human_login_probability(day):
                    continue

                login_hour = int(np.clip(profile["login_hour"] + rng.normal(0.0, 1.7), 0, 23))
                login_minute = int(rng.integers(0, 60))
                ts = day + timedelta(hours=login_hour, minutes=login_minute)
                trace_id = _trace_id(rng)
                success = bool(rng.random() > 0.08)
                sensitive = profile["app_id"] in SENSITIVE_APPS
                mfa_used = bool(success and (sensitive or rng.random() > 0.68))
                step_up = bool(mfa_used and sensitive and rng.random() > 0.4)
                risk = _risk(0.08, float(rng.normal(0.0, 0.03)))

                sign_in = CanonicalEvent(
                    event_id=_event_id(rng),
                    timestamp=ts,
                    tenant_id=tenant_id,
                    event_type=EventType.SIGN_IN,
                    actor_type=ActorType.HUMAN,
                    actor_id=actor_id,
                    client_id=profile["client_id"],
                    app_id=profile["app_id"],
                    audience=f"api://{profile['app_id']}",
                    scopes=profile["scopes"],
                    grant_type=GrantType.AUTHORIZATION_CODE,
                    ip=_private_ip(tenant_idx, int(profile["actor_idx"]), rng),
                    asn=profile["country"].asn,
                    country=profile["country"].code,
                    user_agent=profile["ua"],
                    device_id=profile["device_id"],
                    mfa_used=mfa_used,
                    step_up=step_up,
                    outcome=Outcome.SUCCESS if success else Outcome.FAILURE,
                    failure_reason=None if success else "invalid_password",
                    risk_score=risk,
                    lat=profile["country"].lat,
                    lon=profile["country"].lon,
                    trace_id=trace_id,
                    metadata={"source": config.scenario},
                )
                records.append(_event_to_record(sign_in))

                if not success:
                    continue

                issue_ts = ts + timedelta(seconds=int(rng.integers(5, 45)))
                issue = CanonicalEvent(
                    event_id=_event_id(rng),
                    timestamp=issue_ts,
                    tenant_id=tenant_id,
                    event_type=EventType.TOKEN_ISSUE,
                    actor_type=ActorType.HUMAN,
                    actor_id=actor_id,
                    client_id=profile["client_id"],
                    app_id=profile["app_id"],
                    audience=f"api://{profile['app_id']}",
                    scopes=profile["scopes"],
                    grant_type=GrantType.AUTHORIZATION_CODE,
                    ip=sign_in.ip,
                    asn=sign_in.asn,
                    country=sign_in.country,
                    user_agent=sign_in.user_agent,
                    device_id=sign_in.device_id,
                    mfa_used=mfa_used,
                    step_up=step_up,
                    outcome=Outcome.SUCCESS,
                    risk_score=_risk(risk, float(rng.normal(0.0, 0.02))),
                    lat=sign_in.lat,
                    lon=sign_in.lon,
                    trace_id=trace_id,
                    metadata={"source": config.scenario},
                )
                records.append(_event_to_record(issue))

                if rng.random() < 0.42:
                    exchange_ts = issue_ts + timedelta(seconds=int(rng.integers(1, 20)))
                    exchange = CanonicalEvent(
                        event_id=_event_id(rng),
                        timestamp=exchange_ts,
                        tenant_id=tenant_id,
                        event_type=EventType.TOKEN_EXCHANGE,
                        actor_type=ActorType.HUMAN,
                        actor_id=actor_id,
                        client_id=f"gateway-{int(rng.integers(1, 4)):02d}",
                        app_id=f"downstream-{int(rng.integers(1, 8)):02d}",
                        audience=f"api://downstream-{int(rng.integers(1, 8)):02d}",
                        scopes=["api.read"],
                        grant_type=GrantType.TOKEN_EXCHANGE,
                        ip=sign_in.ip,
                        asn=sign_in.asn,
                        country=sign_in.country,
                        user_agent=sign_in.user_agent,
                        device_id=sign_in.device_id,
                        mfa_used=mfa_used,
                        step_up=step_up,
                        outcome=Outcome.SUCCESS,
                        risk_score=_risk(risk, float(rng.normal(0.01, 0.02))),
                        lat=sign_in.lat,
                        lon=sign_in.lon,
                        trace_id=trace_id,
                        metadata={"source": config.scenario},
                    )
                    records.append(_event_to_record(exchange))

                refresh_events = int(rng.integers(0, 3))
                for _ in range(refresh_events):
                    refresh_ts = issue_ts + timedelta(minutes=int(rng.integers(20, 240)))
                    refresh = CanonicalEvent(
                        event_id=_event_id(rng),
                        timestamp=refresh_ts,
                        tenant_id=tenant_id,
                        event_type=EventType.TOKEN_REFRESH,
                        actor_type=ActorType.HUMAN,
                        actor_id=actor_id,
                        client_id=profile["client_id"],
                        app_id=profile["app_id"],
                        audience=f"api://{profile['app_id']}",
                        scopes=profile["scopes"],
                        grant_type=GrantType.REFRESH_TOKEN,
                        ip=sign_in.ip,
                        asn=sign_in.asn,
                        country=sign_in.country,
                        user_agent=sign_in.user_agent,
                        device_id=sign_in.device_id,
                        mfa_used=mfa_used,
                        step_up=step_up,
                        outcome=Outcome.SUCCESS,
                        risk_score=_risk(risk, float(rng.normal(0.02, 0.03))),
                        lat=sign_in.lat,
                        lon=sign_in.lon,
                        trace_id=trace_id,
                        metadata={"source": config.scenario},
                    )
                    records.append(_event_to_record(refresh))

            for actor_id in services:
                profile = service_profiles[actor_id]
                cadence = int(profile["cadence_hours"])
                for hour in range(0, 24, cadence):
                    if rng.random() < 0.04:
                        continue
                    ts = day + timedelta(hours=hour, minutes=int(rng.integers(0, 60)))
                    trace_id = _trace_id(rng)

                    issue = CanonicalEvent(
                        event_id=_event_id(rng),
                        timestamp=ts,
                        tenant_id=tenant_id,
                        event_type=EventType.TOKEN_ISSUE,
                        actor_type=ActorType.SERVICE,
                        actor_id=actor_id,
                        client_id=profile["client_id"],
                        app_id=profile["app_id"],
                        audience=f"api://{profile['app_id']}",
                        scopes=profile["scopes"],
                        grant_type=GrantType.CLIENT_CREDENTIALS,
                        ip=_private_ip(tenant_idx + 40, int(profile["actor_idx"]), rng),
                        asn=profile["country"].asn,
                        country=profile["country"].code,
                        user_agent=profile["ua"],
                        device_id=profile["device_id"],
                        mfa_used=False,
                        step_up=False,
                        outcome=Outcome.SUCCESS,
                        risk_score=_risk(0.05, float(rng.normal(0.0, 0.01))),
                        lat=profile["country"].lat,
                        lon=profile["country"].lon,
                        trace_id=trace_id,
                        metadata={"source": config.scenario},
                    )
                    records.append(_event_to_record(issue))

                    if rng.random() < 0.55:
                        exchange_ts = ts + timedelta(seconds=int(rng.integers(1, 30)))
                        downstream = int(rng.integers(1, 8))
                        exchange = CanonicalEvent(
                            event_id=_event_id(rng),
                            timestamp=exchange_ts,
                            tenant_id=tenant_id,
                            event_type=EventType.TOKEN_EXCHANGE,
                            actor_type=ActorType.SERVICE,
                            actor_id=actor_id,
                            client_id=profile["client_id"],
                            app_id=f"svc-downstream-{downstream:02d}",
                            audience=f"api://svc-downstream-{downstream:02d}",
                            scopes=["svc.read"],
                            grant_type=GrantType.TOKEN_EXCHANGE,
                            ip=issue.ip,
                            asn=issue.asn,
                            country=issue.country,
                            user_agent=issue.user_agent,
                            device_id=None,
                            mfa_used=False,
                            step_up=False,
                            outcome=Outcome.SUCCESS,
                            risk_score=_risk(0.06, float(rng.normal(0.0, 0.01))),
                            lat=issue.lat,
                            lon=issue.lon,
                            trace_id=trace_id,
                            metadata={"source": config.scenario},
                        )
                        records.append(_event_to_record(exchange))

                    refresh_count = int(rng.integers(0, 2))
                    for _ in range(refresh_count):
                        refresh_ts = ts + timedelta(minutes=int(rng.integers(10, cadence * 60)))
                        refresh = CanonicalEvent(
                            event_id=_event_id(rng),
                            timestamp=refresh_ts,
                            tenant_id=tenant_id,
                            event_type=EventType.TOKEN_REFRESH,
                            actor_type=ActorType.SERVICE,
                            actor_id=actor_id,
                            client_id=profile["client_id"],
                            app_id=profile["app_id"],
                            audience=f"api://{profile['app_id']}",
                            scopes=profile["scopes"],
                            grant_type=GrantType.REFRESH_TOKEN,
                            ip=issue.ip,
                            asn=issue.asn,
                            country=issue.country,
                            user_agent=issue.user_agent,
                            device_id=None,
                            mfa_used=False,
                            step_up=False,
                            outcome=Outcome.SUCCESS,
                            risk_score=_risk(0.07, float(rng.normal(0.0, 0.02))),
                            lat=issue.lat,
                            lon=issue.lon,
                            trace_id=trace_id,
                            metadata={"source": config.scenario},
                        )
                        records.append(_event_to_record(refresh))

    frame = pd.DataFrame.from_records(records)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame.sort_values("timestamp", inplace=True)
    frame.reset_index(drop=True, inplace=True)
    return frame
